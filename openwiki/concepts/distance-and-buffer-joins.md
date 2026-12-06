---
type: "Concept"
title: "Distance and buffer joins (geography semantics)"
description: "How ST_DWithin and negative-buffer intersects between lon/lat layers are computed in meters on the GPU — per-window WGS84 metric frames, UTM point-scale-factor emulation, and the fidelity gaps against PostGIS/GEOS."
tags: [spatial-joins, geography, distance, buffers, wgs84, gpu, postgis-compatibility]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T13:53:57.766Z
sources:
  - id: openwiki-source-274b73d2eecc3b7e764b27b6
    resource: repo://daemon/gpujoind.cu
  - id: openwiki-source-17981ac565a98058a2afc6b5
    resource: repo://daemon/protocol.h
  - id: openwiki-source-b2a076761bd5baac885e314f
    resource: repo://docs/technical-details.md
  - id: openwiki-source-3653398c29d5c52ced6adf58
    resource: repo://engine/buffer.cuh
  - id: openwiki-source-2e12eab86b6756519da9c4f3
    resource: repo://engine/harness.cu
  - id: openwiki-source-4ef7086100a5243fb658a7aa
    resource: repo://scripts/validate.sh
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---

# Distance and buffer joins (geography semantics)

Distance and buffer joins answer, for pairs of resident layers stored as EPSG:4326 lon/lat, the questions
PostGIS asks of `geography` values — *are these two geometries within `d` meters?* and *do they still
intersect after each is eroded by `r` meters?* — without ever materializing buffer polygons. The whole
mechanism lives in `engine/buffer.cuh`; the daemon exposes it through one wire op and the Postgres
extension through two SQL functions.

The two modes, as stated in `buffer.cuh`'s header comment:

- `dwithin(A, B, d)` ≡ `ST_DWithin(A::geography, B::geography, d)` — boundaries (or containment) come within
  `d` true meters.
- `eroded intersects(ra, rb)` ≡
  `ST_Intersects(ST_Buffer(A::geography, -ra)::geometry, ST_Buffer(B::geography, -rb)::geometry)` — each
  side eroded by `r` meters, then tested for intersection.

Neither builds a buffer polygon; both work in meters on lon/lat FP64 data. See
[gpujoind daemon internals](../architecture/gpujoind-daemon.md) for how layers and the GPU are owned, and
the [join engine](join-engine.md) page for the shared BVH traversal that both modes ride on.

## Daemon-side dispatch: `op_dwithin`

Both SQL entry points (`gpu_dwithin` and `gpu_intersects_buffered`) share the single wire opcode
`GSP_OP_DWITHIN`, defined in `daemon/protocol.h` as
`DWITHIN layer_a, layer_b, mode, dist_a, dist_b, self_pairs[, "stats"]` with `mode` either `"dwithin"` or
`"buffer"`. The daemon's `op_dwithin` (`daemon/gpujoind.cu`) parses the mode and enforces the semantics'
edges before touching the GPU:

- `mode == "dwithin"` requires `dist_a >= 0`; `mode == "buffer"` requires **both** buffers `≤ 0` (an erosion,
  with `0` meaning unbuffered) **or both `≥ 0`**, in which case the query degrades to
  `dwithin` with `d = dist_a + dist_b` (round buffers approximated by a disk of the summed radius); buffers
  of opposite sign are rejected outright ("buffers of opposite sign are not supported").
- point × point distance joins are rejected — there is no `ST_DWithin(point, point)` case here.
- a point × polygon query is **swapped** so the polygon layer is side A (`q.ra`/`q.rb` are swapped with it),
  because the engine's point kernels take (points, polygons); output row order is restored afterwards.
- a point side may not carry a negative buffer in ERODE mode ("a point layer cannot have a negative
  buffer") — eroding away from a polygon boundary is meaningless for a bare point.
- `self_pairs` must be `all` or `distinct`; for self-joins `jo.upper` is set so each unordered pair is
  computed once, and in ERODE + `distinct` mode a per-geometry `need_self` mask skips a geometry's pair
  with itself unless it heads a group of identical (deduped) rows.

Dispatch then routes to `points_buffer_join_stream` (either side a point layer) or `buffer_join_stream`
(both polygon layers), which fans out on `BufferQuery::mode` to `dwithin_join_stream` or
`erode_join_stream`. Results stream back as `(a_id, b_id)` frames with a NaN area column; a `"stats"`
trailing arg switches to a jsonb stats row with no data rows.

## The metric problem: WGS84 meters on lon/lat

Geography distances are true meters on the WGS84 ellipsoid, but coordinates are degrees. `buffer.cuh`
converts with two primitives:

- **`m_per_deg(lat, kx, ky)`** — meters per degree of longitude and latitude at a latitude, from the
  WGS84 semi-major axis `a = 6378137.0` and flattening `f = 1/298.257223563`: `kx` uses the prime-vertical
  radius, `ky` the meridional radius. A "local metric frame" is just coordinates scaled by `kx, ky` at the
  window's center latitude, which makes ordinary planar segment math (`seg_seg_d2`, intersection tests)
  run in approximate meters.
- **`deg_cover(y0, y1, d, larger, dx, dy)`** — degrees that safely cover (or shrink away from) `d` meters
  everywhere within a latitude range. It uses the smallest `kx` and largest `ky` at the highest |lat| of the
  range, so widening a box can only over-expand and shrinking can only over-shrink; `nextafterf` nudges the
  float32 query bboxes back outward after the conversion. This is what lets the BVH query boxes be widened
  by `d` meters expressed in degrees.

Because a single local frame's scale drifts with latitude (scale varies as tan(lat)), every distance
decision carries an error term: the frame is exact at the window-center latitude, and the code computes a
relative error `delta` from the window's latitude span times `|tan(lat)|`, then doubles it as margin.

### dwithin: frames, plus Vincenty near the threshold

Two polygons are within `d` iff their real boundaries come within `d` of each other, or one contains the
other. `dw_pair` does this per piece pair, one warp per pair:

1. Both pieces' real edges meeting the (degree-widened) overlap window are collected into shared-memory
   edge lists; a boundary-crossing test alone already answers "within `d`" if any segments intersect.
2. Non-crossing segment pairs get a squared distance in the frame meters (`seg_seg_d2`). If it is
   comfortably below `d - band`, the answer is in; if it is comfortably above `d + band`, no re-measurement
   is needed.
3. Pairs inside the **geography band** around `d` — half-width `geog_band = d·(frame error + 5e-5) +
   (La² + Lb²)·|tan(lat)|/(8R)`, i.e. frame error plus the up-to `L²·tan(lat)/8R` gap between straight
   lon/lat edges and great-circle arcs (0.1 mm for a 100 m edge at 34°) — are re-measured with `geog_dist`:
   the closest points of the two **great-circle edges on the sphere** (a port of PostGIS's `lwgeodetic.c`
   `edge_distance_to_point` / `robust_cross_product`, via `arc_pt`), then the WGS84 geodesic between those
   closest points with `vincenty_m` (Vincenty inverse, WGS84).
4. If no boundary pair is within `d`, containment decides: real vertices of one piece are tested against
   the other with warp-parallel parity (`pip_full_warp` seeded from a common probe point).

Edges are treated as **straight in lon/lat** everywhere except that near-threshold band — the documented
model, with the great-circle difference sub-millimetre for parcel-length edges. Pairs whose edge lists
overflow the shared-memory cap are collected on the "heavy" list and rerun by `k_dwithin_heavy` with
per-warp global-memory lists.

## Negative buffers without building them: the erosion model

`eroded intersects` answers `ST_Intersects(ST_Buffer(A, -ra), ST_Buffer(B, -rb))` by reasoning about the
eroded polygons `X_A`, `X_B` symbolically.

**Erosion set model.** `X_A = ST_Buffer(A, -r)` is `A` minus the exclusion set `E_A` of points within `r` of
A's boundary. `E_A` decomposes into geometric elements:

- a **two-sided strip** of half-width `r` along each edge,
- an **(exterior) disk** of radius `r` at each convex vertex,
- a **fillet** at each reflex vertex.

**GEOS round-join approximation.** GEOS does not draw true circular offsets at reflex corners: it joins
with an inscribed chord fillet of `round(angle / (π/16))` segments (`FILLET_QUANTUM = π/16`, 8 segments per
quadrant being GEOS's default), and joins a spike reversal with a half circle. `prepare_side` classifies
every collected edge's end vertex — convex (`vt = 1`, disk region) or reflex (`vt = m + 1`, fillet region
with `m` chords) — from the turn direction, and `in_excl` / `vertex_excl` test membership in the strip,
disk, or chord-fillet polygon accordingly (the point-side kernel `k_pt_erode` uses the same test through
`vertex_excl`).

**Elements and the intersection criterion.** The boundary of `X_A` lies on the "elements": each edge offset
inward by `r`, plus the fillet chords (`build_elements`). `er_pair` then tests exactly:

- **(a)** an element of A crosses an element of B at a point inside the test window and outside **both**
  exclusion zones (`in_excl` on both sides), or
- **(b/c)** an element endpoint or element-element crossing of one eroded boundary — i.e. a vertex of one
  eroded boundary — lies inside the other eroded polygon (`inside_m` parity, with `in_excl` excluding points
  in either side's own zone).

Everything is evaluated in the window `W = shrink(bbox A, ra) ∩ shrink(bbox B, rb)`, which contains
`X_A ∩ X_B`; each side's nominal radius is shrunk by a factor 0.998 (a lower bound of the UTM scale factor)
before computing degree shrinks so the window never under-shrinks.

**UTM emulation of `_ST_BestSRID`.** PostGIS geography's `ST_Buffer` runs in the UTM zone that
`_ST_BestSRID` picks for the geometry, where a projected `r` meters is `r / k` true meters (`k` = the
zone's point scale factor). `utm_k(glon, glat, lon, lat)` reproduces this: it picks the zone from the
geometry's center longitude (clamped to zone 59), returns the standard UTM series scale factor at
`(lon, lat)` with the zone's central meridian and `0.9996` scale, and returns `k = 1` for |lat| > 70
(polar areas, where `_ST_BestSRID` picks Lambert azimuthal equal-area — non-conformal — so the code
buffers polar data without the projection's distortion, a documented deviation). Each side's radius is
divided by `utm_k` at the window center, so erosion happens in true meters while matching GEOS's projected
geometry.

**Parent-geometry granularity.** Pairs are evaluated per **parent** geometry — all pieces of a subdivided
polygon at once — because the boundary that erodes a piece may belong to a neighbouring piece across a
subdivision cut. `k_piece_first` builds the piece-range map (`piece_range`), and `pip_parent` simulates
simplicity on shared cut edges by testing each piece's parity over all its edges.

### The two-pass erosion pipeline

Erosion runs as two passes so the expensive symbolic machinery only sees pairs that can possibly survive:

```mermaid
flowchart TD
    A["BVH candidate pairs (join engine)"] --> B["k_er_prefilter: drop whole-polygon pairs whose radii-shrunk bboxes cannot overlap"]
    B --> C["pass 1: exact intersects + area join (engine.cuh)"]
    C --> D["k_er_filter: keep pairs whose overlap area could hold a disk of radius min(ra, rb), area >= pi (0.98 r)^2"]
    D --> E["k_erode_main: one warp per parent pair, er_pair with shared-memory edge/element lists"]
    E --> F{local lists overflow?}
    F -- no --> G["flag set, pair decided"]
    F -- yes --> H["k_erode_tiles: split window into quadrants while larger than r, depth <= 12"]
    H --> I{tile still overflow, or not splittable?}
    I -- splittable --> H
    I -- slab --> J["k_erode_slab: per-warp global-memory lists, sizes from reported need, rerun up to 4 rounds"]
    J --> G
```

*The erosion pipeline: prefilter, area-pass filter, then warp-per-pair erosion with tiling and slab
fallbacks for oversized pairs.*

Pass 2's input filter (`k_er_filter`) is deliberately conservative: it computes an upper-bound area in
meters for each intersecting pair (from pass 1's exact area) and keeps pairs whose area could hold a disk
of radius `0.98·min(ra, rb)` — the 2% slack covers GEOS's chord fillets reaching up to ~0.5% and the
input-simplification slack — matching GEOS's behavior that an eroded polygon can only be nonempty if the
overlap is big enough to survive erosion. On the Johnson Co. parcel data this keeps 1,645 of 167,571
intersecting parent pairs; in LA, 183,136 of 6.24M.

Overflow handling in `er_pair` is exact rather than approximate: when a side's edge or element list exceeds
the shared-memory cap (`ER_CAPE = 64`, `ER_CAPL = 128` per warp), the pair goes to the heavy list; its
window is then split into quadrants (`er_overflow`, recursively, up to `ER_MAX_DEPTH = 12`) while the tile
is larger than the radius, since every vertex of the eroded intersection lies in some tile. Tiles that
cannot be split usefully fall to the slab path with global-memory lists sized from the reported requirement
(re-queued up to 4 rounds before giving up). The dwithin mode has a simpler heavy path (`k_dwithin_heavy`,
1 GiB scratch budget) since it only needs the edge lists, not elements.

### Points × polygons

Point joins skip the pair machinery: query points get degree boxes widened by `d` (or `r·1.002` for
erosion), the BVH proposes candidate pieces, and then:

- **`k_pt_dwithin`** — one thread per (point, piece): the point is a hit if it is inside the piece (parity)
  or within `d` of any real edge, using the same frame-distance + geography-band + Vincenty band logic as
  `dw_pair` (`b_is_point = true` in `geog_dist`).
- **`k_pt_erode`** — one thread per (point, piece): computes two bits, "inside the piece" and "within `r` of
  the piece's real boundary" (strip + `vertex_excl` vertex regions at the UTM-emulated radius). Per
  (point, parent) the bits are OR-ed via CUB `ReduceByKey`; the point is in the eroded polygon iff the OR is
  exactly 1 (inside some piece, near no boundary).

Point hits are then aggregated to unique (point, parent) pairs by radix-sort + unique on parent keys,
mirroring the polygon path.

## Fidelity: what is and is not emulated

The documented contract (header comment plus `docs/technical-details.md` "Known limitations"):

| Aspect | Status |
| --- | --- |
| Local metric frames from WGS84 radii | Emulated; exact at window-center latitude, error-bounded elsewhere with the 2× margin and geography band |
| Great-circle edge distances near `d` | Emulated (PostGIS `lwgeodetic.c` port + Vincenty) |
| GEOS round joins | Emulated as drawn: inscribed chord fillets, `round(angle/(π/16))` segments, 8 quadrant segments |
| UTM zone of `_ST_BestSRID`, `r/k` scale factor | Emulated via `utm_k` |
| GEOS input simplification | **Not** emulated: GEOS removes concavities shallower than `r/100` before offsetting, moving the eroded boundary by < `r/100` |
| GEOS snap-rounding | **Not** emulated |
| Polar areas (\|lat\| > 70, Lambert azimuthal) | Buffered with `k = 1`, without the projection's distortion (documented deviation) |
| Positive buffers | Answered as `ST_DWithin` (round buffers), where GEOS's chord approximation is up to 0.5% smaller at convex corners |
| Opposite-sign buffers | Rejected in the daemon |

Consequences: results can differ from PostGIS for pairs whose eroded polygons are within **~r/100 of
touching** (none did on the parcel validation tests), and positive-buffer answers use round buffers rather
than GEOS's polygonal chord buffers. Conversely, one known mismatch runs the other way: PostGIS returned 21
extra pairs for the LA parcels × parcels 5 m `ST_DWithin` that the GPU correctly excludes — a PostGIS
cached-path bug where `_ST_DWithinUncached` and the UTM distance agree with this implementation.

## Testing and operations

`scripts/validate.sh` checks both modes against PostGIS ground-truth pair sets produced by
`scripts/truth_sql.sh` using `st_dwithin(a.geom::geography, b.geom::geography, d)` and a GiST-indexed table
of `st_buffer(geom::geography, -1)::geometry` joined with `st_intersects` (see the
[validation and benchmarks](../testing/validation-and-benchmarks.md) page). The offline harness
(`engine/harness.cu`) drives the same drivers directly: `--dwithin <m>` for `DWITHIN` mode and `--erode
<r>` (optionally `<ra>,<rb>`) for `ERODE` mode, on `.gset`/`.pset` layer dumps, writing pair-set CSVs for
`compare.py`.

Operational notes: the erosion join is bounded by its pass-1 intersects + area join rather than by the
symbolic erosion (on LA-scale data, pass 1 is ~150 ms of a much smaller total; the full-table self-join
spends ~30 s in pass 1), and `BUF_DEBUG=1` on the daemon or harness prints per-pass pair counts and
timings. `BufferStats` surfaces the split (`pass1_ms`, `erode_main_ms`, `erode_tiles_ms`,
`tiles`, `slab_tiles`, `heavy`) in the daemon's stats frame.

## Extension points

- **New geography predicates** hang off `buffer_join_stream` / `points_buffer_join_stream` by extending
  `BufferQuery::mode` and the daemon's `mode` strings; the metric primitives (`m_per_deg`, `deg_cover`,
  `utm_k`, `vincenty_m`, `geog_dist`) are reusable host/device functions.
- **Fidelity upgrades** for the two non-emulated behaviors (input simplification, snap-rounding) would live
  entirely in the erosion side: `in_excl`/`vertex_excl` decide exclusion-zone membership and `k_er_filter`'s
  `0.98·r` slack already anticipates boundary displacement of order `r/100`.
- **List-capacity tuning** is a constants change: `ER_CAPE`/`ER_CAPL`/`ER_WARPS` (shared memory per warp)
  and `DW_WARPS`/`CAP` for dwithin; the tiling/slab fallbacks make larger caps a performance, not
  correctness, decision.
