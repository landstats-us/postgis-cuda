---
type: "Reference"
title: "Geometry data model"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T13:53:57.766Z
sources:
  - id: openwiki-source-52b5ba8994af4122b4eb511d
    resource: repo://daemon/loader.h
  - id: openwiki-source-1ff85f5a95eb26cd9fee63f0
    resource: repo://engine/dedup.h
  - id: openwiki-source-af92885d29717724be4cde4d
    resource: repo://engine/engine.cuh
  - id: openwiki-source-f51646938437cfedb713b4f4
    resource: repo://engine/gset.h
  - id: openwiki-source-2e12eab86b6756519da9c4f3
    resource: repo://engine/harness.cu
  - id: openwiki-source-5820e24ac5886b040cdad2d8
    resource: repo://engine/subdivide.h
  - id: openwiki-source-6f7eb4bb5938aa257217493f
    resource: repo://scripts/dump_gset.py
  - id: openwiki-source-77ca2a8edf2097d2ebb05642
    resource: repo://scripts/dump_pset.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---


# Geometry data model

The join engine ([`engine/engine.cuh`](../../engine/engine.cuh)) never sees WKB. Geometry arrives in one of
two flat representations — a polygon set (`HostSet` → device `DSet`) or a point set (`HostPoints` → device
`PSetD`) — plus row ids kept in a side channel. This page covers the on-disk formats, the host structs, the
device invariants that make exact predicates work, and the metadata that tracks subdivision.

The pipeline is:

```mermaid
flowchart LR
  A["Postgres COPY or query"] --> B["loader.h ChunkOut"]
  B --> C["HostSet and HostPoints"]
  D["dump_gset.py and dump_pset.py"] --> E[".gset and .pset files"]
  E --> F["load_gset and load_pset in gset.h"]
  F --> C
  C --> G["upload_set and upload_points"]
  G --> H["device DSet and PSetD"]
  C --> I["dedup.h and subdivide.h optional transforms"]
  I --> G
```

From flat formats on disk to device-resident sets: loaders and `gset.h` readers both end in the same host
structs, which are uploaded (optionally after dedup/subdivision) into `DSet`/`PSetD`.

## On-disk formats: GSET and PSET

Both files are little-endian and validated by magic on load.

**GSET** (polygons), written by [`scripts/dump_gset.py`](../../scripts/dump_gset.py) and loaded by
`load_gset` in [`engine/gset.h`](../../engine/gset.h):

| Field | Layout |
|---|---|
| magic | `u32` `'GSET'` |
| version | `u32` (currently 1) |
| counts | `u64 n` (geometries), `u64 nr` (rings), `u64 nv` (vertices) |
| `geom_ring_off` | `u64 gro[n+1]` — geometry → first ring |
| `ring_vert_off` | `u64 rvo[nr+1]` — ring → first vertex; **rings are closed, first == last** |
| coordinates | `f64 xy[nv*2]` in absolute world coordinates |
| ids | separate text file `OUT.gset.ids`, one id per line |

**PSET** (points), written by [`scripts/dump_pset.py`](../../scripts/dump_pset.py) and loaded by
`load_pset`: `u32 'PSET'`, `u32 version`, `u64 n`, then `f64 xy[n*2]`, with ids in `OUT.pset.ids`.

The harness ([`engine/harness.cu`](../../engine/harness.cu)) picks the mode by extension: a `.pset` first
argument runs points × polygons (`load_pset` + `load_pset`-partner `load_gset`), otherwise both arguments are
polygon sets.

`dump_gset.py` parses PostGIS WKB (polygons and multipolygons, 2D only — Z/M are dropped), skips rings with
fewer than 4 points, and normalizes ring orientation: signed area is computed **relative to the ring's first
vertex** (absolute lon/lat cross products cancel catastrophically for sliver rings), with a fallback to exact
`Fraction` arithmetic when the float result is too small to trust the sign. Ring 0 of each polygon is forced
CCW, the rest CW.

## Host structs: HostSet, HostPoints, IdStore

`HostSet` ([`engine/gset.h`](../../engine/gset.h)) mirrors the file layout one-for-one: `gro[n+1]`,
`rvo[nr+1]`, `xy[nv*2]` — but with ids as a `std::vector<std::string>`. `HostPoints` is the point analogue
(`n`, `xy`, `ids`).

Because the daemon loads layers with hundreds of millions of rows, the loader
([`daemon/loader.h`](../../daemon/loader.h)) does **not** use that string vector: `IdStore` packs all id text
into a single `std::string buf` plus a `u64` offset vector (`off`), accessed as `data(i)`/`len(i)`. The
in-code rationale is explicit: 157M uuids as `std::string` would cost ~12 GB of heap overhead.
`LoadedData.poly`/`.pts`/`.ids` carry the parsed result; a layer cannot mix points and polygons (the loader
rejects that combination).

### Orientation normalization on load

The loader's EWKB parser orients rings itself, using a compensated (Neumaier) `ring_area2` with coordinates
relative to the first vertex and fma-based error accumulation — accurate enough for 1e-14 deg² sliver rings
where a naive shoelace formula gets the wrong sign. Ring `k == 0` (shell) is forced CCW, holes CW; the rings
of a multi-polygon are appended into one output geometry. Rings with fewer than 4 points are dropped, and
mixed point/polygon inputs are skipped per row (`skipped_type`).

## Device DSet: origin-relative FP64 with exactness invariants

`upload_set` ([`engine/engine.cuh`](../../engine/engine.cuh#L42-L90)) converts a `HostSet` into the
device-resident `DSet`. It enforces hard limits and refuses to run otherwise: **rings must be < 2^32 and
geometries < 2^31** (both are 32-bit device fields), checked at the top of `upload_set`.

Key fields beyond the flat offsets:

- `origin[n]` (bbox min) and `ext[n]` (bbox extent), FP64.
- `xy[nv*2]` storing **`v − origin` per geometry**, not absolute coordinates.
- `bb[n]` — conservative *float* bboxes (`float4`) in world coordinates, used only for BVH candidate search.
- `parent[]`, `synb[]`, `blen[]` — subdivision metadata (below).
- `rvo` is `u64` on device because full-table layers exceed 2^32 vertices, even though `gro` fits `u32`.

**Why origin-relative matters.** For two geometries with origins `o_a`, `o_b`, a vertex reconstructed as
`(o_b − o_a) + (v − o_b)` equals `v − o_a` *exactly* (Sterbenz's lemma — the subtraction is exact in FP64),
so vertices shared by neighbouring polygons stay **bit-identical in every pair frame**. That is what makes
the orientation predicate exact for shared vertices/edges: collinear inputs evaluate `orient()` to exactly 0,
which the touch tests rely on (see [Distance and buffer joins](distance-and-buffer-joins.md) and the join
engine page). `make_pv` builds a per-pair view `PV` with the shift `o − ref` applied on demand.

**Conservative float bboxes.** The BVH is built over `bb`, a float32 box, so it must never exclude real
intersections. `f_down`/`f_up` round each coordinate outward by one ULP after the float conversion
(`nextafterf` when the cast moved it inward), guaranteeing the float box contains the FP64 box. The point
side uses the same rounding: `upload_points` builds `PSetD` (`xy` in absolute FP64, `bb` as degenerate
rounded float boxes).

**Rings closed; orientation is load-bearing.** Rings are stored closed (first == last vertex). Shells are CCW
and holes CW, normalized at export/load time, because the **area kernel relies on the orientation** to give
each ring's contribution the correct sign.

## Subdivision metadata: parent[], synb[], blen[]

`subdivide_set` ([`engine/subdivide.h`](../../engine/subdivide.h)) splits geometries with more than `maxv`
vertices recursively at the midpoint of the longer bbox side (Sutherland–Hodgman clipping, FP64, depth cap
24). Pieces partition the polygon, so `area(A ∩ B) = Σ area(A_i ∩ B_j)` and
`intersects(A, B) = OR intersects(A_i, B_j)` — **provided edges created by a cut are ignored by the
boundary-contact test**. Three fields carry that bookkeeping into `upload_set`:

- `parent[piece]` — piece → original geometry index. `nullptr` on `DSet` means "not subdivided". The device
  `h_parent` pointer keeps the host copy alive for batch alignment.
- `synb[]` — one bit per vertex: edge `v → v+1` was **created by subdivision** (a synthetic edge, not real
  boundary). Subdivision tracks this per edge (`SubRing.syn`), and clipping propagates the flag so exit
  crossings mark the following cut-following edge synthetic. Boundary tests (`collect_edges`, `k_pip_pairs`,
  `probe_vertex`) skip synthetic edges or treat cut endpoints as rounded (~1 ulp off the original edge).
- `blen[]` — length of the **real boundary** per parent geometry, computed at upload by summing edge
  lengths over edges whose `syn` bit is clear, then grouping by `parent[g]`. `k_rel_codes` needs it for
  `ST_Relate`: the DE-9IM "boundary outside" measure is total length − inside − on, and this stays correct
  when either polygon is split into pieces, because inside/on lengths sum across pieces while the outside
  total does not.

`upload_set` also packs `syn` into the `u32`-bit `synb` bitmap and sizes `blen` per parent (or per geometry
when un-subdivided).

## Dedup as a data-model step

`dedup_set` ([`engine/dedup.h`](../../engine/dedup.h)) removes bit-identical geometries (stacked parcels:
condos, duplicate tax records) by FNV hash with exact `memcmp` verification. It produces a distinct-geometry
`HostSet` plus `moff`/`midx` member maps, so a join result on distinct geometries `(ua, ub)` expands to
`members(ua) × members(ub)`; optionally the distinct set is reordered in Morton order of bbox centres for
coherent GPU traversal.

## Hard limits and failure semantics

| Limit | Where enforced | Behavior |
|---|---|---|
| rings ≥ 2^32 or geometries ≥ 2^31 | `upload_set` | prints `set too large` and `exit(1)` |
| bad magic / short read | `load_gset`, `load_pset` | `exit(1)` |
| layer mixes points and polygons | `daemon/loader.h` COPY loop | error string returned |
| subdivision depth ≥ 24 or degenerate bbox | `subdivide_rec` | piece emitted as-is (no further split) |

Note `nv` itself is `u64` everywhere (device `DSet.nv`, `HostSet.nv`): the rvo table is 64-bit precisely
because full-table layers exceed 2^32 vertices even when ring and geometry counts fit.

## See also

- [Join engine](join-engine.md) — how `DSet`/`PSetD` feed candidate search and refinement.
- [Distance and buffer joins](distance-and-buffer-joins.md) — buffer queries over the same sets.
- [Layer loading](../workflows/layer-loading.md) — the parallel COPY loader that produces `HostSet`s.
