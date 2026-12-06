---
type: "Concept"
title: "CUDA join engine: LBVH candidates and exact refinement"
description: "The GPU core of postgis-cuda: a Karras 2012 LBVH over conservative float bboxes supplies candidate pairs, a warp-per-pair FP64 refinement decides intersects/area/relate exactly, and results stream through join_stream with dedup member expansion back to original rows."
tags: [spatial-joins, cuda, lbvh, gpu, fp64, exact-predicates, de-9im, postgis-compatibility]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T13:53:57.766Z
sources:
  - id: openwiki-source-274b73d2eecc3b7e764b27b6
    resource: repo://daemon/gpujoind.cu
  - id: openwiki-source-52b5ba8994af4122b4eb511d
    resource: repo://daemon/loader.h
  - id: openwiki-source-1ff85f5a95eb26cd9fee63f0
    resource: repo://engine/dedup.h
  - id: openwiki-source-af92885d29717724be4cde4d
    resource: repo://engine/engine.cuh
  - id: openwiki-source-2e12eab86b6756519da9c4f3
    resource: repo://engine/harness.cu
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---

# CUDA join engine: LBVH candidates and exact refinement

The join engine is the header-only CUDA core in
[`engine/engine.cuh`](../../engine/engine.cuh), linked directly into both the
[`gpujoind` daemon](../../daemon/gpujoind.cu) and the
[file harness](../../engine/harness.cu). It answers polygon × polygon
`ST_Intersects` / intersection-area / `ST_Relate` questions — and the pieces
behind `ST_ClusterIntersecting` — in two phases: a cheap **candidate search**
(LBVH over conservative float bounding boxes) followed by an **exact FP64
refinement** of each candidate pair, one warp per pair. Every geometry is FP64
end to end, and the result is designed to match PostGIS row-for-row rather
than approximately (see the [geometry data model](geometry-data-model.md) for
how `DSet` is built and [Distance and buffer joins](distance-and-buffer-joins.md)
for the buffer/distance variants that ride on the same traversal).

```mermaid
flowchart TD
  H["HostSet from daemon loader or harness"] --> D["dedup_set (optional)"]
  D --> S["subdivide_set (optional, parent + synb)"]
  S --> U["upload_set into device DSet"]
  U --> B["build_bvh: Karras 2012 LBVH over float bboxes"]
  U --> J["join_stream driver"]
  B --> J
  J --> T["k_traverse: count pass then pair-write pass"]
  T --> R["k_refine: one warp per candidate pair, FP64"]
  R --> HV["run_heavy: oversized pairs, global edge lists"]
  R --> C["compact: flag select, optional parent fold"]
  C --> CB["callback: host rows or on_device consumer"]
```

The pipeline from a host geometry set to streamed result rows; dedup and
subdivision are the optional host-side stages described on their own pages.

## Candidate search: LBVH over conservative float bboxes

`build_bvh` ([`engine/engine.cuh#L197-L228`](../../engine/engine.cuh)) builds a
GPU LBVH in the style of Karras 2012, entirely on device:

1. `k_bounds_prep` reduces all bbox centres to a global min/max (atomics on an
   order-preserving float→int encoding), and `k_morton` maps each centre to a
   16-bit-per-axis Morton key via bit-interleave (`expand_bits16`).
2. CUB `DeviceRadixSort::SortPairs` sorts the keys, producing `sorted_id`
   (leaf order → original geometry index).
3. `k_build_internal` computes, per object, the LBVH split point with the
   `kdelta` leading-zero metric (the standard Karras 2012 binary search over
   the Morton code), and wires up `left`/`right`/`parent` for the `2n−1` nodes.
4. `k_leaf_bbox` seeds leaf boxes and `k_refit` walks each leaf upward, with an
   `atomicAdd` flag per internal node so the second child to arrive merges its
   sibling's box — a lock-free bottom-up refit.

The tree is built over `DSet.bb`, the **conservative float32 bbox**
(`f_down`/`f_up` round each coordinate one ULP outward after the float cast),
so the float boxes can never exclude a real intersection; the exact FP64
decision happens later, in refinement. Traversal
(`k_traverse`, [`engine/engine.cuh#L233-L258`](../../engine/engine.cuh)) is
one thread per query geometry with an explicit 64-deep stack: pass 0 counts
candidates per query, the driver copies the counts to the host, and pass 1
writes the pair list at offsets from a CUB exclusive scan. With `upper` set
(self-joins) a leaf is emitted only when `leaf >= probe`, so each unordered
pair is tested once.

## The streaming driver: `join_stream`

`join_stream` ([`engine/engine.cuh#L895-L1060`](../../engine/engine.cuh)) is
the entry point both the daemon and the harness call. It walks the probe set
`P` in batches against the build side's `Bvh` and invokes a callback
`cb(pairs, areas, codes, n)` per finished sub-batch, so results start flowing
before the whole join is done. Configuration lives in `JoinOpts` and
`RefineParams`:

| Knob | Meaning |
|---|---|
| `batch_q` (default 2^22) | probe geometries per traversal batch |
| `max_pairs` (default 2^27) | candidate pairs per refinement launch; bounds GPU scratch |
| `upper` | self-join: test each unordered pair once (`a <= b`); callers mirror rows |
| `cancel` | `std::atomic<bool>` checked between batches; the daemon wires it to `Conn::broken` so a vanished client stops the GPU job |
| `no_agg` | debug: report piece pairs instead of folding into parent pairs |
| `on_device` / `device_only` | consume finished batches on the device (e.g. union-find) and/or skip the host copy entirely |
| `prefilter` | optional in-place compaction of the candidate list before refinement |
| `rp.want_area`, `rp.want_relate`, `tol_abs`, `tol_rel`, `eps_par`, `snap_half_ulp` | what to compute and the tolerance regime (see below) |

Two batching subtleties matter for correctness. First, when either side is
subdivided, batch boundaries are extended so that **all pieces of one parent
geometry stay inside one sub-batch** (`h_parent` alignment in the loop);
otherwise a parent's pieces could be split across batches and the per-batch
parent fold would produce duplicate or partial parent rows. Second, a single
probe geometry with ≥ 2^32 candidates is treated as a hard error (`exit(1)`),
because the pair-count scratch is 32-bit.

After refinement, `join_stream` compacts hits on device with
`cub::DeviceSelect::Flagged`. Un-subdivided sets keep flag 1 only. For
subdivided sets (`agg`), it keeps flags 1|2, packs `(parent_a << 32) | parent_b`
keys, radix-sorts them, and `ReduceByKey`s areas (sum, `plus<double>`), relate
evidence (`Sum4` for lengths, `BitOr` for evidence bits) and the hit flag
(`MinU8`, so a flag-1 real contact beats a flag-2 piece-overlap), finally
selecting only parent pairs whose folded flag is 1. That is the invariant from
`subdivide.h`: `intersects(A,B) = OR intersects(A_i,B_j)` over real contacts,
and `area(A∩B) = Σ area(A_i∩B_j)`.

## Exact refinement: warp per pair

`k_refine` ([`engine/engine.cuh#L529-L635`](../../engine/engine.cuh)) gives
each candidate pair one warp. Both polygons are expressed in a common frame —
the probe's origin — through `PV`/`make_pv`, which reconstruct vertices as
`(o_b − o_a) + (v − o_b)`. Because coordinates are stored origin-relative,
that reconstruction is exact (Sterbenz), so vertices shared by neighbouring
polygons stay **bit-identical in every pair frame** (details in
[geometry data model](geometry-data-model.md)).

The warp then:

1. **Collects local edges.** `collect_edges` streams every edge of both
   polygons, keeps those intersecting the padded overlap box `Ov`, and stashes
   them in per-warp shared memory (`Ed` with `syn`/`cut` flags). Pairs whose
   edge lists exceed `CAP` (128, compile-time `CAP_VAL`) are handed to the
   heavy path instead.
2. **Tests boundary contact.** Lane-parallel closed-segment intersection
   (`seg_isect` on the compensated `orient` determinant) decides whether any
   two edges meet — touching counts, as in `ST_Intersects`. A hit only counts
   as `hit` when **neither edge is synthetic** (`synb` bit): subdivision cuts
   must not manufacture boundary contact. `hit_any` records any hit at all,
   including synthetic-only ones (pieces of one parent can overlap only across
   a cut).
3. **Falls back to containment.** If no real boundary meets, the pair
   intersects iff one polygon lies inside the other. A probe vertex per ring
   is classified with `inside_from_c` (parity of crossings relative to a point
   already classified by `pip_full_warp`, whose ray origin sits left of the
   polygon's bbox so "outside" is certain). `probe_vertex` prefers a vertex
   starting a real edge; a subdivision-created corner may lie outside the
   original polygon, so only real-edge vertices decide `hit`, while any
   vertex may trigger `contain_any` (area computation).
4. **Computes area and relate evidence.** Green's-theorem accumulation: each
   edge is split at crossings with the other polygon's edges and at collinear
   overlaps (bounded by `MAXS` = 24 split points and `MAXO` = 8 overlap
   intervals), and `edge_contrib_loc` integrates `x dy − y dx` along the
   boundary chain of A∩B, weighting coincident-edge sub-segments by ½ via the
   product rule for indicator functions. The warp shfl-reduces and reports
   `area = 0.5 · Σ(x·dy − y·dx)`. The sign of each ring's contribution is
   correct because **shells are CCW and holes CW**, normalized at load
   (`ring_area2` orientation in [`daemon/loader.h`](../../daemon/loader.h) and
   `dump_gset.py`); subdivision preserves orientation.

The kernel writes a per-pair flag: `1` = real contact (decides `ST_Intersects`
of the parents), `2` = piece overlap contributing area/evidence only, `0` =
miss. `want_relate` additionally writes a `double4` of boundary-length
evidence (`ai, ao, bi, bo`: A-inside / A-on / B-inside / B-on) and OR bits.

### Heavy path for oversized pairs

If either edge list exceeds shared-memory capacity, the pair index is pushed
into `g_heavy_idx` and `run_heavy`
([`engine/engine.cuh#L760-L788`](../../engine/engine.cuh)) re-processes it:
`k_heavy_count` measures edge counts, CUB scans size global-memory edge lists,
`k_heavy_fill` writes them plus containment bits, `k_heavy_tiles` walks
32-edge tiles (one warp per tile, `atomicAdd`-ing areas and evidence per
parent pair), and `k_heavy_final` upgrades flags. The same predicates are
reused, so results are identical to the fast path, just slower.

## Exactness invariants

Three invariants make the GPU output agree with PostGIS:

- **Bit-identical shared vertices.** Origin-relative FP64 storage plus exact
  origin shifts mean a vertex shared by adjacent polygons evaluates the same
  in every pair frame, so `orient()` (a Kahan-compensated 2×2 determinant with
  exact differences) returns exactly 0 for collinear/shared inputs, and
  `seg_isect` detects shared edges without tolerance.
- **Synthetic-edge masking.** `synb` marks every edge created by a cut.
  Synthetic-edge contact never sets flag 1 (no false `ST_Intersects`),
  real-boundary lengths (`blen`, used by DE-9IM) exclude cut edges, and cut
  endpoints carry a `tol_abs` slack (~1 ulp) in coincidence tests because
  subdivision intersection points are rounded, while all other coincidence
  tests are exact. `left_of` displaces points exactly on an edge's line by a
  fixed infinitesimal, consistently for an edge and its reverse, so a point on
  a shared cut edge lands on exactly one side.
- **Orientation.** The shoelace-style accumulation gives positive area only
  because shells are CCW and holes CW; wrong input orientation would flip the
  sign of hole contributions.

`RefineParams.tol_abs` (default 1e-11 degrees) and `tol_rel` (1e-12) bound
where cut points may deviate; `snap_half_ulp` (off by default) additionally
treats vertices within half an ULP of a line as on it, moving closer to GEOS
noding behaviour.

## ST_Relate: DE-9IM from boundary evidence

With `rp.want_relate`, refinement accumulates, per pair, the lengths of each
polygon's real boundary that lie **strictly inside** the other
(`ai`, `bi`) or **on** its boundary (`ao`, `bo`), plus evidence bits
`REL_TOUCH`, `REL_COIN_SAME`, `REL_COIN_OPP` (boundaries coincide with
interiors on the same / opposite sides). Parent-pair aggregation sums these
lengths (`Sum4`) and ORs the bits (`BitOr`). `de9im_code`
([`engine/engine.cuh#L845-L858`](../../engine/engine.cuh)) then turns the
evidence into the 9-cell DE-9IM matrix (2 bits per cell: F/0/1/2). The
boundary "outside" measure is computed as `total real boundary − inside − on`
using `DSet.blen`, which stays correct under subdivision because inside/on
lengths sum across pieces while the total does not. `de9im_transpose` gives
`relate(b, a)` from `relate(a, b)`, and `de9im_match` implements pattern
matching (`T F * 0 1 2`) so the daemon can filter rows server-side. The daemon
exposes this as the `RELATE` wire op (`gpu_relate`) in
[`daemon/gpujoind.cu`](../../daemon/gpujoind.cu).

## ST_ClusterIntersecting: connected components on device

`cluster_intersecting`
([`engine/engine.cuh#L1215-L1234`](../../engine/engine.cuh)) runs
`join_stream(P, P, …)` with `want_area = 0`, `upper = true`, and
`device_only = true`, and attaches an `on_device` callback that feeds each
finished batch of intersecting pairs into a **lock-free union-find**
(`k_uf_union`): `uf_find` uses L2-coherent loads (`__ldcg`, since L1 is not
coherent with other SMs' atomics) and path halving; union hooks the larger
root under the smaller via `atomicCAS`, making the root the smallest index in
the component. `k_uf_roots` then reads every root into a separate array
(writing roots back into `parent[]` would race with path-halving stores). The
daemon relabels roots densely per row (in order of first row) to produce
`ST_ClusterIntersecting`-style cluster numbers, expanding dedup member rows on
the host.

## Deduplication and member expansion

Real parcel tables contain stacked duplicates — condos, several tax records
for one footprint. `dedup_set` ([`engine/dedup.h`](../../engine/dedup.h))
removes **bit-identical** geometries before anything reaches the GPU: an FNV
hash (`geom_hash`) over ring/vertex counts and raw coordinate bytes groups
candidates, and every same-hash pair is verified with an exact `memcmp`
(`geom_equal`) before being merged, so hash collisions only split groups. The
GPU then joins only distinct geometries; a hit `(ua, ub)` expands to
`members(ua) × members(ub)` original rows, carried by the `moff`/`midx` member
maps. An optional `morton` flag reorders the distinct set in Z-order of bbox
centres for coherent traversal (off by default in the daemon path). Both the
daemon (`Layer::members` + `send_parallel` in `op_join`/`op_relate`) and the
harness (`Side::members`) perform the expansion on the host while encoding
result rows, and self-join mirroring (`ra/rb` swap, DE-9IM transpose for
mirrored rows) happens at the same point.

## Points × polygons

`join_points_stream`
([`engine/engine.cuh#L1112-L1180`](../../engine/engine.cuh)) reuses the same
traversal with `PSetD` point boxes on the probe side; refinement is
`k_pip_pairs`, a ray-casting point-in-polygon that also reports **boundary**
hits (flag 2, on a real edge). Piece results fold to parent polygons with
`MaxU8`, so boundary wins over interior. The DE-9IM of a point/polygon hit is
the constant `DE-9IM_PT_INTERIOR` (`0FFFFF212`) or `DE-9IM_PT_BOUNDARY`
(`F0FFFF212`).

## The file harness

[`engine/harness.cu`](../../engine/harness.cu) is the file-based driver that
exercises the same code paths as the daemon without Postgres: it loads
`.gset`/`.pset` files, and its `Side` struct runs the canonical preparation
order — **dedup → subdivide → upload** — followed by `build_bvh`, then calls
`join_stream`, `join_points_stream`, `cluster_intersecting`, or the buffer
joins depending on flags (`--area`, `--relate`, `--dedup`, `--cluster`,
`--subdiv[-a/-b]`, `--dwithin`, `--erode`). Result rows are expanded through
`Side::members` exactly like the daemon, self-join mirroring included, and
written as `landrecid,sid,isect,area|relate` CSV. Tunables come from the
environment: `BATCH_Q`, `MAX_PAIRS`, `NO_AGG` (raw piece pairs), `NO_UPPER`
(force full self-join matrix), `HEAVY_PROF` (heavy-path timings); building
with `-DPROF` additionally dumps per-pair profiling (`data/prof.bin`).

## See also

- [Geometry data model](geometry-data-model.md) — `HostSet`/`DSet` layout, conservative float bboxes, subdivision metadata.
- [Distance and buffer joins](distance-and-buffer-joins.md) — `ST_DWithin` / eroded-intersects on top of the same traversal.
- [gpujoind daemon](../architecture/gpujoind-daemon.md) — layer residency, wire ops, and how the daemon drives this engine.
