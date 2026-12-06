---
type: "Reference"
title: "Validation and benchmarks"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T13:53:57.766Z
sources:
  - id: openwiki-source-b2a076761bd5baac885e314f
    resource: repo://docs/technical-details.md
  - id: openwiki-source-2e12eab86b6756519da9c4f3
    resource: repo://engine/harness.cu
  - id: openwiki-source-e6d426558ee56e4c0524ec3f
    resource: repo://scripts/bench_amortized.py
  - id: openwiki-source-ce1d9ce9ad92eac7e299224e
    resource: repo://scripts/bench_postgis.sh
  - id: openwiki-source-5205b5a4bd17ae9360176e0e
    resource: repo://scripts/build_engine.sh
  - id: openwiki-source-0e921057adf5110531fbe864
    resource: repo://scripts/compare_relate.py
  - id: openwiki-source-9755f9b57568c7a2b8ad5e1b
    resource: repo://scripts/compare.py
  - id: openwiki-source-6f7eb4bb5938aa257217493f
    resource: repo://scripts/dump_gset.py
  - id: openwiki-source-77ca2a8edf2097d2ebb05642
    resource: repo://scripts/dump_pset.py
  - id: openwiki-source-bb687fa6e3a7ff580b8303dd
    resource: repo://scripts/rewrite_partitions.sh
  - id: openwiki-source-a23d3d0aa967327b71f2e79e
    resource: repo://scripts/truth_sharded.sh
  - id: openwiki-source-6886fc32315253edee855349
    resource: repo://scripts/truth_sql.sh
  - id: openwiki-source-6cd62166c0c56d23790e07a5
    resource: repo://scripts/truth.sh
  - id: openwiki-source-4ef7086100a5243fb658a7aa
    resource: repo://scripts/validate.sh
  - id: openwiki-source-a57db223dcfd76120373b089
    resource: repo://tools/gsp_cat.c
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---


The GPU engine's correctness story is differential testing against PostGIS: every engine mode has a
PostGIS ground-truth CSV, a harness invocation that exercises the same predicate from flat geometry
files, and a comparison script that reduces the two CSVs to a pass/fail verdict (0 missed pairs, 0
extra pairs, area/DE-9IM agreement). This page covers the three layers — truth generation, harness,
comparison — plus the `validate.sh` matrix that ties them together, and the benchmark tooling used for
the performance numbers quoted in [docs/technical-details.md](../../docs/technical-details.md)
(Results and Known limitations sections hold the expected results and the documented divergences).

```mermaid
flowchart TD
  PG["PostGIS database"] -->|"truth.sh / truth_sql.sh / truth_sharded.sh"| T["truth CSVs in data/"]
  PG -->|"dump_gset.py / dump_pset.py"| GS[".gset / .pset files in data/"]
  GS --> H["build/harness (engine/harness.cu)"]
  H --> G["GPU output CSV"]
  T --> C["compare.py / compare_relate.py"]
  G --> C
  C --> V["validate.sh matrix: FN, FP, area error, DE-9IM"]
```

Validation data flow: PostGIS produces the truth CSVs and the flat layer dumps; the harness consumes
the dumps and produces GPU CSVs; the comparison scripts join truth against GPU output.

## Data preparation: .gset and .pset files

The harness reads layers from two flat binary formats, produced directly from Postgres by
`scripts/dump_gset.py` and `scripts/dump_pset.py` (both take an output path and a `select <id>, geom
from ...` query; connection via `PG_DSN`, defaulting to `host=graybase dbname=landstats user=claude`):

* **`.gset`** (polygon sets): a little-endian file with a `GSET` magic and version header, then
  `geom_ring_off[n+1]` (per-geometry ring index), `ring_vert_off[nrings+1]` (per-ring vertex index),
  and an `f64` vertex array. Rings are closed (first == last) and orientation is normalized — shells
  CCW, holes CW — because the area kernels rely on it. The orientation decision uses a signed area
  computed relative to the ring's first vertex (absolute lon/lat products cancel catastrophically for
  sliver rings), falling back to exact rational arithmetic when the float result is too small to
  trust. IDs are written alongside as `OUT.gset.ids`, one per line.
* **`.pset`** (point sets): a `PSET` header plus an `f64 xy[n*2]` array and `OUT.pset.ids`, produced
  with `st_x`/`st_y` so only 2D coordinates survive.

Unparseable geometries are skipped (with a count), rings shorter than 4 vertices are dropped, and
only 2D polygons/multipolygons are supported (Z/M dropped).

The truth data itself lives in partitioned tables (`combine.parcel_enriched_19103` etc.);
`scripts/rewrite_partitions.sh` is the operational companion for keeping those tables compact —
it rewrites (`VACUUM FULL + ANALYZE`) every leaf partition of a partitioned table, largest first,
P at a time, with `lock_timeout` so busy partitions fail fast and are retried in later passes, and
logs heap/total size before and after. It does not touch query semantics, but it directly affects the
PostGIS timings that ground truth and benchmarks are measured against.

## Ground truth: PostGIS CSVs

Truth CSVs have the header `landrecid,sid,isect,area` (or `relate` in place of `area` for DE-9IM
truths), where `sid` is the other side's `ctid`. Three scripts generate them:

* **`scripts/truth.sh <soils|wetlands> <out.csv>`** — the simple single-connection truth for one
  county: a `\copy` of `st_intersects` + `st_area(st_intersection(...))` over
  `combine.parcel_enriched` joined to the SSURGO soils or USFWS wetlands table, with
  `max_parallel_workers_per_gather=0` for a single-core baseline and `\timing on` so the same run
  also yields PostGIS baseline timing.
* **`scripts/truth_sharded.sh <layer> <geoid> <out.csv> [N=48]`** — the same join over N concurrent
  `psql` connections, hash-sharded by `abs(hashtext(p.landrecid::text)) % N`, concatenating the
  shard CSVs and reporting wall time. This doubles as the N-core PostGIS timing baseline.
* **`scripts/truth_sql.sh <out.csv> <N> "<query template>"`** — the general form: the template must
  contain `{i}` and `{n}` and must produce `(a_id, b_id, isect, area)`; the script runs N shards
  concurrently, merges them under one header, and surfaces per-shard errors. `CONN` selects the
  server (default `-h graybase -U claude -d landstats`). Distance and buffer truths are built with
  this from `st_dwithin(a.geom::geography, b.geom::geography, d)`, and buffered intersects from a
  table of `st_buffer(geom::geography, -1)::geometry` with a GiST index joined by `st_intersects`.

Because `sid` is a `ctid`, the truth is stable only against an unchanged table; `rewrite_partitions.sh`
(`VACUUM FULL`) rewrites physical rows, so truths must be regenerated after such a rewrite.

## The harness: `engine/harness.cu` → `build/harness`

`scripts/build_engine.sh` compiles `engine/harness.cu` with nvcc into `build/harness`, a standalone
driver that links the header-only engine (`engine.cuh`, `buffer.cuh`, `subdivide.h`, `dedup.h`)
without the daemon or Postgres. Usage:

```
harness P.gset|P.pset R.gset [--area] [--out f.csv] [--reps N]
        [--subdiv N | --subdiv-a N --subdiv-b N] [--dedup] [--cluster] [--relate]
        [--dwithin D | --erode R[,RB]]
```

`--dwithin D` / `--erode R[,RB]` switch the join into meters-mode `ST_DWithin(geography)` and
`ST_Intersects(ST_Buffer(geography, -R), ...)` paths respectively; `.pset` first sides run the
point-in-polygon / points-dwithin paths. `--area` requests intersection areas, `--relate` DE-9IM
matrices, `--cluster` runs `ST_ClusterIntersecting` over P (emitting `id,cluster` rows), and
`--dedup` / `--subdiv*` exercise the same layer preprocessing the production loader performs.

Two host-side structures matter for what is actually being tested:

* **`Side`** — one join side prepared for the GPU: optionally deduplicated (`dedup_set`), then
  optionally subdivided (`subdivide_set`, producing pieces plus parent/synthetic-edge metadata). If
  `--subdiv-a` and `--subdiv-b` differ (or the sides differ), R gets its own `Side`. Results are
  expanded back to original rows through the dedup membership table, and for self-joins the mirrored
  row `(b, a)` is emitted with the transposed DE-9IM matrix — so the CSVs the comparison scripts see
  are per-original-row, matching what PostGIS SQL returns.
* **Environment knobs** — the harness reads `BATCH_Q` (candidate batch size), `MAX_PAIRS` (cap on
  buffered pair output), `NO_AGG` (dump raw piece pairs instead of aggregated rows), and `NO_UPPER`
  (force the lower-triangular self-join off), which exist to explore engine configuration without
  recompiling. `--reps N` repeats the join so timing lines can be averaged.

Output is a CSV in the same shape as the truth files — `landrecid,sid,isect,area` or
`landrecid,sid,isect,relate` — plus timing breakdown lines (`traverse/refine/compact/d2h` milliseconds,
candidate/hit counts) that `validate.sh` scrapes into its summary table.

## Comparison scripts

* **`scripts/compare.py truth.csv gpu.csv`** — the general comparator. It keys rows by
  `landrecid|sid`, computes set intersection, and reports `missed(FN)` and `extra(FP)` counts, the
  truth/gpu area sums and their relative error, per-pair absolute and relative area error (median,
  p99, max), and — with `LAT` set — those errors converted to m² using an approximate
  degrees-to-meters factor at the sample latitude. With `SELFJOIN=1` it keeps only rows where
  `landrecid < sid` (UUID text order), since self-join truths are canonically one row per unordered
  pair. It also breaks down misses into "truth area > 0" vs touching-only, and extras into real
  overlaps vs zero-area pairs.
* **`scripts/compare_relate.py truth.csv gpu.csv`** — for DE-9IM: an outer merge on `(landrecid, sid)`
  reporting missed, extra, and `relate_mismatch` counts with the mismatch rate; on mismatch it prints
  the top `(truth, gpu)` matrix pairs and writes the offending rows to `<gpu.csv>.mismatch.csv` for
  inspection. Same `SELFJOIN` normalization.

## `scripts/validate.sh`: the regression matrix

`./scripts/validate.sh` runs the whole matrix against `build/harness` (GPU selected via
`CUDA_VISIBLE_DEVICES`, default 3) and prints one line per case. Four helpers implement the checks:

* `check` — runs the harness with `--reps 2`, pipes the output through `compare.py`
  (`SELFJOIN`/`LAT` set per case) and prints FN/FP, the relative area-sum error, the max absolute
  area error in m², and the timing fields.
* `cluster` — runs `--cluster --dedup --subdiv 256` and verifies with an inline pandas snippet that
  the GPU cluster assignment and the truth partition agree in both directions (each truth cluster
  maps to exactly one GPU cluster and vice versa), printing `identical_partition=True/False`.
* `pairs` — like `check` but for pair-set-only truths (dwithin and eroded intersects), reporting the
  `truth pairs=...` agreement line without area stats.
* `relate` — runs with `--relate --reps 1` and takes the first line of `compare_relate.py`.

The covered cases (Johnson County FIPS 19103 always; Los Angeles County 06037 too, unless the `quick`
argument truncates the run after the Johnson block):

| Case | Predicate exercised |
|---|---|
| parcels x soils, x counties | `ST_Intersects` + `st_area(st_intersection)` |
| `--subdiv 64/256` variants | subdivision + fold-back of piece results |
| `--dedup` variants | duplicate-geometry storage and row expansion (self-join truths) |
| `--cluster --dedup --subdiv 256` | `ST_ClusterIntersecting` partition equality |
| `--relate --dedup --subdiv 64/256` | DE-9IM matrices vs `ST_Relate` (parcel-parcel, parcel-county, address-parcel) |
| `--dwithin 5`, `--dwithin 1000` | `ST_DWithin(geography)` in meters, self and cross joins |
| `--erode 1` | negative-buffer intersects (parcel x parcel and address-in-buffer) |
| `.pset` address layers | point-in-polygon and points-dwithin paths |

Expected output is `missed(FN)=0 extra(FP)=0` for every pair check, `identical_partition=True` for
cluster, and near-zero area error; DE-9IM cases report small mismatch rates that are analyzed in the
"Known limitations" section of [docs/technical-details.md](../../docs/technical-details.md) (GEOS
rounds intersection points, exact arithmetic does not). The one documented pair-level divergence is
the LA parcels x parcels dwithin case: PostGIS reports 21 extra pairs 7–12 m apart that the GPU —
and `_ST_DWithinUncached` and UTM distance — reject (a PostGIS cached-path bug), noted in a comment
next to the corresponding `pairs` check in `validate.sh`.

## Benchmark tooling

* **`scripts/bench_postgis.sh soils|wetlands [workers...]`** — the PostGIS scaling curve for a
  county sample, in two modes: mode A runs the intersects + area aggregate as one in-SQL parallel
  query at `max_parallel_workers_per_gather` = 0, 1, 2, 4, ..., with `enable_seqscan=off` so the
  planner does not drive from a parallel seq scan of the national layer; mode B runs N concurrent
  connections over hash shards (as in `truth_sharded.sh`) and aggregates the per-shard counts and
  area sums. It emits one CSV row per configuration (`mode,workers,launched,ms,pairs,area_sum`),
  which is where the "N conns" reference times in the results tables come from.
* **`scripts/bench_amortized.py SOCKET`** — end-to-end benchmarks *including* the one-time layer
  load. It drives a running `gpujoind` through `build/gsp_cat.next` (the raw protocol client,
  authenticated with `GSP_TOKEN`): loads every benchmark dataset (`b_parcels_*`, `b_counties`,
  `b_soils_*`, `b_addr_06037`) from its Postgres table or bbox query into the daemon, records the
  load wall time, then runs each of the 16 workloads in stats mode (rows counted, not delivered to
  SQL) and prints a Markdown table of Load / Query / Load+query alongside the recorded PostGIS
  reference time. Layers are dropped at the end unless `--keep`.
* **`tools/gsp_cat.c` → `build/gsp_cat`** — a minimal raw-protocol client: it connects to the daemon
  socket, sends one request (`GSP_MAGIC`, op, token, args) and drains the framed result stream,
  printing `rows=... bytes=... time=... (Mrows/s, MB/s)` plus the JSON stats frame. It is the
  throughput/debugging primitive and the transport `bench_amortized.py` builds on.

The harness itself doubles as a microbenchmark driver: its `--reps` loop and per-stage timing lines
(traverse / refine / compact / d2h, candidate and hit counts) are the numbers behind the engine-stage
breakdowns, and the `BATCH_Q` / `MAX_PAIRS` / `NO_AGG` / `NO_UPPER` environment knobs let
configuration be varied without a rebuild.

## Where expectations are recorded

Pass/fail expectations are not encoded as golden files: `validate.sh` prints the metrics and a human
judges them, with the canonical result set and the accepted divergences documented in
[docs/technical-details.md](../../docs/technical-details.md) — the **Results** section holds the
speedup tables and the exact-match statement, and **Known limitations** catalogs the modeled
divergences (GEOS buffer simplification and snap-rounding, `ST_DWithin` great-circle handling, DE-9IM
sub-ulp disagreements, etc.).
