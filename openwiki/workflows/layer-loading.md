---
type: "Workflow"
title: "Workflow: loading a layer into GPU memory"
description: "End-to-end trace of gpu_load/gpu_load_query: parallel binary COPY with TID-range chunking, EWKB parsing and ring orientation, host dedup and subdivision, and FP64 upload into a resident GPU layer."
tags: [layer-loading, ewkb, copy, subdivision, dedup, gpu-memory]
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
  - id: openwiki-source-5820e24ac5886b040cdad2d8
    resource: repo://engine/subdivide.h
  - id: openwiki-source-b390409830f52206d24dd435
    resource: repo://ext/gpu_spatial--0.1.sql
  - id: openwiki-source-6566a1dfda99e02b9d01d4ba
    resource: repo://ext/gpu_spatial.c
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---

# Workflow: loading a layer into GPU memory

`gpu_load` and `gpu_load_query` are the only ways data enters the [gpujoind daemon](../architecture/gpujoind-daemon.md).
Each turns a Postgres table (or an arbitrary query) into one resident GPU "layer": row ids packed in an
`IdStore`, geometry in a flat host set, optional dedup/subdivision transforms, and device buffers
(`DSet` + `Bvh` for polygons, or `PSetD` for points). This page follows that path from SQL to VRAM.

## Entry point: SQL to wire op

The extension functions live in [`ext/gpu_spatial.c`](../../ext/gpu_spatial.c) and are deliberately thin —
no CUDA, no PostGIS, no Postgres-side geometry math:

- `gpu_load(layer, rel, id_column, geom_column, filter, subdivide, dedup)` validates that `rel` exists,
  qualifies the relation name (`quote_qualified_identifier`), applies defaults (`id_column = 'id'`,
  `geom_column = 'geom'`, `subdivide = 0`, `dedup = true`), and sends a `GSP_OP_LOAD` request
  ([`ext/gpu_spatial.c`](../../ext/gpu_spatial.c#L294-L318)).
- `gpu_load_query(layer, query, subdivide, dedup)` sends `GSP_OP_LOAD_QUERY` with the raw query text
  ([`ext/gpu_spatial.c`](../../ext/gpu_spatial.c#L320-L338)).

Both go through `gsp_json_call`: one connection, one request, one JSON reply — the layer summary
produced by the daemon's `build_layer`. The wire framing (token as `args[0]`, length-prefixed UTF-8 args)
is documented on the [Wire Protocol](../architecture/wire-protocol.md) page; the daemon-side LOAD/LOAD_QUERY
argument lists match `protocol.h`.

On the daemon, `handle()` parses the LOAD args into a `LoadSpec` and calls `build_layer(name, spec,
subdivide, dedup, source)`; `source` records provenance (`"table <rel> [where <filter>]"` or `"query"`)
in the layer JSON ([`daemon/gpujoind.cu`](../../daemon/gpujoind.cu#L535-L548)). The `filter` and query
text are executed by the daemon **with its own `--conninfo` credentials**, which is why `--tcp` demands a
token.

## End-to-end flow

```mermaid
sequenceDiagram
    participant SQL as SQL client
    participant EX as gpu_spatial extension
    participant HD as gpujoind handler
    participant PG as Postgres
    participant LD as loader.h load_layer
    participant GPU
    SQL->>EX: gpu_load(layer, rel, ...)
    EX->>HD: GSP_OP_LOAD request
    HD->>LD: build_layer, load_layer(conninfo, spec)
    LD->>PG: enumerate leaf partitions and sizes
    par N libpq connections
        LD->>PG: COPY chunk 1 TO STDOUT FORMAT binary
        LD->>PG: COPY chunk k TO STDOUT FORMAT binary
    end
    PG-->>LD: binary COPY streams of EWKB
    LD-->>HD: LoadedData (ids, polygons or points)
    HD->>HD: optional dedup_set, subdivide_set on host
    HD->>GPU: lock g_gpu, memory check, upload_set, build_bvh
    HD-->>EX: GSP_OK with layer JSON summary
    EX-->>SQL: jsonb
```

*One LOAD request from SQL to resident GPU layer, including the host-side transform phase.*

## Planning chunks: partition walk and TID ranges

`load_layer` ([`daemon/loader.h`](../../daemon/loader.h#L202-L279)) opens one planning connection and,
in table mode, walks inheritance with a recursive CTE over `pg_inherits`, listing every descendant
relation with `relkind IN ('r','m','f')` and its size in blocks
(`pg_relation_size / block_size`). Each leaf becomes one or more chunks:

- Foreign tables (`'f'`) and relations no larger than `pages_per_chunk` (default **16384 pages ≈ 128 MB
  of heap per COPY**, per the `LoadSpec` comment) get a single chunk.
- Larger heap tables are split into TID-range scans: each chunk's `SELECT` gains
  `AND ctid >= '(b0,0)'::tid AND ctid < '(b1,0)'::tid` (the last range is half-open-free, so no row is
  missed at the boundary).
- The `filter` argument (appended as `AND (<filter>)`) and the id/geom column names (escaped with
  `PQescapeIdentifier`) apply to every chunk.

The planning connection is closed immediately; only the workers below stay open.

## Parallel COPY and the EWKB stream

Chunks are fetched by a worker pool: `min(spec.threads, chunks)` threads (default 16, overridden by the
daemon's `--threads`), each opening its own libpq connection, running `SET statement_timeout = 0`, and
pulling chunks from a shared atomic counter. Each chunk runs
`COPY (<SELECT id::text, geom ...>) TO STDOUT (FORMAT binary)`, streamed through `PQgetCopyData` into
an incremental `CopyParser` ([`daemon/loader.h`](../../daemon/loader.h#L126-L189)). Two properties matter:

- **Determinism**: results land in `outs[i]` indexed by chunk order, so merges are order-stable even
  though threads race.
- **Failure containment**: any error (bad stream, connection loss) is captured under a mutex; workers
  check it before starting a new chunk and stop, and the load aborts with the failing chunk's SQL
  snippet.

The parser validates the `PGCOPY\n\377\r\n\0` header (plus flags-extension bytes), then walks field
pairs: `int16` field count (−1 = end of stream), a length-prefixed id, and a length-prefixed geometry
(`l1 < 0` = NULL). The geometry is EWKB as produced by `geometry_send`; `parse_ewkb`
([`daemon/loader.h`](../../daemon/loader.h#L71-L124)) handles:

- **Endianness**: the first byte (1/0) sets the stream's byte order; every `u32`/`f64` read byteswaps
  when needed.
- **Flags**: Z (`0x80000000`), M (`0x40000000`), SRID (`0x20000000`, skipped) and the ISO-WKB variant
  (geometry type ≥ 1000, from which Z/M are re-derived). Extra dimensions are read and **discarded** —
  everything downstream is 2D lon/lat.
- **Supported types**: point (base 1; `POINT EMPTY` has NaN coordinates and is skipped), polygon (base 3),
  and multi-polygon / polygonal geometrycollection (base 6/7, members parsed recursively). Lines and other
  bases are rejected (`return false` → the chunk fails as "malformed COPY stream").

### Orientation normalization

Polygon rings are re-oriented during parsing: ring `k == 0` (the shell) is forced CCW, holes CW, by
reversing the vertex order when the signed area disagrees. The area is computed by `ring_area2`
([`daemon/loader.h`](../../daemon/loader.h#L55-L70)), a deliberately paranoid shoelace formula:

- coordinates are made **relative to the ring's first vertex** (the differences are exact),
- each cross product is decomposed with `fma` into the rounded product plus its exact rounding error,
- the terms are summed with **compensated (Neumaier) summation**.

Why: on absolute lon/lat the products in a shoelace sum cancel catastrophically. A sliver ring of
~1e-14 deg² can come out with the wrong sign under naive arithmetic, and wrong orientation means the
area kernel gives a ring the wrong contribution sign (the engine relies on CCW shells / CW holes).
This mirrors the same concern `scripts/dump_gset.py` solves with a `Fraction` fallback.

### Row accounting and the point/polygon invariant

Every row is counted and classified; three skip counters (`skipped_null`, `skipped_type`,
`skipped_empty`) plus `rows` are merged into `LoadedData` and reported in the layer JSON's `skipped`
total (the per-kind breakdown goes to the daemon log). A geometry whose parse fails, or whose kind
clashes with what the stream already saw (`o.polys && kind == 2` or vice versa), counts as
`skipped_type`; `POINT EMPTY` and ring-less polygons count as `skipped_empty`. Rings with fewer than
4 points are dropped. **A layer can never mix points and polygons**: a point found after polygons (or
the reverse) inside a chunk is skipped per row, and both `run_copy` and `load_layer` also return the
hard error `"layer mixes points and polygons"` if a mixed state somehow survives, so mixed layers fail
loudly instead of producing a broken half-layer.

Row ids are stored in `IdStore` — one packed `std::string` plus a `u64` offset vector — because 157M
uuids as `std::string` would cost ~12 GB of heap overhead. Ids are appended only for rows that produce
geometry, keeping id row `r` in lockstep with loaded row `r`.

## Query mode: a single stream

`gpu_load_query` sets `LoadSpec::sql` instead of a table. `load_layer` then plans exactly one chunk:
`SELECT (q.id)::text, q.geom FROM (<sql>) q(id, geom)` — the caller's query must return `(id, geom)`
columns in that order. Everything after planning (parallel machinery, parsing, orientation, merge) is
identical to table mode; only the chunk plan differs, so a query loads at single-connection speed.

## Host prep: dedup, then subdivision

`build_layer` ([`daemon/gpujoind.cu`](../../daemon/gpujoind.cu#L100-L152)) copies the ids into the new
`Layer`, then transforms polygon data on the host before any GPU work:

1. **Dedup** (on by default): `dedup_set` ([`engine/dedup.h`](../../engine/dedup.h#L51-L124)) removes
   *bit-identical* geometries — stacked parcels, condos, duplicate tax records — via a parallel FNV hash
   sort with exact `memcmp` verification inside hash runs (collisions are split, not merged). It returns
   the distinct set `u` in first-occurrence order plus CSR maps `moff`/`midx` mapping each distinct
   geometry to its member rows; the raw host buffers are freed once dedup replaces them. Join ops
   therefore work only on distinct geometries and expand a hit `(ua, ub)` to `members(ua) × members(ub)`
   when emitting rows. `dedup_set` also has a `morton` option (Z-order of bbox centres) that the daemon
   load path does not use.
2. **Subdivision** (`subdivide > 0`): `subdivide_set` ([`engine/subdivide.h`](../../engine/subdivide.h#L71-L129)),
   the host-side analogue of `ST_Subdivide`. Geometries with more than `maxv` vertices are split
   recursively at the midpoint of the longer bbox side; every ring is clipped against the two half-planes
   with Sutherland–Hodgman in FP64 (`clip_ring`, depth cap 24, degenerate pieces dropped). Pieces
   partition the polygon, so `intersects(A, B) = OR intersects(A_i, B_j)` and areas sum — **provided the
   edges created by a cut are ignored as boundary**. `subdivide_set` tracks that with a synthetic-edge
   flag per vertex (`SubRing.syn`, propagated through clipping) and a `parent[piece]` map back to the
   original geometry; processing is OpenMP-parallel in chunks of 2^15 geometries.
   `256` is the recommended piece vertex count for parcels (per the
   [`ext/gpu_spatial--0.1.sql`](../../ext/gpu_spatial--0.1.sql#L3-L6) comment and the README example).

Note the order: dedup first, subdivision second — subdivision splits the *distinct* geometries, and
`Layer::parent_h` maps pieces to distinct-geometry indices.

## GPU upload

Point layers take the short path: under `g_gpu`, `upload_points`
([`engine/engine.cuh`](../../engine/engine.cuh#L1066-L1076)) copies the absolute FP64 coordinates and
builds conservative float bboxes into a `PSetD`; no dedup, BVH, or memory precheck applies (a point
layer's `n_distinct` equals its row count).

Polygon layers run `upload_set` ([`engine/engine.cuh`](../../engine/engine.cuh#L42-L92)):

- A device-memory **precheck** happens first, under `g_gpu`: an estimate of vertices + per-geometry
  arrays + BVH must fit in free memory with 2 GiB of headroom, otherwise the load fails with an explicit
  "not enough GPU memory" error naming the needed and free amounts.
- `upload_set` computes each geometry's bbox; stores coordinates **origin-relative** (`v − bbox_min`,
  FP64) rather than absolute, so vertices shared by neighbouring polygons stay bit-identical in every
  pair frame (Sterbenz-exact reconstruction) — the invariant the exact touch tests depend on (see
  [Geometry data model](../concepts/geometry-data-model.md)); builds conservative float bboxes
  (`f_down`/`f_up`, ULP-rounded outward) for BVH candidate search; enforces hard limits (rings < 2^32,
  geometries < 2^31, else `exit(1)`); and when subdivided, packs the synthetic-edge flags into a `synb`
  bitmap, sets `parent`, and computes `blen` — the *real* boundary length per parent geometry (cut edges
  excluded), which `ST_Relate` needs to stay correct across pieces.
- Back in `build_layer`, `build_bvh` runs on the device (LBVH over the float bboxes), `cudaDeviceSynchronize`
  confirms completion, and the timings `copy_s` / `prep_s` / `upload_s` are recorded into the layer JSON.

## Publication and snapshot semantics

The new `Layer` is published last, under the `g_reg` mutex: `g_layers[name]` is assigned the new
`shared_ptr`, so a reload of an existing name is an **atomic swap** — the old layer keeps serving
queries (via shared_ptrs held by running ops) until the new one is ready, and is freed by its
destructor (which frees its GPU buffers under `g_gpu`) once no op references it.

Layers are **points-in-time snapshots**: nothing syncs a layer with later table changes.

- To refresh after data changes, re-run `gpu_load` under the same name.
- **After a daemon restart, all layers are gone** (they exist only in GPU memory) and must be reloaded.
- `gpu_unload` / `DROP` removes the entry from `g_layers`.

The returned JSON (also visible via `gpu_layers()` / `gpu_layers_json()`) reports `rows`, `skipped`,
`distinct`, `gpu_geoms`, `vertices`, `subdivide`, `gpu_mb`, and the three phase timings — the primary
operational handle for diagnosing a load (copy-bound vs prep-bound vs upload-bound).

## Invariants and failure modes

| Failure | Where | Behavior |
| --- | --- | --- |
| connect / planning-query error | `load_layer` | `"connect: ..."` or the libpq error; load aborts |
| malformed COPY stream, line type, mixed layer inside a chunk | `parse_ewkb` / `CopyParser` / `run_copy` | chunk fails ("malformed COPY stream") or row skipped (`skipped_type`) |
| mixed points + polygons surviving per-row skips | `run_copy`, `load_layer` | hard error "layer mixes points and polygons" |
| empty polygon layer | `build_layer` | "layer has no polygonal rows" (point layers may be empty by row count) |
| not enough device memory for estimate + 2 GiB | `build_layer` precheck | "not enough GPU memory: need ~X MB, free Y MB" |
| rings ≥ 2^32 or geometries ≥ 2^31 | `upload_set` | prints "set too large" and `exit(1)` — takes the whole daemon down |
| chunk errors under parallelism | worker threads | first error wins; other workers stop before starting new chunks; no partial layer is published |

Two operational notes: the load path holds `g_gpu` only for the memory check + upload + BVH — COPY,
parsing, dedup, and subdivision run outside the GPU lock, so a big load does not block other GPU ops
for its whole duration. And because a LOAD error aborts before publication, retries are safe.

## See also

- [gpujoind daemon internals](../architecture/gpujoind-daemon.md) — `build_layer`, `Layer`, registry, and concurrency.
- [Wire protocol](../architecture/wire-protocol.md) — LOAD/LOAD_QUERY framing and op codes.
- [Geometry data model](../concepts/geometry-data-model.md) — `HostSet`/`DSet` layout and the origin-relative exactness invariants.
