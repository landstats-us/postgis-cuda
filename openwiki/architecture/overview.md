---
type: "Reference"
title: "System architecture: extension, daemon, and GPU engine"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T13:53:57.766Z
sources:
  - id: openwiki-source-274b73d2eecc3b7e764b27b6
    resource: repo://daemon/gpujoind.cu
  - id: openwiki-source-52b5ba8994af4122b4eb511d
    resource: repo://daemon/loader.h
  - id: openwiki-source-17981ac565a98058a2afc6b5
    resource: repo://daemon/protocol.h
  - id: openwiki-source-b2a076761bd5baac885e314f
    resource: repo://docs/technical-details.md
  - id: openwiki-source-b390409830f52206d24dd435
    resource: repo://ext/gpu_spatial--0.1.sql
  - id: openwiki-source-6566a1dfda99e02b9d01d4ba
    resource: repo://ext/gpu_spatial.c
  - id: openwiki-source-f8ac2be6f8c34986088be995
    resource: repo://ext/Makefile
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---


# System architecture: extension, daemon, and GPU engine

postgis-cuda runs spatial joins on an NVIDIA GPU. It is deliberately split into two processes with a
narrow boundary between them:

* **`gpu_spatial`** — a thin PostgreSQL extension written in plain C (`ext/gpu_spatial.c`, built with
  PGXS). It has **no CUDA and no PostGIS linkage**; its only job is to turn SQL function calls into
  requests to the daemon over a unix socket or TCP and stream the answers back as set-returning
  functions.
* **`gpujoind`** — a CUDA daemon (`daemon/gpujoind.cu`) that owns **one GPU** (selected via
  `CUDA_VISIBLE_DEVICES`), loads geometry layers from the database over libpq using the daemon's own
  connection string, and keeps them resident in GPU memory. It links the header-only CUDA engine in
  `engine/` (`engine.cuh`, `buffer.cuh`, `subdivide.h`, `dedup.h`) directly into the daemon binary.
* **`protocol.h`** — the shared wire-format header (`daemon/protocol.h`). The extension is compiled
  with `-I$(srcdir)/../daemon` (`ext/Makefile`) so both sides agree on opcodes and framing.

Postgres and the daemon may run on the same host (unix socket) or on different hosts (TCP).

```mermaid
flowchart TD
    subgraph PGHOST["Postgres host"]
        EXT["gpu_spatial.so<br/>(plain C, no CUDA/PostGIS)"]
    end
    subgraph GPUHOST["GPU host"]
        D["gpujoind daemon<br/>(libpq client + layer registry)"]
        E["CUDA engine<br/>(LBVH, refinement, buffer joins)"]
        L["Resident GPU layers<br/>(FP64 geometries + BVH)"]
    end
    DB[("PostgreSQL<br/>read-only role gpujoind_ro")]
    EXT -- "unix socket or TCP<br/>GSPR wire protocol" --> D
    D -- "parallel binary COPY<br/>(geometry_send / EWKB)" --> DB
    D --> E
    E --> L
```

*Component boundaries: the extension is a pure client; the daemon does all GPU and database work.*

## Request flow

Every SQL call goes through one fresh daemon connection per request: the extension connects, sends a
12-byte header (`GSP_MAGIC "GSPR"`, opcode, argument count), the auth token, then length-prefixed UTF-8
string arguments. The daemon authenticates the token in constant time, dispatches under the `g_gpu`
mutex, and answers either with a JSON document (load/status/introspection ops) or a stream of row
frames terminated by an `nrows == 0` end frame followed by JSON statistics. The extension's SRFs decode
those frames with `tuplestore_putvalues` and emit one SQL tuple per row; a `NaN` area field arrives as
SQL `NULL`. If the client is cancelled or dies, the daemon sees the closed socket via `Conn::broken`
and stops the GPU job (`JoinOpts::cancel`).

```mermaid
sequenceDiagram
    participant Q as Query executor
    participant PG as gpu_spatial SRF
    participant DA as gpujoind
    participant GPU as CUDA engine
    Q->>PG: select gpu_join('parcels','counties')
    PG->>DA: connect, GSPR header + token + args
    DA->>DA: constant-time token check
    DA->>GPU: acquire g_gpu mutex, join_stream on resident layers
    GPU-->>DA: candidate pair batches (device memory)
    loop per result batch
        DA-->>PG: row frames (a_id, b_id, area f64)
        PG-->>Q: tuples into tuplestore
    end
    DA-->>PG: end frame (nrows 0) + JSON stats
    PG->>DA: close connection
```

*One request lifecycle: header, authenticated op, streamed frames, JSON stats tail. See
[Wire Protocol](wire-protocol.md) for the full framing.*

## Resident layers: load once, query many

Layers are the daemon's core state. `gpu_load` / `gpu_load_query` sends a `LOAD` request; the daemon's
loader (`daemon/loader.h`) then:

1. Enumerates the relation (walking inheritance for partitioned tables) and splits it into chunks by
   leaf partition and block range using TID range scans.
2. Fetches chunks in parallel — one libpq connection per thread — running
   `COPY (SELECT id::text, geom ...) TO STDOUT (FORMAT binary)` and parsing the binary COPY stream
   incrementally. Geometry arrives as EWKB (`geometry_send`); the parser accepts points and
   polygonal geometries (Polygon, MultiPolygon, polygonal GeometryCollections), rejects lines, and
   **refuses layers that mix points and polygons**. Rings are re-oriented at load (shells CCW, holes CW)
   using a compensated signed area.
3. On the host, optionally deduplicates identical geometries and subdivides large polygons
   (`subdivide > 0`, like `ST_Subdivide`), then uploads the FP64 vertex buffer to the device, builds the
   BVH on the GPU, and checks free device memory (with 2 GiB headroom) before uploading.

The resulting `Layer` — ids, device `DSet`, `Bvh`, or point set — is registered under its name in
`g_layers` (guarded by the `g_reg` mutex). Joins, clustering, relate, and distance/buffer queries then
run against these resident structures with no further database access.

```mermaid
flowchart TD
    A["gpu_load(layer, rel, ...)"] --> B["enumerate leaf partitions"]
    B --> C["N threads: COPY binary chunks<br/>(TID range scans)"]
    C --> D["parse EWKB, orient rings<br/>(skip null/type/empty rows)"]
    D --> E["host prep: dedup, subdivide"]
    E --> F["upload FP64 set + build BVH<br/>(under g_gpu mutex, memory check)"]
    F --> G["register layer in g_layers"]
```

*The load path: parallel COPY in, prepared and uploaded GPU-resident layer out.*

### Key invariants

* **One daemon per GPU, one GPU job at a time.** Every GPU-touching operation (`op_join`, `op_cluster`,
  `op_relate`, `op_dwithin`, layer upload, `gpu_status`) takes the `g_gpu` mutex, so requests serialize
  even though each connection is handled on its own thread. Running a second daemon against the same
  GPU is not supported.
* **Layers are in-memory snapshots.** A layer is whatever the base table looked like at `gpu_load` time;
  it is never synced with later changes. Reload with `gpu_load` under the same name to refresh it — the
  old copy keeps serving queries until the new one is ready (the registry slot is swapped at the end of
  `build_layer`). **After a daemon restart, all layers are gone and must be loaded again.**
* **The extension is a client only.** `ext/gpu_spatial.c` links nothing but libpq-style socket I/O and
  PostgreSQL server headers; there is no CUDA and no PostGIS linkage in the backend. All geometry math
  happens in the daemon.
* **The daemon uses a read-only database role.** Load runs `COPY ... TO STDOUT` over the daemon's own
  `--conninfo`, which should point at the same database the extension's `regclass` names, using a role
  granted `pg_read_all_data`. The extension never passes credentials to the daemon.
* **Point x point joins are rejected**, and point layers auto-swap into point-in-polygon joins when
  given in polygon position.

## Security and configuration

* **Shared token.** The daemon reads `--token-file` (a non-empty secret); every request must carry it
  as `args[0]` and the daemon compares it in constant time, rejecting mismatches. `--tcp` **requires**
  a token file because the daemon runs SQL with its own credentials; unix-socket deployments can run
  without one. The extension stores it in the superuser-only, hidden GUC `gpu_spatial.token`.
* **GUCs** (both `PGC_SUSET`, prefix reserved): `gpu_spatial.daemon` (`unix:/path` or `tcp:host:port`)
  and `gpu_spatial.token`.
* **SQL surface.** Load/unload functions are revoked from `PUBLIC` (superuser-only in practice); join
  functions are ordinary `VOLATILE` C SRFs returning `SETOF record`, with `ROWS 1000000` estimates so
  the planner treats them as large producers.
* **Cancellation.** The extension closes the socket in a `PG_FINALLY` block; the daemon observes the
  broken connection and aborts the GPU job via the cooperative `JoinOpts::cancel` flag.

## Geometry model and correctness goal

All coordinates are **FP64** end to end — the wire protocol comment states it plainly ("all geometry is
FP64"), and the engine stores `v - origin` differences so shared vertices stay bit-identical. The goal is
**PostGIS equivalence**: results are validated pair-for-pair against PostGIS 3.6 on parcel data (0
missing, 0 extra pairs, identical cluster partitions), with the exactness techniques (compensated
determinants, simulation of simplicity, shared-boundary product rule) documented in
[docs/technical-details.md](../../docs/technical-details.md) alongside the algorithms (LBVH candidate
search, warp-level exact refinement, subdivision, dedup, GPU union-find clustering, WGS84 `ST_DWithin`,
buffer erosion), full benchmarks, and known limitations.

Supported geometry kinds are polygonal geometries and points only; ids travel as text and are cast in
SQL (`a_id::uuid`). See [Geometry Data Model](../concepts/geometry-data-model.md) for how layers are
structured, and [SQL Query Execution](../workflows/sql-query-execution.md) for the function-by-function
API.

## Where to go next

* [gpujoind daemon](gpujoind-daemon.md) — daemon internals: registry, ops, streaming encoders.
* [Postgres extension](postgres-extension.md) — the C client, GUCs, and SRF plumbing.
* [Wire protocol](wire-protocol.md) — frames, opcodes, and row encodings in detail.
