---
type: "Reference"
title: "gpu_spatial Postgres extension (SQL API and client)"
description: "The gpu_spatial extension is a thin, pure-C Postgres client for gpujoind: SQL functions that encode wire-protocol requests, stream daemon results as set-returning functions, and are configured through the gpu_spatial.daemon and gpu_spatial.token GUCs."
tags: ["postgres-extension", "sql-api", "wire-protocol", "set-returning-functions", "guc", "gpujoind"]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T13:53:57.766Z
sources:
  - id: openwiki-source-17981ac565a98058a2afc6b5
    resource: repo://daemon/protocol.h
  - id: openwiki-source-b390409830f52206d24dd435
    resource: repo://ext/gpu_spatial--0.1.sql
  - id: openwiki-source-6566a1dfda99e02b9d01d4ba
    resource: repo://ext/gpu_spatial.c
  - id: openwiki-source-f0d0ee6cc357d8cf7d6f9624
    resource: repo://ext/gpu_spatial.control
  - id: openwiki-source-f8ac2be6f8c34986088be995
    resource: repo://ext/Makefile
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---

# gpu_spatial Postgres extension (SQL API and client)

`gpu_spatial` is the PostgreSQL-side half of the system: a single plain-C source file
(`ext/gpu_spatial.c`) that links **neither CUDA nor PostGIS**. Its whole job is to translate SQL
function calls into requests to the [gpujoind daemon](gpujoind-daemon.md) over a unix socket or TCP,
using the [wire protocol](wire-protocol.md), and to stream the daemon's answers back as set-returning
functions (SRFs) or `jsonb` documents. Geometry never enters the backend: layers live in GPU memory
inside the daemon, and every call is one short-lived connection per request.

## Packaging and build

The extension is a standard PGXS module built from the repository root with
`make -C ext PG_CONFIG=<path-to-pg_config>` (the top-level `Makefile` forwards `all install
installcheck uninstall clean` into `ext/`; see [Build and deploy](../operations/build-deploy.md)).
`ext/Makefile` compiles `gpu_spatial.o` with `-I$(srcdir)/../daemon` so the shared `daemon/protocol.h`
header — magic, opcodes, status codes, and the frame layout — is the single source of truth for both
sides of the socket. `ext/gpu_spatial.control` declares the extension `relocatable`, `superuser = true`
(installing it requires superuser), with `default_version = '0.1'` and library `$libdir/gpu_spatial`.
The one SQL file, `gpu_spatial--0.1.sql`, creates all functions and then revokes
`gpu_load`, `gpu_load_query`, and `gpu_unload` from `PUBLIC`; the query functions are open to all
roles. No `shared_preload_libraries` entry is needed — the library loads on first function use.

## GUCs and `_PG_init`

`_PG_init` defines two custom GUCs, marks the `gpu_spatial` prefix reserved, and stores the values in
static pointers:

| GUC | Default | Level | Purpose |
| --- | --- | --- | --- |
| `gpu_spatial.daemon` | `unix:/var/run/gpu_spatial/gpujoind.sock` | `PGC_SUSET` | Daemon address: `unix:/path/to/socket` or `tcp:host:port`. |
| `gpu_spatial.token` | empty | `PGC_SUSET` + `GUC_SUPERUSER_ONLY \| GUC_NO_SHOW_ALL` | Shared secret sent as `args[0]` of every request; must match the daemon's `--token-file`. |

Both are superuser-settable only, and the token is additionally hidden from `SHOW ALL`, so ordinary
sessions can use the extension without being able to read or change the secret. The address must start
with `unix:` or `tcp:`; anything else is an error at connect time.

## Client mechanics

### Connection and error mapping

`gsp_connect` parses the `gpu_spatial.daemon` value: `unix:` connects an `AF_UNIX` socket to the path
after the prefix; `tcp:` splits at the **last** colon into host and port, resolves via `getaddrinfo`,
and connects. Every failure path — malformed address, unresolved host, refused connection, `send`,
`poll`, `read` failure, or a closed connection mid-stream — is mapped to `ereport(ERROR, ...)`, so a
dead daemon surfaces as a normal SQL error (connection failures carry `ERRCODE_CONNECTION_FAILURE`
with a hint to start `gpujoind` or set `gpu_spatial.daemon`). Reads use a 1 MiB buffered reader
(`gsp_fill`/`gsp_take`) with a 100 ms `poll` timeout inside the fill loop, and every loop iteration
calls `CHECK_FOR_INTERRUPTS()`, so query cancellation unblocks the client promptly.

### Request encoding

Each call builds a fresh `GspConn`: `gsp_send_request` appends a 12-byte header
(`GSP_MAGIC` `0x52505347` "GSPR", opcode, `nargs + 1`), then the 4-byte length + bytes of the token
from `gpu_spatial.token`, then each argument as a `u32`-length-prefixed UTF-8 string. All arguments are
strings — booleans become `"1"`/`"0"`, distances are formatted with `%.17g` after a finite check — and
the opcodes (`GSP_OP_LOAD` … `GSP_OP_DWITHIN`) and framing come from `daemon/protocol.h`.
`gsp_check_status` reads the response status; a `GSP_ERR` status becomes an `ereport(ERROR)` carrying
the daemon's message. Simple request/response ops (`gpu_load`, `gpu_load_query`, `gpu_unload`,
`gpu_status`, `gpu_layers_json`) run through `gsp_json_call`, which sends the request, checks status,
reads one JSON string, and converts it with `jsonb_in`; the socket is closed in a `PG_FINALLY` block
so it is released even on error.

### SRF streaming via tuplestore

Row-producing operations (`gpu_join`, `gpu_relate`, `gpu_dwithin`, `gpu_intersects_buffered`,
`gpu_cluster_intersecting`) all funnel through `srf_call`: it calls `InitMaterializedSRF`, opens the
connection, sends the request, checks status, then loops in `stream_rows`. Each response frame starts
with a `u32` row count; `nrows == 0` ends the stream, `nrows == GSP_FRAME_ERR` is a mid-stream error
raised via `ereport(ERROR)`, and any other count means the frame carries that many rows, decoded by a
per-op row callback (`join_row`, `relate_row`, `cluster_row`, `pair_row`) that reads wire fields and
pushes a tuple with `tuplestore_putvalues`. Join-row ids are length-prefixed `u16` strings copied into
static buffers; a `NaN` area field becomes SQL `NULL`. After the end frame the client reads the final
JSON statistics document and caches it (see below). The connection is closed in `PG_FINALLY` — on
cancellation the daemon sees the closed socket and stops its GPU job, so the extension needs no
cancel protocol of its own.

```mermaid
sequenceDiagram
    participant SQL as SQL caller
    participant EXT as gpu_spatial.so
    participant D as gpujoind
    SQL->>EXT: SELECT * FROM gpu_join(a, b)
    EXT->>EXT: InitMaterializedSRF, gsp_open (fresh connection)
    EXT->>D: header GSPR + op + nargs, token, string args
    D-->>EXT: status u32 (GSP_OK or GSP_ERR + message)
    loop row frames
        D-->>EXT: u32 nrows, then nrows rows
        EXT->>EXT: row callback, tuplestore_putvalues
    end
    D-->>EXT: u32 0 (end), then u32 len + JSON stats
    EXT->>EXT: cache stats in TopMemoryContext, close fd
    EXT-->>SQL: materialized SRF result set
```

*One call per connection: the extension streams frame-by-frame into a materialized tuplestore, then closes the socket.*

### Stats-mode calls and `gpu_last_stats` caching

`gpu_join_stats`, `gpu_dwithin_stats`, and `gpu_intersects_buffered_stats` send the same opcodes with
an extra `"stats"` argument telling the daemon to skip row delivery. The client consumes any frames
(a non-empty frame in stats mode is itself an error), reads the trailing JSON statistics document,
caches it, and returns it as `jsonb`. The cache lives in `last_stats`, a string duplicated into
`TopMemoryContext` by `set_last_stats`, so it survives across sessions in the backend;
`gpu_last_stats()` returns it (or `NULL` before any stats-producing call has run in that backend).

## SQL surface (`gpu_spatial--0.1.sql`)

### Layer management (revoked from PUBLIC)

- `gpu_load(layer, rel, id_column='id', geom_column='geom', filter=NULL, subdivide=0, dedup=true)` —
  loads (or replaces) a resident layer from a table. The C function resolves the `regclass` to a
  fully qualified, quoted identifier and sends it to the daemon, which reads it from its own
  `--conninfo` connection (partitioned tables are read in parallel per partition and block range).
  `subdivide > 0` splits high-vertex polygons; `dedup` stores identical geometries once. Returns the
  daemon's JSON load summary.
- `gpu_load_query(layer, query, subdivide=0, dedup=true)` — loads from an arbitrary query returning
  `(id, geom)`. The query text is raw SQL forwarded verbatim.
- `gpu_unload(layer)` — drops a layer; returns the `bool` scalar extracted from the daemon's JSON
  reply.

### Introspection

- `gpu_status()` — device, free memory, loaded layers (JSON).
- `gpu_layers_json()` / `gpu_layers()` — the resident layer list; `gpu_layers` is a SQL-language SRF
  that unpacks the JSON array with `jsonb_to_recordset` into columns (`layer`, `kind`, `rows`,
  `"distinct"`, `gpu_geoms`, `vertices`, `subdivide`, `gpu_mb`, `copy_s`, `prepare_s`, `upload_s`,
  `source`), one of the few pieces of SQL surface implemented in SQL rather than C.
- `gpu_last_stats()` — the cached statistics of the last join/cluster/dwithin call in this backend.

### Spatial queries

- `gpu_join(a, b, with_area=true, self_pairs='all')` → `(a_id, b_id, area)` — every intersecting pair
  of two resident layers, with `area = ST_Area(ST_Intersection(a.geom, b.geom))` when `with_area`.
  Point layers give point-in-polygon joins. `self_pairs = 'distinct'` (only meaningful when `a = b`)
  returns each unordered pair once — `a_id` ordered before `b_id` by load order — and drops
  self-joins.
- `gpu_intersects(a, b, self_pairs)` and `gpu_intersection_area(a, b, self_pairs)` are SQL wrappers of
  `gpu_join` with `with_area` off/on respectively.
- `gpu_join_stats(a, b, with_area, self_pairs)` — the same join without row delivery; `jsonb` with row
  count and `area_sum` plus timings.
- `gpu_relate(a, b, pattern=NULL, self_pairs='all')` → `(a_id, b_id, relate)` — the DE-9IM matrix of
  `ST_Relate(a.geom, b.geom)` for every intersecting pair; with a pattern (`'T*T***T**'`) only
  matching pairs are returned, like `ST_Relate(a, b, pattern)`. Disjoint pairs (`FF*FF****`) are
  never returned. Rows carry a fixed 9-character matrix string.
- `gpu_dwithin(a, b, distance, self_pairs)` → `(a_id, b_id)` — `ST_DWithin(a::geography,
  b::geography, distance)` in meters, measured between boundaries (WGS84 ellipsoid, edges straight in
  lon/lat); point layers work on either side. `gpu_dwithin_stats` is the no-rows variant.
- `gpu_intersects_buffered(a, b, buffer_a, buffer_b, self_pairs)` → `(a_id, b_id)` —
  `ST_Intersects(ST_Buffer(a::geography, buffer_a), ST_Buffer(b::geography, buffer_b))` in meters
  **without building buffer polygons**. The sign rule is strict: both buffers must be `≤ 0`, or both
  `≥ 0`. Negative buffers erode (e.g. `-1, -1` finds pairs overlapping by more than a sliver); `0`
  leaves a side unbuffered (points must be `0`); and when both are `≥ 0` the daemon computes it as
  `gpu_dwithin(a, b, buffer_a + buffer_b)` (round buffers with 8 segments per quarter circle, unlike
  GEOS). `gpu_intersects_buffered_stats` is the no-rows variant. In the wire protocol both distance
  functions share opcode `GSP_OP_DWITHIN` with a mode argument (`"dwithin"` or `"buffer"`).
- `gpu_cluster_intersecting(layer)` → `(id, cluster_id)` — connected components of intersecting
  geometries, window-function style (`ST_ClusterIntersecting`); each row is a `u16` id plus a `u32`
  cluster number.

All C SRFs are declared `ROWS 1000000` so the planner assumes high cardinality; the functions are
`VOLATILE` because the daemon-side layer contents and statistics change independently of the SQL call.

## Relationship to the rest of the system

The extension owns no geometry state and no GPU interaction; the daemon owns layers, the GPU, and all
computation, and pulls table data with its own libpq connection. The shared boundary is
`daemon/protocol.h` plus the string-only request framing described in the
[wire protocol](wire-protocol.md) page; the daemon's lifecycle, layer registry, and cancellation
behavior are covered in [gpujoind internals](gpujoind-daemon.md). Correctness of the GPU results is
validated pair-for-pair against PostGIS ground truth by `scripts/validate.sh`, not by any test inside
the extension itself.
