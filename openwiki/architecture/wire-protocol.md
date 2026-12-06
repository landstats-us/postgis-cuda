---
type: "Reference"
title: "GSP wire protocol and authentication"
description: "The binary request/response protocol shared by gpujoind and the gpu_spatial Postgres extension: GSP framing, op codes, streaming row layouts, mid-stream errors, and token authentication."
tags: [wire-protocol, framing, streaming, authentication, gpujoind, postgres-extension]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T13:53:57.766Z
sources:
  - id: openwiki-source-274b73d2eecc3b7e764b27b6
    resource: repo://daemon/gpujoind.cu
  - id: openwiki-source-17981ac565a98058a2afc6b5
    resource: repo://daemon/protocol.h
  - id: openwiki-source-6566a1dfda99e02b9d01d4ba
    resource: repo://ext/gpu_spatial.c
  - id: openwiki-source-a57db223dcfd76120373b089
    resource: repo://tools/gsp_cat.c
generated: { by: "openwiki/0.9.0", at: "2026-12-06T13:53:57.766Z" }
---

# GSP wire protocol and authentication

All communication between the [gpujoind daemon](gpujoind-daemon.md) and its clients is a small, hand-rolled binary protocol defined in [daemon/protocol.h](../../daemon/protocol.h) ("GSP", little endian). The same header is compiled into three programs: the daemon (`daemon/gpujoind.cu`), the Postgres extension (`ext/gpu_spatial.c`), and the raw debugging client `tools/gsp_cat.c`. Because there is no schema negotiation or code generation, the header is the single compatibility contract: any change to framing, op codes, or row layouts must be made in sync across the daemon and both clients.

## Message framing

A request is one shot per connection — the client connects, sends exactly one request, reads the whole response, and closes:

```
request : u32 magic = GSP_MAGIC (0x52505347, "GSPR")
          u32 op
          u32 nargs
          nargs x { u32 len, bytes }      ; all args are UTF-8 strings
```

`args[0]` is always the authentication token (empty string when the daemon runs without `--token`); the op's own arguments follow. A response starts with a `u32` status:

- `GSP_OK` (0): scalar ops answer with `u32 len, JSON text`; streaming ops start a frame stream (below).
- `GSP_ERR` (1): `u32 len, message` — the request failed before any rows were produced.

## Operation codes and arguments

The nine op codes and their argument lists (after the token is stripped):

| Op | Value | Args | Response |
| --- | --- | --- | --- |
| `GSP_OP_LOAD` | 1 | layer, table, id_col, geom_col, filter, subdivide, dedup | JSON layer summary |
| `GSP_OP_LOAD_QUERY` | 2 | layer, sql, subdivide, dedup | JSON layer summary |
| `GSP_OP_DROP` | 3 | layer | JSON `true`/`false` |
| `GSP_OP_LIST` | 4 | — | JSON array of layer summaries |
| `GSP_OP_STATUS` | 5 | — | JSON device/layer status |
| `GSP_OP_JOIN` | 6 | layer_a, layer_b, want_area (`"1"`/`"0"`), self_pairs (`"all"`/`"distinct"`), optional `"stats"` | streamed rows + JSON stats |
| `GSP_OP_CLUSTER` | 7 | layer | streamed rows + JSON stats |
| `GSP_OP_RELATE` | 8 | layer_a, layer_b, pattern ("" = all intersecting pairs), self_pairs | streamed rows + JSON stats |
| `GSP_OP_DWITHIN` | 9 | layer_a, layer_b, mode, dist_a, dist_b, self_pairs, optional `"stats"` | streamed rows + JSON stats |

Scalar semantics: `subdivide`/`dedup` are parsed with the daemon's `to_int`/`to_bool` helpers (empty string = default; truthy strings are `1`, `t`, `true`, `on`), so all geometry loaded through the protocol is FP64. `DWITHIN` mode `"dwithin"` means `ST_DWithin(a, b, dist_a)`; mode `"buffer"` means `ST_Intersects(ST_Buffer(a, dist_a), ST_Buffer(b, dist_b))` with both buffers ≤ 0 (erosion) or both ≥ 0, in meters with geography semantics. Distances are serialized by the extension with `psprintf("%.17g")` and rejected unless finite (`f8_arg`).

## Streaming frames and mid-stream errors

The four spatial ops do not fit a single JSON document, so after the initial `GSP_OK` status they emit a stream:

```
frame  : u32 nrows, nrows rows      ; repeated until nrows == 0 (end of stream)
stats  : u32 len, JSON text         ; timing/count statistics for the whole run
error  : u32 nrows == GSP_FRAME_ERR (0xFFFFFFFF), u32 len, message
```

Each frame is `{ u32 nrows, rows... }`; the stream terminates with a zero-count frame, then the JSON stats document follows. If the GPU job throws **after** rows have already started flowing, the daemon cannot send a normal `GSP_ERR` — the `handle()` catch block checks `Conn::streaming` and, in that case, emits a `GSP_FRAME_ERR` frame with the message instead. This is the only mid-stream error channel: once a stream starts, a failure looks like one more frame with the sentinel count, and the client must stop reading rows there.

Per-op row layouts (ids are length-prefixed with `u16`, values little endian):

| Op | Row layout |
| --- | --- |
| JOIN | `u16 la, a_id, u16 lb, b_id, f64 area` — area is `NaN` when not requested (and always `NaN` for DWITHIN rows, which reuse this layout) |
| CLUSTER | `u16 la, id, u32 cluster` — dense cluster numbers numbered from 0 in order of first row |
| RELATE | `u16 la, a_id, u16 lb, b_id, char[9]` — a DE-9IM intersection matrix as 9 ASCII characters |

The extension maps these onto SQL datums directly: `join_row` turns a `NaN` area into a SQL NULL for the third column, and `relate_row` builds a 9-character text value.

## Daemon side: `Conn`, `handle()`, and limits

On the server, a `struct Conn` wraps the accepted fd with `read_full`/`write_full` (EINTR-tolerant, `MSG_NOSIGNAL`, with a `std::atomic<bool> broken` flag set when a send fails so in-flight GPU joins can cancel via `JoinOpts::cancel`), plus helpers `u32`, `str`, `ok_json`, `error`. `Conn::streaming` records that a result stream has begun, which is what diverts later exceptions to `GSP_FRAME_ERR`.

`handle(fd)` — one detached thread per connection — parses and authenticates the request:

1. Reads the 12-byte header; closes the connection silently unless the magic is `GSP_MAGIC` and `nargs <= 64` (**hard cap of 64 arguments**).
2. Reads each length-prefixed arg; closes silently if any length exceeds **64 MB** (`64u << 20`) or the body is short.
3. Authenticates: `args[0]` is compared against the configured `g_token` **constant-time** — a length XOR folded over all token bytes, with a zero-length mismatch seeding the accumulator — then the token is erased from the arg vector before dispatch. A bad token logs `rejected request: bad token`, replies `GSP_ERR "authentication failed"`, and closes.
4. Dispatches on the op code. Unknown op → `GSP_ERR "unknown op"`; any exception thrown during an op becomes a `GSP_ERR` (or a `GSP_FRAME_ERR` frame if the stream already started).

Result rows are encoded for throughput: `send_parallel` splits a batch across OpenMP threads, each building independent `FrameBuf` byte buffers of complete frames (a buffer self-terminates at 1 MiB, `row_done` closes and restarts it), and the finished buffers are written to the socket in order. Because the daemon serves one request per connection and serializes GPU work behind the `g_gpu` mutex, a streaming op holds its thread until the client drains the socket; if the client goes away, `broken` cancels the join.

## Client side: `GspConn` in the extension

`ext/gpu_spatial.c` implements the client with no CUDA or PostGIS linkage in the backend. A `GspConn` holds the fd and a 1 MiB read buffer (`buf`, `pos`, `len`); `gsp_fill` does `poll`ed, `CHECK_FOR_INTERRUPTS`-aware reads (so query cancellation interrupts a stalled stream), and `gsp_take`/`gsp_u32`/`gsp_str` decode fields. `gsp_send_request` assembles the whole request in a `StringInfo`: the 12-byte header with `nargs + 1`, then the token (from the `gpu_spatial.token` GUC, `PGC_SUSET` and superuser-only so non-superusers cannot read it) and the op args. The `gpu_spatial.daemon` GUC selects the endpoint: `unix:/path` or `tcp:host:port`, connected per request.

Two client patterns cover all ops:

- `gsp_json_call` (LOAD, LOAD_QUERY, DROP, LIST, STATUS): send, `gsp_check_status` (raises `gpujoind: <message>` on `GSP_ERR`), read one JSON string, close.
- `srf_call` (JOIN, CLUSTER, RELATE, DWITHIN set-returning functions): send, check status, then `stream_rows` loops frames until `nrows == 0`, emitting tuples via an op-specific `row_fn` (`join_row`, `cluster_row`, `relate_row`, `pair_row`) and treating a `GSP_FRAME_ERR` count as an ereport. The trailing stats JSON is saved in `last_stats` (TopMemoryContext) for `gpu_last_stats()`. The `PG_FINALLY` block closes the socket so a cancelled query makes the daemon see the closed connection and stop.

The `"stats"` variants (`gpu_join_stats`, `gpu_dwithin_stats`, `gpu_intersects_buffered_stats`) send the extra `"stats"` arg and assert that the stream contains **zero** rows — any row in stats mode is an error.

```mermaid
sequenceDiagram
    participant PG as Postgres backend (GspConn)
    participant DA as gpujoind handle(fd)
    participant GP as GPU (g_gpu mutex)
    PG->>PG: assemble request, args 0 = token
    PG->>DA: connect, send magic + op + args
    DA->>DA: check nargs and 64 MB arg limits
    DA->>DA: constant-time token compare, drop token
    DA->>GP: lock g_gpu, run join
    DA-->>PG: GSP_OK status
    loop frames until nrows == 0
        DA-->>PG: frame of rows (or GSP_FRAME_ERR with message)
        PG->>PG: decode row, emit tuple or ereport
    end
    DA-->>PG: JSON stats document
    PG->>PG: save stats for gpu_last_stats()
    PG->>DA: close fd (daemon sees broken socket, cancels job)
```

One request/response cycle for a streaming op, from request assembly through cancellation by connection close.

## Security model

- **TCP requires a token.** `main()` refuses to start when `--tcp` is given without `--token-file`, because the daemon runs SQL with its own credentials; the check is a hard startup failure with an explanatory message.
- **Unix sockets are opened up deliberately**: `listen_unix` `chmod`s the socket to `0666`, so any local user can connect — access control on the unix path relies on the token being empty-or-matching and on filesystem hygiene, not socket permissions.
- The token is read from the first line of `--token-file`; an empty token file aborts startup. Without `--token-file` the daemon runs unauthenticated (empty `g_token`), and clients send an empty `args[0]`.
- Client-side, `gpu_spatial.token` is declared `GUC_SUPERUSER_ONLY | GUC_NO_SHOW_ALL` under the reserved `gpu_spatial.` prefix, so the secret cannot be exfiltrated through `SHOW` or by non-superusers.

## `gsp_cat`: the raw debugging client

`tools/gsp_cat.c` is a ~40-line C client that speaks the protocol directly over a unix socket: `gsp_cat SOCKET OP ARG...`, with the token taken from the `GSP_TOKEN` environment variable (default empty). It sends one request, drains JOIN/CLUSTER/DWITHIN streams while counting rows, handles `GSP_FRAME_ERR`, and prints throughput (`Mrows/s`, `MB/s`) plus the stats JSON — used as a protocol conformance and throughput test without involving Postgres.

## Related pages

- [gpujoind daemon internals](gpujoind-daemon.md) — process lifecycle, layer registry, and the `g_gpu`/`g_reg` concurrency model.
- [Overview](overview.md) — system context.
