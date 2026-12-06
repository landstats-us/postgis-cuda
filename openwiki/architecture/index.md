# Files

- [gpujoind daemon internals](gpujoind-daemon.md)
- [System architecture: extension, daemon, and GPU engine](overview.md)
- [gpu_spatial Postgres extension (SQL API and client)](postgres-extension.md) - The gpu_spatial extension is a thin, pure-C Postgres client for gpujoind: SQL functions that encode wire-protocol requests, stream daemon results as set-returning functions, and are configured through the gpu_spatial.daemon and gpu_spatial.token GUCs.
- [GSP wire protocol and authentication](wire-protocol.md) - The binary request/response protocol shared by gpujoind and the gpu_spatial Postgres extension: GSP framing, op codes, streaming row layouts, mid-stream errors, and token authentication.
