# gpud

A local inference daemon on Vulkan. One process owns the GPU behind a private Unix socket, and every
local program that needs a model (speech recognition, alignment, diarization, speaker and text embeddings,
voice activity, text generation) asks it over that socket instead of loading its own copy.

The runtime is written from scratch in Rust on [ash](https://github.com/ash-rs/ash): GLSL compute kernels
compiled at build time, static programs per model, and a `Backend` stamp on every result that names the
exact runtime, kernels and device that produced its bits.

## History

The engine grew inside spirivia, a local speech service for Linux, as `crates/spirivia-infer` and
`crates/spirivia-infer-client`; this repository carries their history and is now where they are developed.
spirivia consumes gpud as a flake input (`packages.gpud`) and the client as a git crate dependency.
`paths/` (crate `spirivia-paths`) is the small std-and-dirs resolver for runtime, state and cache
directories that both crates use.

Design, contract and measurements: [docs/design.md](docs/design.md).

## How it behaves

- **Socket activated.** systemd holds the socket (`LISTEN_FDS`) and starts the daemon on the first
  connection. Without systemd it binds the socket itself, by default `$XDG_RUNTIME_DIR/spirivia/gpu.sock`
  (override with `SPIRIVIA_GPU_SOCKET` or the `socket` config key).
- **Lazy load.** A model is loaded on its first request, after the daemon checks free memory
  (`MemAvailable`, memory PSI and `VK_EXT_memory_budget`). A load that does not fit evicts idle models,
  least recently used first, or answers `busy` with `retry_after_s`.
- **Idle unload.** A model unused for `idle_s` (default 300) is unloaded. With nothing loaded and no
  connection for `exit_s`, the process exits and the next connection starts it again.
- **One device thread.** Every model has its own queue, served round robin one unit at a time, so cancel
  and pause take effect between units. Interactive requests (dictation) go first at every unit boundary.

## Protocol

Every frame is `u32 LE json length, u32 LE binary length, JSON, binary`. The binary part carries f32 LE
audio (16 kHz mono) on requests and f32 LE vectors on embedding replies. A connection opens with
`{"op": "hello", "version": 1}`; another version is refused.

Operations: `transcribe`, `align`, `diarize`, `embed_speakers`, `embed_text`, `vad`, `generate`, `speak`, `status`,
`cancel`, `pause`, `resume`. A work request is answered by `part` frames, then one `done` frame with the
`Backend` stamp and the request's cost (`cpu_s`, `gpu_s`), or one `error` frame (`busy`, `paused`,
`device_lost`, `cancelled`, `input`).

A `generate` request takes either `prompt` or chat `messages`, never both:

```json
{"op": "generate", "job": "notes-1", "model": "granite-4.2-3b",
 "messages": [{"role": "user", "content": "Summarise this note."}],
 "max_tokens": 512, "temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 7, "stop": ["\n\n"]}
```

Its `done` frame carries `text`, `finish_reason`, `tokens` and `prompt_tokens`. With `"schema": {...}` (a JSON
Schema) every token is chosen among those that keep the text a prefix of a value the schema accepts, so a `stop`
finish is a complete, valid value; a keyword the worker cannot enforce is refused as `input`. Without a schema
the output is the same, bit for bit, as before the option existed.

With `"stream": true` the reply streams: one `part` frame per decode step,
`{"type": "part", "text": "...", "tokens": [id], "channel": "text"}`, then the same `done` frame. A part's
`text` holds back what a later token can still change (an incomplete UTF-8 sequence, a tail that may grow
into a stop string), so the parts' texts concatenated equal `done.text` and their tokens equal
`done.tokens`. Streaming changes no token. Without `stream` the frames are the ones sent before the field
existed.

A client that closes its connection drops its request (any op: its queued windows and decoder slots go
too): the worker watches every connection waiting on work for a hangup (every 20 ms; a client that only
shut down its writing half and still reads is not a hangup), so a dropped generation frees the model within a decode step or two,
streaming or not. `cancel` with the job id does the same from another connection.

`client/` (crate `spirivia-infer-client`) holds the frame format, the request and reply types and a
blocking client. It has no Vulkan dependency.

## Build and run

With Nix:

```sh
nix build .#gpud           # bin/spirivia-gpud and bin/spirivia-infer
nix build .#client         # the client library
nix flake check            # build, client clippy, host-only tests (no GPU)
nix develop                # cargo, glslang, spirv-tools, Vulkan loader and validation layers
```

Without Nix you need a Rust toolchain, `glslangValidator` (or `GLSLANG` pointing at it), `spirv-val`
and a Vulkan 1.3 driver.

Run the daemon:

```sh
spirivia-gpud --config gpud.json
```

The config is JSON. Model paths go under `models` (for example `whisper_dir`, `granite_dir`,
`granite_lm_dir`, `qwen_lm_dir` for `qwen3-4b-instruct-2507`, `qwen35_lm_dir` for `qwen3.5-4b`); the other keys include `socket`, `idle_s`, `exit_s`, `reserve_mb`, `psi_limit`,
`max_queue` and `cache_dir`. A systemd user socket and service pair looks like this:

```ini
# gpud.socket
[Socket]
ListenStream=%t/spirivia/gpu.sock
SocketMode=0600
DirectoryMode=0700

# gpud.service
[Service]
ExecStart=/path/to/spirivia-gpud --config /path/to/gpud.json
Restart=on-failure
```

Tests that touch a GPU or need model weights are `#[ignore]` or read their fixtures from environment
variables; see `infer/tests/`.

## Licence

The client-side crates `client/`, `ipc/` and `paths/` are MIT (see [LICENSE-MIT](LICENSE-MIT)), so
programs that only talk to gpud can link them under MIT. They depend on no other crate in this workspace.
Everything else, including `infer/` and the gpud server, is AGPL-3.0-or-later (see [LICENSE](LICENSE)).
