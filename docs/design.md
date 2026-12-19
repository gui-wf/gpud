# spirivia-infer: the GPU inference runtime and its worker

Status: active
Created: 2026-11-29
Updated: 2026-11-30

## Context

`infer/` (crate `spirivia-infer`) is Spirivia's own inference runtime on raw Vulkan (`ash`). It runs the lab's heavy models (VAD included) on the iGPU so a processing job spends seconds of CPU instead of minutes. Why it exists: spirivia ADR 0008 (`docs/decisions/0008-own-vulkan-inference-runtime.md` in spirivia). How the choices were measured: spirivia's `docs/research/processing-performance-2026-11.md`.

## Pieces

| piece | what it is |
|---|---|
| `src/vk/` | Device layer: compute-only queue at LOW global priority, memory residence, pipelines and pipeline binaries, recording, timestamp queries |
| `src/plan.rs` | Static recorded programs over the kernel library: arena, byte-range barriers, slices bounded by measured GPU time, buckets |
| `kernels/` | GLSL compute kernels (GEMM by WMMA and FMA, GEMV, attention variants, conv, norm, LSTM cell and sequence, SincNet glue, TDT, features, Gated DeltaNet), compiled by `build.rs` |
| `src/models/` | One program per model: `pyannote` (whisperx's VAD), `whisper` (large-v3-turbo), `wav2vec2` plus `align`, `resnet293`, `nemotron`, `parakeet`, `granite` (granite-107m embeddings), `granite_lm` (granite-4.2-3b, session descriptions; Qwen3-4B-Instruct-2507 and the hybrid Qwen3.5-4B on the same engine) |
| `src/torchzip.rs` | Reader of `torch.save` zip checkpoints (an inert pickle VM; the VAD's weights) |
| `src/backend.rs` | `Backend`: the identity of everything that decides a result's bits |
| `src/blob.rs` | Packed, tile-arranged weight format |
| `src/probe.rs`, `src/oracle.rs` | Warm-up behaviour battery; f64 reference of every kernel |
| `src/serve.rs`, `src/bin/gpud.rs` | `spirivia-gpud`, the resident worker |
| `src/client.rs` | Rust client of the worker protocol |
| `src/bin/infer.rs` | `spirivia-infer`: `facts`, `verify`, `bench`, `pack-*`, `align`, `embed` on the same engine the worker uses |

Flake packages: `packages.gpud` (both binaries). Dev shell: `nix develop .#gpu`.

## Serving: one resident device owner

`spirivia-gpud` is the only process that touches the GPU. Its contract is in the header of `src/serve.rs`.

- Socket activation. The Nix module listens on `%t/spirivia/gpu.sock` (`spirivia-gpud.socket`). A job of a kind with `gpu = true` gets `SPIRIVIA_GPU_SOCKET`, and its first connection starts the worker.
- Placement. The worker runs in its own `gpud.slice` at the normal CPU and I/O weight, with `CPUAffinity` only if `services.gpud.cores` is set (Spirivia sets the fast physical cores, `0 2 4 6`). It used to run at `Nice=19` and `CPUWeight=idle`, and then a dictation waited for a core behind anything that loaded them: with all 16 threads busy, a 5 s clip took 24 s at idle weight against 3.0 s at normal weight (1.3 to 1.4 s with no load). The rest of that 3.0 s is the GPU, not the scheduler: on this APU the CPU load takes the power budget and the GPU clock drops, and a stress at idle weight costs about as much. Batch work yields inside gpud instead of through the scheduler: interactive work goes first at every unit boundary, and batch work is deferred under the human's memory pressure. gpud does not lower its own thread's priority for batch work, because an unprivileged process cannot raise it again (`RLIMIT_NICE` is 0 under the user manager), and a library job's host CPU is small, under 0.02 CPU-s per audio second (0.002 to 0.017 measured, at either placement). Polling the GPU fence during interactive work was tried and gave nothing (3.1 s against 3.0 s), so it is not in.
- Protocol. Frames are `u32 LE JSON length, u32 LE binary length, JSON, binary`, after a `hello` at version 1. Work ops: `vad`, `transcribe`, `align`, `diarize`, `embed_speakers`, `embed_text`, `generate`, `speak`. Control ops: `status`, `cancel`, `pause`, `resume`. Errors are `busy` (with `retry_after_s`), `paused`, `device_lost`, `cancelled`, `input` (bad input only), `unavailable` (this machine cannot serve it: no usable device, a model it cannot hold) or `internal` (the worker failed on valid work).
- Short clips. `transcribe` with `"encode": "clip"` and exactly one window of at most 25 s encodes that window on its own length, in 5 s steps from 10 s, instead of padding it to 30 s. The decoder's cross-attention reads only those frames. This is for dictation latency: it is about 3x less encoder work for a 2 to 10 s clip. Its text can differ slightly from the 30 s window's. Without the field (`"window"`), the request runs as before.
- Scheduling. One device thread keeps a queue per model and serves them round robin, one unit at a time (a Whisper decoder step with continuous batching over every live window, a Nemotron chunk step, one batch of spans, one batch of 32 VAD chunks). Cancel and pause act between units.
- Request class. A request is `interactive` (dictation) or `batch` (the default). At each unit boundary a model with interactive work goes first, and interactive items go first in their queue. An interactive Whisper window enters the decoder ahead of batch windows, and no batch window is admitted while one waits or decodes. When every decoder slot is taken, `interactive_slot` decides: `preempt` (the default) takes the slot of the batch window with the least decoding done, which decodes again later from its audio to the same bits; `wait` takes the next slot freed; `reserve` never lets batch windows take the last slot. The decoder's options exclude the prompt, which is per window, so a dictation window with its vocabulary joins library windows without one.
- Cost. Every `done` frame carries `cost {cpu_s, gpu_s}`, from the device thread's CPU clock and the timestamp queries, split by rows. jobsd charges it to the job's stage and checks the sum against the worker's cgroup.
- Memory. Before a load and at each batch the worker reads `MemAvailable`, memory PSI and `VK_EXT_memory_budget`, and leaves `reserveMb` free. It evicts idle models (LRU), or holds the request until it fits (below).
- Wait, don't refuse. A request that cannot run now is held, not refused: a load the memory gate keeps out (MemAvailable minus the reserve, or the human's PSI over `psi_limit`), the model's queue at `max_queue`, a GPU slice over `HARD_SLICE_MS` (the request runs again after 2 s, to the same bits, without repeating windows or streamed parts it already delivered), and batch work while the human is under memory pressure (batch work already on the device drains; nothing new of it starts, and under pressure deferred work does not keep its model loaded). A connection whose hello says `"frames": ["waiting"]` gets `{"type": "waiting", "reason", "waited_s"[, "estimate_s"]}` at once, when the reason changes (not only its figures) and every second while it is held (`reason` reads like "whisper-large-v3-turbo waits to load: memory PSI 23.2 in your apps", or "... needs about 2580 MiB; 900 MiB available (reserve 1024 MiB)"); another connection waits in silence, as before the frame existed. `busy` comes only when a request is still held after its own `deadline_s`; a request without one waits until it runs. When admission reopens, interactive requests are tried first, and a batch load does not take memory an interactive request is waiting for. Under pressure every idle model is unloaded, the dictation model included: there is no resident exception (decided 7 Dec 2026). `status` reports `waiting` (requests held now) and `waiting_reason`. Models unused for `idleSeconds` (300) are evicted, and the worker exits after `exitSeconds` (600) with nothing loaded.
- Restart. Exit code 75 means device lost. systemd restarts the worker, and the lab retries by window.

spirivia-jobsd reaches the worker through `client/` (status, cancel, pause, resume), so the service does not link Vulkan.

## Wire protocol

The contract between `spirivia-gpud` and its clients. Its frames, its shared types and a blocking Rust client live in `client/` (serde and serde_json only, no Vulkan or model code). The worker uses the same definitions, so a program that only asks for work (hypodj, spirivia-embed) depends on that crate alone. The lab's `liblab/gpu.py` is the Python client.

- Socket. `$SPIRIVIA_GPU_SOCKET`, else `$XDG_RUNTIME_DIR/spirivia/gpu.sock` (`default_socket()`). The Nix module's `spirivia-gpud.socket` listens there (mode 0600, directory 0700), and the first connection starts the worker (systemd passes the socket as fd 3, `LISTEN_FDS`). Without the module, `spirivia-gpud --config <json>` binds the configured `socket` itself.
- Framing. Every frame is `u32 LE JSON length, u32 LE binary length, JSON, binary`, each part at most 1 GiB. The binary part carries f32 LE audio (16 kHz mono) on audio requests, f32 LE vectors on embedding replies and the samples of each `speak` part (f32 or s16 LE at the model's own rate); `generate` has none.
- Handshake. The client sends `{"op": "hello", "version": 1}` and the worker answers `{"type": "hello", "version": 1, "pid"}`. Another version gets an `input` error, never a guess.
- Requests. A JSON frame with `op` and, for work, `job`: the caller's job id that `cancel`, `pause` and `resume` name, and that the cost is charged to (`""` for none). Requests on one connection are answered in order. A work request gets zero or more `part` frames (transcribe: one per window; `generate` with `stream`: one per decode step) and then exactly one `done` frame, or one `error` frame. Control ops: `status` (`resident_mb`, `loaded`, `queued`, `paused`, `attributed {cpu_s, gpu_s}`, `served`, `pid`), `identity`, `cancel`, `pause`, `resume` (each answered `{"type": "ok"}`).
- Cost. Every `done` frame carries `backend` (the stamp of everything that decided the bits), `model` and `cost {cpu_s, gpu_s}`. `cpu_s` is the worker's CPU time for this request: the device thread's `CLOCK_THREAD_CPUTIME_ID` over each unit, split over the unit's requests by their share of its rows, plus the connection thread's parsing. `gpu_s` comes from the programs' timestamp queries, split the same way. The client's own CPU is not included.

`generate` (`GenerateRequest`, `GenerateReply`):

| request field | default | meaning |
|---|---|---|
| `model` | required | the text model: `granite-4.2-3b`, `qwen3-4b-instruct-2507` or `qwen3.5-4b` |
| `messages` | | chat turns `[{role, content}]` (system, user, assistant), rendered with the model's chat template (reasoning off) |
| `prompt` | | raw text, tokenized as is; exactly one of `messages` and `prompt` |
| `max_tokens` | 256 | 1 to 4095; prompt plus output must fit the 4096-position context |
| `temperature` | 0 | 0 is greedy (argmax, ties to the lowest id); above 0, sampling from softmax(logits / temperature) |
| `top_k`, `top_p` | 0 (all), 1 | sampling filters: the `top_k` best ids, then the smallest prefix reaching mass `top_p` |
| `seed` | 0 | keys the draws (splitmix64 of seed and step), so a request repeated gives the same tokens |
| `stop` | none | a string or a list; generation ends at the first occurrence, which is cut from the text |
| `schema` | none | a JSON Schema the output must satisfy (constrained decoding, below); not with `stop` |

The `done` frame adds `text`, `finish_reason` (`stop`: the end token, a stop string or a complete value under `schema`; `length`: `max_tokens`), `tokens` (the generated ids), `prompt_tokens`, `cached_tokens` (prompt tokens served from the cache, not computed again) and, for a request with a schema, `constrained: true` (the client refuses a reply to a schema request without it: an older worker ignores the field).

Constrained decoding (`src/json_schema.rs`). A generation is a sequence of choices among the vocabulary; a schema narrows each choice, nothing else. The schema is compiled on the connection thread (a keyword the matcher cannot enforce is an `input` error naming it: combinators, `$ref`, bounds on non-integer numbers, `uniqueItems`, `patternProperties` and the like; annotations such as `description` and `format` are ignored). At each decode step the host builds a mask of the tokens that keep the text a prefix of a value the schema accepts, by walking a byte trie of the vocabulary with a pushdown matcher, and the sampler (greedy or keyed) picks among those only. The end tokens are allowed exactly when the value may end, and a run whose value is closed stops without spending a step on the end token. Masks are cached per matcher state. Without `schema` no mask exists and the sampler runs the code it always ran: the same request gives the same bits (MEASURED against the previous build, see the PR that added it). Supported: `type`, `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`, `const`, `minLength`, `maxLength`, `pattern` (ECMA-262: unanchored; `\d` `\w` `\b` `\s` `.` as ECMA defines them; never with `minLength`) and integer `minimum`/`maximum`/`exclusive*`. Narrowed encoding: at most 2 whitespace bytes per gap, enum values in compact form, no repeated keys, no surrogate `\u` escapes (only control characters as `\u` in a pattern string), numbers within 20 integer and 2 exponent digits (finite as f64).

Greedy output is deterministic on one device and backend: T8 got identical text in all three rounds for all 30 records. One sequence runs at a time; each prefill chunk or decode step is one scheduling unit, so a long generation interleaves with other models' work.

`speak` (`SpeakRequest`, `SpeakPart`, `SpeakReply`): text to speech, streamed.

| request field | default | meaning |
|---|---|---|
| `model` | required | the voice model |
| `text` | | what to say; the worker splits it into sentences (on `.`, `!`, `?` and newlines) and runs the model's own text front end on each |
| `phonemes` | | one chunk already in the model's phoneme alphabet, no front end; exactly one of `text` and `phonemes`, at most 20000 characters |
| `voice` | required | one of the model's voices (`identity` lists them) |
| `lang` | required | one of the model's languages (`en-us`, `en-gb`, `pt-pt`) |
| `speed` | 1 | 0.5 to 2, the speaking rate against the model's own |
| `format` | `f32` | the samples of each part: `f32` LE, or `s16` LE (clamped to [-1, 1], times 32767, rounded) |
| `seed` | 0 | keys the model's noise, so a request repeated gives the same samples |

The reply is one `part` frame per chunk, in order and as soon as each is ready: `{index, text, phonemes, sample_rate, samples, format, cost}` with the chunk's samples as the binary part, at the model's native rate (mono). The first part's arrival is the time to first audio. Then one `done` frame with `parts`, `samples`, `sample_rate`, `voice`, `backend`, `model` and the utterance's `cost`. A chunk is one scheduling unit, so another model's work interleaves between chunks, and `cancel` (or the connection closing) stops the utterance after the chunk in flight: the request then ends with `cancelled` after the parts already sent. `pause` holds the next chunk until `resume`. A model load that does not fit is held like every model (see "Wait, don't refuse"). A request with an unknown model, voice or language, or a sentence the front end cannot read, is `input`, before any part is sent.

Errors are `{"type": "error", "kind", "message"}` (`Fail`):

- `busy` with `retry_after_s`. The request was held (see "Wait, don't refuse") until its own `deadline_s` passed. The message is the reason it was held. A request without `deadline_s` is never answered `busy`.
- `paused`. New work for a paused job is refused. Work already queued for it waits between units until `resume`.
- `cancelled`. The job was cancelled, or the request dropped. A client that disconnects mid-request drops what is left of it: the connection thread polls for the hangup (every 20 ms, `HANGUP_POLL`) while it waits for a reply. The poll wraps every work op the same way (transcribe, align, diarize, embed, vad, generate, warm), and a hangup sends `Gone`, which `fail_req` turns into the whole drop: the request's queued items (transcribe windows, vad chunks), its whisper stream slots (`stream_drop`), its diarize slots and its LM run. A hangup is the peer fully gone (`POLLHUP`/`POLLERR`, both directions down); a client that only shut down its writing half (`shutdown(SHUT_WR)`, sent its request, still reading) is a legal client and keeps being served, so the poll never keys on `POLLRDHUP` or a zero-byte read, which a half-close also produces (tests: `hangup` in serve.rs, `a_half_closed_peer_is_not_closed` in ipc). So a request that writes nothing until `done` (a generation without `stream`, work queued behind another) is dropped within a unit or two, not when its `done` fails to write. MEASURED on the Radeon 860M: a neighbour's 8-token request after a client dropped a 1000-token generation 1.5 s in finished in 1796 ms (1901 ms alone); before the poll it waited 156585 ms, the dropped run's whole length.
- `device_lost`. The GPU device was lost. Every live request gets this, and the worker exits with code 75. systemd restarts it (`Restart=on-failure`, after 2 s; the socket stays open meanwhile), and the client retries; the lab retries by window.
- `input`. The request is malformed, names an unknown model, a missing checkpoint (the option is named) or an over-long prompt, or the worker refuses to serve (the probe battery saw a changed bit under an unchanged `Backend`; exit code 3). Retrying the same request does not help.

Idle eviction and exit. A model unused for `idle_s` (module `idleSeconds`, 300) is evicted, and so is the least recently used idle model under memory pressure (PSI above `psi_limit`, or `MemAvailable` under the reserve). With nothing loaded and no connection for `exit_s` (`exitSeconds`, 600) the worker exits with 0. The next connection starts it again, and the next request reloads its model (granite-4.2-3b: about 4 s of CPU and a few seconds of calibration once the blob is packed; the first load ever packs it, about 50 CPU-s).

## Models packed on first use

`processing.gpu.models` names each model's source checkpoint (an `hf:<owner>/<name>@<rev>[:<file>]` reference into the Hugging Face cache, or a path). On the first request the worker packs the model into `${stateDir}/blobs` (default `%S/spirivia/gpud/blobs`, so `~/.local/state/spirivia/gpud/blobs`). Blobs are content-addressed by checkpoint and pack revision, verified on every load and rebuilt when corrupt. No manual pack step exists. A missing source is an `input` error naming the option. Parakeet has no default source, so it is off.

## GPU safety

A long submission on a shared iGPU stalls the compositor, and an unbounded one can reset the gfx ring.

- Compute-only queue at LOW priority.
- `calibrate` runs every op alone, reads timestamps and packs ops into slices of at most the slice budget: `DEFAULT_SLICE_MS` = 16 ms (one 60 Hz frame, a stated choice). The models set 4 ms (`SLICE_MS` in `src/models/*.rs`).
- `HARD_SLICE_MS` = 50 ms. A measured slice above it stops the run, and no larger slice is ever submitted. The requests on the device are held and run again after 2 s (`busy` only past a request's `deadline_s`).
- Before recording, an op estimated above `OP_EST_CAP_MS` (12 ms) splits itself.

## Text generation (granite-4.2-3b)

`models/granite_lm.rs` runs granite-4.2-3b, the model behind the session descriptions (`describe` stage), on the worker's `generate` op: `{model: "granite-4.2-3b", messages: [{role, content}], max_tokens}` (at most 256). `done` carries `text`, `tokens`, `prompt_tokens` and `cached_tokens`. The prompt is the chat template as llama-server renders it with reasoning off; the token ids equal llama-server's on every benched record.

- Decode options: greedy or keyed sampling, stop strings, and a JSON Schema whose mask restricts every choice (host side, between the decode step's logits and its token; MEASURED in the PR: the longest mask stays under `HARD_SLICE_MS`).
- Weights int8 per output row with an f32 scale (q|k|v and gate|up fused), embeddings f16 looked up on the host, norms f32, activations f16 into f32 accumulators and residual. KV cache f16, 4096 positions, one sequence at a time.
- Prefill in chunk buckets of 512, 128 and 32 rows: K20 RMSNORM, ROPE_KV (q rotated, k and v straight into the cache) and SWIGLU; K15 int8 GEMM on the matrix units; K18 flash GQA attention (one workgroup per 16-row tile and KV head, its 5 query heads sharing each staged key block). Decode: the same layers on K3 GEMV over the same int8 bytes, logits read back, greedy argmax on the host.
- One prefill chunk or one decode step is one scheduling unit, so a description interleaves with other models' work.
- Device choices go through the schedule layer like every model's: K15's tile and direct store, K18's workgroup and K19's key chunk are `//@tile` and `//@order` constants. The 860M's shipped table holds the tiles MEASURED here; another device tunes them on first use. K20 has no device choice. K15 and K18 need the K1 matrix shape: without it attention runs on K19, and the model does not load, because K15 has no non-matrix fallback.
- The matrix units' sums are not exact in zero products (MEASURED: a V row whose weight was 0 moved a result by 1 ulp). K18 therefore stages keys past a tile's longest row as zeros, and tiles are sequence rows 16t to 16t + 15 in every chunking: T4 checks that the chunking changes no bit.
- Prefix reuse. The cache remembers which tokens its prefill-written rows hold. A prompt that starts with them prefills from the longest common prefix rounded down to a 16-row tile, so every row it computes sees the same tiles, keys and chunk starts as a prefill from 0 (rows the decode step wrote are never reused: K3 rounds differently). Before a prompt overwrites rows no snapshot holds, the prefix (128 rows or more) is copied into a snapshot buffer by timed GPU copies (each submission under `HARD_SLICE_MS`; MEASURED 1.7 ms at most for 688 rows); a later prompt restores the snapshot with the longest common prefix. Snapshots settle at half the measured headroom (MemAvailable after `reserve_mb`, and the roomiest heap's VK_EXT_memory_budget left), least recently used first out, and go first under memory pressure. `done` adds `cached_tokens`. `GRANITE_LM_PREFIX=0` turns reuse off (the A/B). T4 `t4_prefix_reuse_changes_no_bit` checks reuse and restored snapshots change no bit against cold runs, with a mutation control (stale rows claimed as the prefix must change the logits).

Equivalence, teacher-forced on llama.cpp's own tokens over 30 copied records (634 steps, MEASURED): top-1 agrees with an fp32 transformers reference on 96.4% of steps; llama.cpp's Q4_K_M agrees with it on 79.2%. Free-running, 2 of 30 descriptions are identical to llama.cpp's; most diverge at the first token, where the reference's distribution is flat.

T8 (MEASURED, 4 interleaved rounds over the same records through the lab's Describer, CPU-s from each run's cgroup):

| backend | CPU-s per record | GPU-s per record | wall s per record |
|---|---|---|---|
| spirivia-gpud | 0.16 (0.14 to 0.18) | 6.1 (5.6 to 6.6) | 6.5 |
| llama.cpp CPU, Q4_K_M, 4 threads | 74.8 (61 to 99) | - | 19.1 |

A model load costs 4 to 5 CPU-s, and the first load ever packs the blob (53 CPU-s). llama.cpp's Vulkan build was not benched: with one graph node per submission its warm-up graph still put 159 ms into one submission (MEASURED with its perf logger), over `HARD_SLICE_MS`.

Quality, blind Ministral-3-14B judge, scores 1 to 5: GPU 4.13, fp32 transformers 4.17, Q4_K_M 4.40. GPU minus fp32 is -0.03 (95% CI -0.17 to 0.07), and 19 of 30 GPU texts equal fp32's.

### Qwen3-4B-Instruct-2507 (`qwen3-4b-instruct-2507`, config key `qwen_lm_dir`)

The same engine under another `Arch` (`granite_lm::QWEN3_4B`): 36 layers, width 2560, 32 query and 8 KV heads of 128, FFN 9728, RoPE theta 5e6, eps 1e-6, tied embeddings. Chosen over Qwen3.5-4B because it is a dense Qwen3 decoder (every kernel existed); Qwen3.5 mixes Gated DeltaNet layers with gated attention and needs new kernels.

- Qwen3's per-head q/k RMSNorm runs in K21 QKN_ROPE (the TTS talker's kernel: f32 q|k|v from K15 in, f16 q and cache rows out) in place of K20 ROPE_KV. The head is the int8 pack of the embedding table. The prompt is ChatML without a think block (2507 is non-thinking; no system turn unless one is given), equal to the checkpoint's template for plain turns.
- K18 at heads of 128: shared memory grows with D per head (G = 4 heads per workgroup is about 82 KB, over the 860M's 64 KB), so a workgroup takes G = 2 of a KV head's 4 query heads (about 50 KB; `GH` the heads per KV head). A 16-row tile over the whole cache estimates over the pre-flight cap, so the op also splits by whole KV heads (bindings offset to the part's first head; no bit moves). T0 checks D = 128, G = 2 against the f64 oracle, tile invariance and stale keys. MEASURED A/B against K19 on three prompts (20, 144, 688 tokens, 32 tokens out): GPU-s 0.83 / 2.71 / 6.40 on K18 against 0.69 / 3.76 / 11.63 on K19, identical tokens. K19 at heads of 128 takes 64-key chunks (MAXCH * (D + 2) f32 must stay under 64 KB).
- Oracle: an f32 reference of HF's Qwen3 forward (layers streamed from the safetensors), teacher-forced on the device's own 72 greedy tokens over the three prompts: cosine of the full logits min 0.9954, mean 0.9993; top-1 72 of 72. The 0.995 bar is uncalibrated (no granite logits fixture exists to calibrate it against).
- T4 (`GRANITE_LM_ARCH=qwen3-4b-instruct-2507`): chunking and prefix reuse change no bit, snapshots restore bit-identical, every submission under `HARD_SLICE_MS`.
- Speed on the 860M (MEASURED, `spirivia-infer granite-lm` on the same two records, GPU-s): prefill of about 1940 tokens 18.7 s for Qwen (about 104 tokens/s; through the worker the same) against 8.9 s for granite (about 218 tokens/s); decode 66 ms per token for Qwen (256 tokens in 17.0 s, about 15 tokens/s) against 58 ms for granite (14.8 s). The longest submission 10.2 ms (granite 7.7 ms). Prefill trails granite mostly in K18: at G = 2 each KV head's keys are staged twice per tile. Load 27 s with the blob packed (pack 66 s).

### Qwen3.5-4B (`qwen3.5-4b`, config key `qwen35_lm_dir`)

The same engine under `granite_lm::QWEN35_4B`, a hybrid (config.json `text_config`; the reference is transformers' `modeling_qwen3_5`): 32 layers, width 2560, FFN 9216, eps 1e-6, vocabulary 248320, tied embeddings. Layers 3, 7, .. 31 (`full_attention_interval` 4) are gated attention: 16 query and 4 KV heads of 256, q/k RMSNorm, RoPE theta 1e7 on the first 64 dims of each head only (`partial_rotary_factor` 0.25; the mrope sections coincide for text), scale 1/16, and q_proj also yields a gate, out = attention * sigmoid(gate). The other 24 are Gated DeltaNet: in_proj q|k|v (16 key heads and 32 value heads of 128), a causal depthwise conv of 4 taps and silu on q|k|v, l2norm of q and k, q / sqrt(128), beta = sigmoid(b), decay = exp(-exp(A_log) * softplus(a + dt_bias)), the delta rule per value head (key head h / 2) on a [128 x 128] f32 state, then RMSNormGated by silu(z) and out_proj. Every RMSNorm except the gated one scales by 1 + w; the pack stores 1 + w, so K20 runs unchanged. The MTP head and the vision tower are not packed. The prompt is the checkpoint's chat template with thinking off (`<think>\n\n</think>\n\n` opens the answer; assistant turns after the last user query keep their think block), except that a system message after the first renders in place, where the template raises.

- Kernels: K22 `hybrid.comp`. QKN_PART (K21's q/k norm with RoPE on the first RD dims), GATE, DN_CONV (conv over the chunk's rows and the conv state, silu, l2norm, beta and decay), DN_STATE (the conv state after the chunk), DN_SCAN (the recurrence), DN_NORM. Fused weights: attention q | k | v | gate (q_proj's rows de-interleaved per head at pack), DeltaNet q|k|v | z | b | a. K18 takes heads of 256 at G = 1 (shared memory about 61 KB of the 64 KB; its Q fragments are an array of 16). The decode row attends as row 0 of a 16-row K18 tile whose other rows attend one key (K19 at heads of 256 needs MAXCH * 258 f32 under 64 KB, 128-key chunks, which its schedule does not offer).
- Prefill algorithm: sequential, not the chunked WY form. DN_SCAN keeps each value column's 128 keys in registers (4 lanes per column, 32 keys each, the two sums finished by xor shuffles), so a token costs about 100 dependent instructions per lane and the 64 workgroups of 256 cover all 4096 columns. MEASURED on the 860M at the worst inputs: 97 ms of 9226 ms per 512-row chunk (1.1%; K18 is 87%), split into 16-row dispatches by the pessimistic pre-flight estimate (0.13 ms each); 2.2 ms per decode step. The chunked form would trade this for more FLOPs and a shared-memory WY solve; there is nothing left to win.
- State: the recurrent states (24 x 2 MiB) and conv states (24 x 96 KiB) live with the KV cache (8 attending layers). Position 0 of a chunk means zero states, so no clear is recorded. Padding rows run the same arithmetic but keep the state. Chunking changes no bit (T4, `GRANITE_LM_ARCH=qwen3.5-4b`).
- Prefix reuse: a recurrent state cannot be truncated, so the KV snapshots are off for this model and one checkpoint takes their place: the prefill plan breaks at the last whole tile of the prompt, the states there are copied to the checkpoint (50 MiB, timed GPU copies of at most 48 MiB), and a next prompt that starts with those tokens copies them back and resumes there, on the same tiles as a cold prefill (T4: bit-identical to cold runs, with a mutation control).
- Oracle: transformers' own `Qwen3_5DecoderLayer`, rotary embedding and norm in f32, one layer resident at a time (the bf16 shards streamed; under 8 GB), teacher-forced on the device's greedy tokens over three prompts (24, 216, 838 tokens; 8, 24 and 24 steps): top-1 56 of 56; cosine of the full logits min 0.99931 / 0.99905 / 0.99381, mean 0.99972 / 0.99959 / 0.99928. The same reference with every matrix rounded to the pack's int8 rows agrees with the device to 1e-5 in cosine on every step, and quantizing all but the head gives the same 0.994 minimum: the minimum is the int8-rows weight floor, not the kernels.
- Squire bench (harn, 7 scenarios, 3 trials, through a private gpud): 7, 7, 7 (mean 7.00/7, 281 s per trial), recall 3/3. Qwen3-4B-Instruct-2507 on gpud scored 5.0/7 (recall 0/3); Qwen3.5-4B on CPU llama.cpp 6.0/7.
- Speed on the 860M: SPEED_LINE
- Every submission under HARD_SLICE_MS: the longest MEASURED 11.5 ms over the three buckets and decode; dmesg clean.

## VAD

`models/pyannote.rs` runs whisperx's VAD: the pyannote segmentation model (PyanNet, `whisperx/assets/pytorch_model.bin`) over 5 s chunks every 0.5 s, then whisperx's cut (`Binarize` onset 0.500, offset 0.363, 30 s max, `merge_chunks(30)`). The worker answers `vad` with the ASR windows as sample offsets, the ones `liblab.asr.vad_windows` computes on the CPU.

- Device half in f32: the sinc conv runs once over the raw samples (conv is linear, so the chunks' InstanceNorm becomes a per-chunk affine of it, which removes the 10x chunk overlap from the largest layer). Then SincNet's pools and norms (K16), the convs and LSTM input products as K2 GEMMs over strided views (no im2col), the LSTM recurrence (K17, gate rows in registers, 4 sequences per workgroup) and the head.
- Host half, exact: the class max, pyannote's Hamming overlap-add with numpy 2's float semantics, the crop, `Binarize` and `merge` in whisperx's code order. It is bit-equal to pyannote and whisperx on torch's chunk outputs (tests/vad.rs).
- The windows equal the CPU path's to the sample on the benched records (T2). The scores are not bit-equal: some chunks are chaotic in the last LSTM layer (torch fp32 itself moves single frames there by up to 1.6 against float64), and T1 bounds the device by torch fp32's own distance from float64.

## Equivalence and determinism

Invariance is built into the kernels, and the tests check it:

- Fixed per-row reduction order, required subgroup size, pinned float controls, own transcendentals, exact-zero padding, keyed random numbers, total beam ordering.
- A result is bit-identical alone and beside other work, so batch size never changes output (T4). Resume and caches can therefore trust a window's result.
- `Backend` is a blake3 digest over the crate's source hash, the weights address, precision, decode options and, per pipeline, the SPIR-V hash, specialization constants, subgroup size and the pipeline binaries (the GPU ISA). Callers cannot build one, only receive it. The lab puts its short text into the asr, align, diarize and speaker-id stage keys, so a changed bit-decider re-stales exactly the affected stages.
- At warm-up the probe battery hashes one fixed input per kernel family. A changed hash under an unchanged `Backend` means the key misses a bit-decider, and the worker refuses to serve.

Test layers in `tests/`: T0 kernel math against the oracle, T1 and T2 per model against reference outputs, T4 alone equals beside, T5 resume and cache, T6 backend stability, T7 hygiene. T3 (adoption) and T8 (verdict against the production path) ran as benches on real records.

## Regenerating test fixtures

Fixtures are not committed (they are 1.1 GB for wav2vec2 alone). Each file carries its generator's CRC-32 and the tests refuse a mismatch, so regenerate after editing a generator. Run from the repo root with the lab venv (`~/familiartools/spirivia-lab/.venv/bin/python -I`, torch 2.8.0+cpu, CPU only, `HF_HUB_OFFLINE=1`), inside `nix develop ~/familiartools/spirivia-lab -c` for libstdc++, one generator at a time, e.g. under `systemd-run --user --scope -p CPUQuota=400% -p MemoryMax=8G --nice=19`. `$I` is `infer/` (crate `spirivia-infer`), `$WAV` the voice-library clips (`spirivia-lab/recordings/instamic/INST_nnn.wav`) converted with `ffmpeg -ac 1 -ar 16000 -c:a pcm_s16le` (bit-identical to whisperx's own load_audio samples). Inputs `INST_030`, `INST_031`, `INST_032`, `INST_038`, `INST_023`, `INST_036`, `INST_057` and `INST_068` are converted that way, and the ASR pickles come from `spirivia-lab/output/INST_nnn/cache/asr.pkl`.

| Fixture | Command (after `python`) | Lands in | Time |
|---|---|---|---|
| whisper `golden/golden-{0,3,14}.safetensors` | `$I/fixtures/whisper/gen_whisper.py r068/pcm.f32 r068/windows.json 0,3,14 golden 50267` (pcm.f32 is INST_068 as f32) | `$SPIRIVIA_INFER_FIXTURES` of whisper | 6 min |
| vad `068.{audio,chunks,chunks64,agg}.f32`, `068.windows.json`, `068.p{0,1,2}.{chunks,agg}.f32`, `068.p{0,1,2}.windows.json` | `$I/tools/pyannote_ref.py $WAV/INST_068.wav 068 $SPIRIVIA_VAD_REF --perturb 3` (needs ffmpeg on PATH; `--perturb 3` writes the `068.p{0,1,2}.*` files `host_half_bit_exact` reads) | `$SPIRIVIA_VAD_REF` | 1.5 min |
| granite `g00..g05.safetensors` | `$I/tools/granite_ref.py golden $GRANITE_MODEL_DIR $GRANITE_GOLDEN/texts.json $GRANITE_GOLDEN` | `$GRANITE_GOLDEN` | 40 s |
| nemotron `INST_nnn.{t1,t4,avx2}.safetensors` for 032, 030, 038, 023, 057, 036 | t1: `$I/tools/nemotron_ref.py golden WAV OUT --taps 2 --chunks` (`--taps 0` without `--chunks` for 057, 036), 1 thread; t4: `... golden WAV OUT --threads 4 --taps 0`; avx2: `ATEN_CPU_CAPABILITY=avx2 ... golden WAV OUT --taps 2` | `$SPIRIVIA_INFER_FIXTURES` | 20 s to 5 min each |
| nemotron `INST_nnn.f64.safetensors` for 032, 030, 038, 023 | `$I/tools/nemotron_f64.py f64 WAV INST_nnn.t1.safetensors OUT` | same | 20 s each |
| w2v `golden_{s031_2a,s031_2b,s031_2,s030_2}.safetensors` | `$I/tools/wav2vec2_ref.py golden WAV ASR.pkl OUT TAG 2 T0 T1` with (s031_2a: INST_031, 0 1), (s031_2b: INST_031, 3 8), (s031_2: INST_031, 0 0), (s030_2: INST_030, 0 0) | `$SPIRIVIA_INFER_FIXTURES` | 15 to 70 s |
| w2v `golden_split_*` | the same four with `$I/tools/wav2vec2_split_ref.py` | same | 15 to 100 s |
| w2v `align_INST_nnn{,.t4}.{json,f32,em.safetensors}` for 031, 032, 038, 030, 023 | `$I/tools/wav2vec2_ref.py align WAV ASR.pkl OUT INST_nnn 1` and `... OUT INST_nnn.t4 4` (the latter with `OMP_NUM_THREADS=4`) | same | 30 s to 3.5 min |
| parakeet canary WAVs `c05b c08 c30` | cut from the 16 kHz PCM16 INST clips: `c08` = INST_032 from 10 s for 8 s, `c30` = INST_032 from 40 s for 30 s, `c05b` = INST_030 from 20 s for 5.3 s (python `wave`, readframes) | `$SPIRIVIA_PARAKEET_DATA` | instant |

Parakeet goldens (`tools/parakeet_ref.py golden WAV OUT.st`) and NeMo references (`tools/parakeet_nemo.py`, needs a NeMo venv) were not stale; only the WAVs were missing. The nemotron WAV directory (`$SPIRIVIA_NEMOTRON_DATA`) takes the same 16 kHz PCM16 INST clips. Checks: the three canary WAVs match the sha256 recorded in the NeMo JSON outputs.

## What it does not do

- No CPU fallback inside the runtime. The lab's whisperx, torch and ORT paths are the reference and the alternative.
- No bit identity with CT2 int8. ASR output matches within the CT2 float32 against int8 floor.
- No identity across devices.

## Open questions

- granite wins 9.5x on indexing, but `spirivia-embed` has no client of the worker yet.
- Wall time is bounded by GPU time in Whisper's encoder attention (scalar kernel).
- Compositor frame pacing on hour-long records is not measured.
