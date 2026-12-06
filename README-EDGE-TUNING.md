# Edge tuning: Bonsai 2.5 27B PTQ1_0 on Dimensity 930 (OUKITEL WP55)

Companion to `README-LEGACY-GPU.md`. This document covers the **phone/edge** target
(the legacy-gpu CUDA pool is covered there). All numbers measured on-device in
Termux, CPU backend, model `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`.

Fork state these measurements were taken on: upstream `b13024` merged with
PrismML `prism-b12303-ba8becb` (merge commit `ce2608d71`), plus compile fixes.
Both `master` and `legacy-gpu-support` carry this state.

## Device profile

| Component | Value |
|-----------|-------|
| Device | OUKITEL WP55, Android 15, kernel 5.10.252-android12 |
| SoC | MediaTek MT6855 (Dimensity 930) |
| CPU | 2x Cortex-A78 @ 2.5 GHz + 6x Cortex-A55 @ 2.0 GHz (ARMv8.2-a, dotprod, fp16; **no i8mm**) |
| GPU | Mali-G68 MC4 (Vulkan via `/dev/dri/renderD128`, `ro.hardware.vulkan=mtk`) - **no NVIDIA, no CUDA** |
| RAM | 15 GiB (+ 8.4 GiB swap), ~10 GiB available at test time |
| Storage | 463 GB total, ~306 GB free |
| Termux | googleplay.2026.10.09, clang 21, cmake + ninja, shaderc 2026.2 (glslc) |
| Access | `ssh backstein` (port 8022); `termux-wake-lock` required so Android does not kill sshd/builds |

CPU boost verified under load: A78 cores at 2500000 kHz, A55 at 2000000 kHz
(no thermal throttling observed during the benchmarks). Idle clocks drop to
500-1050 MHz; always measure under load, not at idle.

Note: Termux `/tmp` is not writable for downloads; use `$HOME` or `$PREFIX/tmp`.

## Model profile

`prism-ml/Ternary-Bonsai-2.5-27B-GGUF` -> `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`
(5,993,834,848 bytes = 5.57 GiB, 26.90 B params, PTQ1_0 1.75 bpw ternary group 128).
Downloaded on-device at ~34 MB/s over WiFi.

GGUF metadata (parsed from the file header):

| Key | Value |
|-----|-------|
| general.architecture | `qwen35` (hybrid, base Qwen3.8-27B) |
| block_count | 64 (48 GDN linear-attention layers + 16 full-attention layers, `full_attention_interval=4`) |
| context_length | 262144 |
| embedding / ffn | 5120 / 17408 |
| attention heads | 24 Q / 4 KV, key_length = value_length = 256, rope dim 64 (sections 11,11,10,0), freq base 1e7 |
| GDN (ssm) | conv_kernel 4, state_size 128, group_count 16, time_step_rank 48, inner_size 6144 |
| prism.hadamard | version 1, block_size 1024, normalized-sylvester-walsh-hadamard, explicit sign mode |
| sampling defaults | temp 1.0, top_k 20, top_p 0.95, min_p 0.05 |
| tensors | 851 (449 F32 + 402 PTQ1_0), **no `*_s` scale tensors, no nextn/MTP head** in this file |

The `-mtp.gguf` variant (6.23 GB) carries the MTP head; the plain PTQ1_0 file does
not, so speculative decoding is unavailable with it. Chat template reasoning
efforts: `xhigh` (default), `medium`, `low` - there is no `none`.

## Deployment

```sh
# on the host: export the merged tree (no .git/build) to the device
tar --exclude=.git --exclude=build -cf - . | ssh backstein 'mkdir -p ~/llama.cpp-prism && tar -xf - -C ~/llama.cpp-prism'

# on the device: model
wget -O ~/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
  https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
```

Build (see `~/build_prism.sh` on the device):

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF \
  -DCMAKE_C_FLAGS="-O3 -march=armv8.2-a+dotprod+fp16" \
  -DCMAKE_CXX_FLAGS="-O3 -march=armv8.2-a+dotprod+fp16"
ninja -C build -j6 llama-server llama-cli llama-bench
```

Full build takes ~25 min on-device (6 jobs). **Vulkan is currently blocked**:
the upstream `gated_delta_net_cm.comp` shader needs
`GL_EXT_cooperative_matrix_maintenance1` (`coopMatPerElementEXT`), which Termux's
glslang (shaderc 2026.2) does not support yet. Also note Termux's `glslc` used to
be a symlink to `glslangValidator` - `pkg install shaderc` replaces it with the
real glslc. CPU is the working backend; re-enable `-DGGML_VULKAN=ON` once a newer
glslang lands.

Server launcher (`~/run_bonsai.sh` on the device):

```sh
llama-server -m ~/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
  -c 65536 -t 6 -tb 8 -b 2048 -ub 512 \
  -fa on --cache-type-k q8_0 --cache-type-v q8_0 \
  --host 127.0.0.1 --port 8080 -np 1
```

CLI flag changes vs. older llama.cpp: `-no-cnv` is now `-st/--single-turn`,
`--no-mmap` was replaced by the `--mmap {auto,mmap,mmap+mlock,...}` scheme.

## Benchmark results (measured)

### llama-bench thread sweep (pp32/tg32, q8_0 K+V, fa on, 1 repetition)

| threads | pp t/s | tg t/s |
|--------:|-------:|-------:|
| 4 | 0.73 | 0.61 |
| 6 | 0.89 | **0.74** |
| 8 | **1.00** | 0.66 |

- **tg (decode) is fastest at `-t 6`**; 8 threads hurts decode (A55 contention /
  bandwidth saturation).
- **pp (prompt) is fastest at `-t 8`**. Use split threads `-t 6 -tb 8`
  (server: `--threads-batch 8`); measured server pp rose 0.89 -> 1.01 t/s.

### Server / API measurements (64k context slot, q8_0 KV, fa on)

| Test | Result |
|------|--------|
| 64k KV allocation | `n_ctx_slot = 65536`, server health ok, stable; ~5.9 GiB RAM used + ~9 GiB reclaimable page cache (mmap), ~9 GiB still available |
| short chat (13-token prompt, 38 generated, `-t 6`, low effort) | prompt eval 15161 ms / 13 tok = **0.86 t/s**; eval 50249 ms / 38 tok = **0.74 t/s** |
| minimal chat, `-t 6 -tb 8`, low effort (46 prompt + 28 completion tokens) | **86 s end-to-end**, correct answer ("Hello") |
| opencode2 agent prompt (~604 tokens, `-tb 8`) | prompt processed in ~593 s = **~1.01 t/s**, no crash |
| agent generation at ~600-token context | **0.67 t/s** sustained (419+ tokens generated, stable) |

KV footprint estimate for 64k: 16 attention layers x 4 KV heads x 256 dim x 2
(K+V) x 65536 tokens x ~1.06 B (q8_0) = **~2.1 GiB**, plus ~50 MiB GDN state per
sequence. q4_0 KV halves it again.

### Other models on the same device (llama-bench, q8_0 K+V, fa on, 1 rep)

Qwen3.5-9B (8.95 B, qwen35 hybrid, pp256/tg64):

| Quant | threads | pp t/s | tg t/s |
|-------|--------:|-------:|-------:|
| Q4_K_M | 4 | 9.07 | 2.45 |
| Q4_K_M | 6 | 9.14 | 2.36 |
| Q4_K_M | 8 | 8.73 | 1.95 |
| **Q4_0** | **4** | ~11 | **2.61** |
| **Q4_0** | **6** | **11.98** | 2.50 |
| Q4_K_M + q4_0 KV | 6 | 8.58 | 2.21 |

Qwen3.5-4B (4.21 B, qwen35 hybrid, pp256/tg64):

| Quant | threads | pp t/s | tg t/s |
|-------|--------:|-------:|-------:|
| Q4_K_M | 4 | 16.34 | 4.30 |
| Q4_K_M | 6 | 18.27 | 4.29 |
| **Q4_0** | **4** | 19.26 | **4.83** |
| **Q4_0** | **6** | **21.33** | 4.64 |

Gemma-3-270M (268 M, **dense**, pp256/tg64):

| Quant | threads | pp t/s | tg t/s |
|-------|--------:|-------:|-------:|
| **Q8_0** | **2** | 422 | **52.73** |
| Q8_0 | 4 | 344 | 43.14 |
| **Q8_0** | **6** | **445** | 42.39 |
| Q4_K_M | 4 | 198 | 43.91 |
| Q4_K_M | 6 | 235 | 42.48 |

Cross-model summary (best pp / best tg):

| Model | arch | best pp | best tg | best config |
|-------|------|--------:|--------:|-------------|
| Gemma-3-270M Q8_0 | dense | 445 | 52.7 | t2 (tg) / t6 (pp) |
| Qwen3.5-4B Q4_0 | hybrid | 21.3 | 4.83 | t4 (tg) / t6 (pp) |
| Qwen3.5-9B Q4_0 | hybrid | 12.0 | 2.61 | t4 (tg) / t6 (pp) |
| Bonsai-27B PTQ1_0 | hybrid | 1.0 | 0.74 | t6 (tg) / t8 (pp) |

Findings:
- **Q4_0 beats Q4_K_M** for the qwen35 hybrid models (simpler block layout /
  repack path): +31% pp on 9B, +17% pp / +12% tg on 4B.
- **Gemma-270M is dense**, so it gets a real batched GEMM and hits 400+ pp t/s
  (the hybrid qwen35 models are pp-limited by the sequential GDN recurrence).
  Q8_0 is ~2x faster than Q4_K_M here and near-lossless; **tg peaks at t2**
  (less thread overhead on a tiny model).
- For interactive / opencode use, **Qwen3.5-4B Q4_0** (~4.8 tg, ~21 pp) is the
  practical sweet spot; **Gemma-270M Q8_0** (~53 tg) for fast simple tasks.

### Correctness / stability verification

- `llama-cli -st -p "The capital of France is" --temp 0` -> coherent reasoning, correct answer.
- `--reasoning-budget 0`, "capital of France one word" -> **"Paris"**.
- API chat with `reasoning_effort: low` -> **"Hello! How can I help you today?"** with separate `reasoning_content`.
- 64k server: repeated requests, cancellations and restarts without corruption; PTQ1_0 + Hadamard + hybrid GDN path verified end-to-end on aarch64.
- One merge bug found and fixed during these tests: the prism single-state `build_rs` early return must skip the `from_cache` path (empty gather -> `conv_states` reshape assert). See commit `eb0cc9bd0`.

## Levers that matter

1. **Split decode/batch threads** `-t 6 -tb 8`: best of both (see table).
2. **Flash Attention `-fa on` is REQUIRED for a quantized V cache**
   (`--cache-type-v q8_0/q4_0`). `-fa off` + quantized V fails at context creation
   ("quantized V cache requires flash_attn to be enabled").
3. **KV cache type**: `q8_0` K+V for 64k on 15 GiB RAM fits comfortably with mmap;
   `q4_0` halves KV again at some quality cost (needs `-fa on` too).
4. **mmap (default)** keeps the 5.57 GiB weights reclaimable; `--mmap mmap+mlock`
   pins them if RAM allows. Avoid no-mmap under memory pressure.
5. **Reasoning effort**: default `xhigh` emits 400+ thinking tokens before acting
   (~10 min at 0.67 t/s). Use `low` (chat_template_kwargs) or `--reasoning-budget 0`
   for short interactive tasks.
6. **`-c 65536`** allocates the full 64k KV; verified stable.

## Kernel-level findings (why it is slow, and what would help)

- **PTQ1_0 has `nrows = 1` on this CPU** (the `nrows = 2` i8mm matmul path needs
  `__ARM_FEATURE_MATMUL_INT8`, which Cortex-A78/A55 lack). Prompt processing thus
  cannot use the 2-column matmul kernel, so **pp ~ tg** (~1 t/s) instead of the
  usual pp >> tg. A NEON batched GEMM / repack path for PTQ1_0 (analogous to the
  existing Q1_0 repack GEMV/GEMM) is the biggest pp lever.
- The **hybrid GDN recurrence is sequential per token** even in chunked mode, so
  the 48 GDN layers dominate both pp and tg. The CPU GDN kernel uses NEON
  vec_dot/mad/scale; a tiled/chunked GEMM formulation would help pp.
- The **Hadamard transform is already fast**: `llama_mul_mat_hadamard` sets
  `GGML_HINT_SRC0_IS_HADAMARD`, and the CPU mul_mat routes it to the O(n log n)
  SIMD FWHT (`ggml_compute_forward_fwht`), not a dense matmul.
- PTQ1_0 vec_dot uses NEON dotprod (`vdotq_s32`) - already optimized for decode.
- tg at 0.67-0.74 t/s streams ~4-4.5 GB/s effective; the remaining headroom to
  the LPDDR bandwidth ceiling is dequant + GDN compute, not clocks.

## opencode agent test

- The native `opencode` (guysoft/opencode-termux v1, Bun 1.2.13) **fails on Google
  Play Termux** with `CouldntReadCurrentDirectory` (bun walks up to `/` and
  `/data/`, which the Play sandbox denies; upstream issues #16/#22/#23).
  **`opencode2` v1.0.3-rc3** (official Bun 1.4.2 android target,
  `v2.0.0-android-termux.2`) works on the Play build. Install the standalone zip:
  wrapper -> `$PREFIX/bin/opencode2`, `opencode2.bin` + `libopentui.so` ->
  `$PREFIX/libexec/opencode2/`.
- Config `~/.config/opencode/opencode.json`: provider `llamacpp`
  (`@ai-sdk/openai-compatible`) at `http://127.0.0.1:8080/v1`, model
  `bonsai-2.5-27b-ptq1`, context limit 65536.
- Measured: opencode2 connects, the ~604-token agent system prompt processes in
  ~10 min at 1.01 t/s, then generation runs stably at 0.67 t/s (419+ tokens, no
  crashes). With default `xhigh` reasoning the first tool call takes longer than
  typical client timeouts - opencode2 then cancels and retries the request.
  **The model is stable under the agent workload; interactive agent use is
  impractical at this speed until the pp kernel levers land.** Use `low` reasoning
  and long client timeouts for end-to-end agent runs.
- Ops note: run long device commands detached (`nohup ... &`). When an SSH session
  drops, its foreground curl/client dies and the server cancels the in-flight
  task - this looks like a model failure but is a client disconnect.

## Open points

- NEON batched GEMM / repack for PTQ1_0 (biggest pp lever, see above).
- Chunked GDN GEMM formulation for prompt batches.
- Re-enable Vulkan once Termux glslang supports `coopMatPerElementEXT`.
- i8mm-capable edge SoCs (Cortex-A710/X2+) would unlock the `nrows=2` PTQ1_0 path.