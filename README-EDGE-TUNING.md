# Edge tuning: Bonsai 2.5 27B PTQ1_0 on Dimensity 930 (OUKITEL WP55)

Companion to `README-LEGACY-GPU.md`. This document covers the **phone/edge** target
(the legacy-gpu CUDA pool is covered there). All numbers measured on-device in
Termux, CPU backend, model `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (5.57 GiB, 1.75 bpw
ternary, qwen35 hybrid: 48 GDN layers + 16 full-attention layers, Hadamard-folded).

## Device profile

| Component | Value |
|-----------|-------|
| SoC | MediaTek MT6855 (Dimensity 930) |
| CPU | 2x Cortex-A78 @ 2.5 GHz + 6x Cortex-A55 @ 2.0 GHz (ARMv8.2-a, dotprod, fp16; **no i8mm**) |
| GPU | Mali-G68 MC4 (Vulkan via `/dev/dri/renderD128`) - **no CUDA** |
| RAM | 15 GiB (+ 8.4 GiB swap) |
| OS | Android 15, Termux (Google Play build) |

## Build

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF \
  -DCMAKE_C_FLAGS="-O3 -march=armv8.2-a+dotprod+fp16" \
  -DCMAKE_CXX_FLAGS="-O3 -march=armv8.2-a+dotprod+fp16"
ninja -C build llama-server llama-cli llama-bench
```

**Vulkan is currently blocked on-device**: the upstream `gated_delta_net_cm.comp`
shader needs `GL_EXT_cooperative_matrix_maintenance1` (`coopMatPerElementEXT`),
which Termux's glslang (shaderc 2026.2) does not support yet. CPU is the working
backend. Re-enable `-DGGML_VULKAN=ON` once a newer glslang lands in Termux.

## Baseline and tuned throughput (llama-bench, pp32/tg32, q8_0 KV, fa on)

| threads | pp t/s | tg t/s |
|--------:|-------:|-------:|
| 4 | 0.73 | 0.61 |
| 6 | 0.89 | **0.74** |
| 8 | **1.00** | 0.66 |

- **tg (decode) is fastest at `-t 6`**; 8 threads hurts decode (A55 contention /
  bandwidth saturation).
- **pp (prompt) is fastest at `-t 8`**. Use split threads: `-t 6 -tb 8`
  (server: `--threads-batch 8`). Measured pp rose 0.89 -> 1.01 t/s with `-tb 8`.

## Levers that matter

1. **Split decode/batch threads** `-t 6 -tb 8`: best of both (see table).
2. **Flash Attention `-fa on` is REQUIRED for a quantized V cache**
   (`--cache-type-v q8_0/q4_0`). `-fa off` + quantized V fails at context creation.
3. **KV cache type**: `q8_0` K+V halves the 64k KV footprint (~2.1 GiB for the 16
   attention layers: 4 KV heads x 256 dim x 64k). `q4_0` halves it again at some
   quality cost. For 64k context on 15 GiB RAM, q8_0 + mmap fits comfortably.
4. **mmap (default)** keeps the 5.57 GiB weights reclaimable; `--mmap mmap+mlock`
   pins them if RAM allows. Avoid loading with no-mmap under memory pressure.
5. **`-c 65536`** allocates the full 64k KV; verified stable (server health ok,
   correct long-context output).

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

## opencode agent test

- The native `opencode` (guysoft/opencode-termux v1, Bun 1.2.13) **fails on Google
  Play Termux** with `CouldntReadCurrentDirectory` (bun walks up to `/` and
  `/data/`, which the Play sandbox denies). Use **`opencode2` v1.0.3-rc3**
  (official Bun 1.4.2 android target) - it works on the Play build.
- Config `~/.config/opencode/opencode.json` points the `llamacpp` provider at
  `http://127.0.0.1:8080/v1`, model `bonsai-2.5-27b-ptq1`.
- At ~1 t/s the large opencode system prompt (~600 tokens) takes ~10 min for the
  first turn; later turns reuse the KV cache. Interactive agent use is impractical
  at this speed until the pp kernel levers above land. The model itself is stable
  and correct under the agent workload (no crashes, coherent tool calls).

## Recommended server command

```sh
llama-server -m Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
  -c 65536 -t 6 -tb 8 -b 2048 -ub 512 \
  -fa on --cache-type-k q8_0 --cache-type-v q8_0 \
  --host 127.0.0.1 --port 8080 -np 1
```