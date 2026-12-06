# Termux edge install + launcher

Bash scripts to install the **llama.cpp-legacy-gpu** fork (upstream `b13024` +
PrismML ternary merge) on a phone and run the tuned models. Target reference
device: OUKITEL WP55 / Dimensity 930 (see `../../README-EDGE-TUNING.md`).

## Quick start (fresh Termux)

```sh
# one-liner bootstrap (installs deps, clones+builds the fork, pulls models,
# installs the llama-start launcher):
pkg install -y wget
wget -qO- https://raw.githubusercontent.com/h3rb3rn/llama.cpp-legacy-gpu/main/scripts/termux/install.sh | bash

# or with options:
bash install.sh --models all --opencode --jobs 6
```

Then launch a model:

```sh
llama-start qwen3.5-4b-q4_0 --daemon     # tuned: -t 4 -tb 6, q8_0 KV, fa on
llama-start --status                     # health check
llama-start --list                       # model catalog + tuned defaults
llama-start --stop                       # stop the server
```

`llama-start` grabs a wake-lock and runs the server detached, so an SSH
disconnect will not kill it (a foreground client dying makes the server cancel
the in-flight request).

## install.sh options

| flag | default | meaning |
|------|---------|---------|
| `--dir DIR` | `$HOME/llama.cpp-legacy-gpu` | checkout/build dir |
| `--branch BR` | `main` | git branch |
| `--models LIST` | `qwen3.5-4b-q4_0,gemma-270m-q8_0` | comma list or `all` |
| `--jobs N` | `nproc` | build parallelism |
| `--march FLAGS` | `armv8.2-a+dotprod+fp16` | CPU arch flags |
| `--vulkan` | off | attempt Vulkan build (see note) |
| `--opencode` | off | install opencode2 + provider config |
| `--no-models` | off | skip model downloads |

Model catalog: `bonsai-27b-ptq1` (5.99 GB), `qwen3.5-9b-q4_0` (5.38 GB),
`qwen3.5-4b-q4_0` (2.58 GB), `gemma-270m-q8_0` (292 MB).

## start.sh / llama-start

Per-model tuned defaults (measured on Dimensity 930, CPU, q8_0 KV, fa on):

| key | file | -t | -tb | max ctx |
|-----|------|---:|----:|--------:|
| bonsai-27b-ptq1 | Ternary-Bonsai-2.5-27B-PTQ1_0.gguf | 6 | 8 | 65536 |
| qwen3.5-9b-q4_0 | Qwen3.5-9B-Q4_0.gguf | 4 | 6 | 65536 |
| qwen3.5-4b-q4_0 | Qwen3.5-4B-Q4_0.gguf | 4 | 6 | 65536 |
| gemma-270m-q8_0 | gemma-3-270m-it-Q8_0.gguf | 2 | 6 | 32768 |

Overrides: `--ctx --threads --batch-threads --port --host --kv`.
Modes: `--daemon` (detached + health wait), `--foreground`, `--stop`,
`--status`, `--list`.

## opencode2 agent front-end

`install.sh --opencode` installs the native Android **opencode2** build
(guysoft/opencode-termux v1.0.3-rc3). The plain `opencode` v1 build fails on
Google-Play Termux (`CouldntReadCurrentDirectory`); opencode2 works. Config is
written to `~/.config/opencode/opencode.json` pointing at
`http://127.0.0.1:8080/v1`.

```sh
llama-start qwen3.5-4b-q4_0 --daemon
opencode2
```

At ~4.8 tg / ~21 pp t/s (Qwen3.5-4B Q4_0) the agent loop is usable; the 27B
Bonsai (~0.7 tg / ~1 pp) is too slow for interactive agent use.

## Notes / gotchas

- **CPU-only by default.** The upstream `gated_delta_net_cm.comp` Vulkan shader
  needs `GL_EXT_cooperative_matrix_maintenance1`, unsupported by Termux glslang.
  `--vulkan` naturalizes `/system/lib64/libvulkan.so` and tries anyway.
- **Termux `/tmp` is not writable** for downloads; scripts use `$HOME/tmp`.
- **`glslc`** in Termux is a symlink to `glslangValidator`; `pkg install shaderc`
  (done by install.sh) provides the real glslc.
- **Quantized V cache requires `-fa on`** (the launcher always sets it).
- Build is a shallow clone (`--depth 1`); vendor deps are in-tree (no submodules).