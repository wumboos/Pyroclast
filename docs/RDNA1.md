# RDNA 1 (gfx1010) experimental support

This branch adds an experimental **RDNA 1 / gfx1010** target (RX 5700 XT / RX 5600 XT family) on Linux. It was developed and smoke-tested on an **RX 5700 XT 8 GB (gfx1010, 14-core AVX2 host, 70 GB RAM)** using the ROCm SDK bundled with the PolyStrata environment (`_rocm_sdk_devel`, HIP/AMD clang 23, ROCm 7.14 libraries).

It is a proof of concept: Qwen4-35B-A3B loads and answers, but it is not performance-tuned and only the Qwen4 kernel set is recommended.

## Changes

- `build.rs`: added `gfx1010` to `CHIPS` (compiled through the existing GFX10 / RDNA2 no-matrix-units path).
- `kernels/prelude.h`:
  - added an `RDNA1` macro (`__gfx1010__` / `__gfx1011__` / `__gfx1012__`);
  - RDNA1 lacks the `dot10-insts` and `dot1-insts` instructions used by the RDNA2 path (`v_dot2c_f32_f16_dpp`, `v_dot4c_i32_i8_dpp`, and the compiler builtins `__builtin_amdgcn_fdot2` / `sdot4`). For RDNA1, `dot2`, `dot2_of` and `dot4_of` use `__builtin_amdgcn_mov_dpp8` plus ordinary FP32 FMA / signed-byte integer products instead;
  - RDNA2/RDNA3/RDNA4 code paths are unchanged.
- `kernels/deepseek.cpp`: RDNA1 fallback for `dot4` using ordinary signed-byte products.
- `src/hip.rs`:
  - `rdna2()` and the one-queue workaround now also recognise `gfx101*` and Linux `gfx_target_version` values for RDNA1 (`1001xx`);
  - `family()` reports `"RDNA 1"`.
- `src/ui/pc.rs`: RX 5000 / `gfx1010..1012` are classified as experimental (`Look`) instead of unsupported, and the hardware-check wording was updated.

## Build

Requirements on the Linux host:

- Rust `1.100.0` (from `rust-toolchain.toml`);
- a ROCm SDK with `llvm/bin/clang++` and `lib/libamdhip64.so*`. On the test VM this was:

```bash
export PYROCLAST_ROCM=/home/wumboos/polystrata/.venv/lib/python3.12/site-packages/_rocm_sdk_devel
export PYROCLAST_HIP=$PYROCLAST_ROCM/lib/libamdhip64.so.7
export LD_LIBRARY_PATH=$PYROCLAST_ROCM/lib:$PYROCLAST_ROCM/llvm/lib
```

Build the Qwen4 kernel set (the full 21-kernel build currently makes clang 23 segfault while compiling `nemochonk.cpp` for gfx1010; that is not needed for Qwen4):

```bash
export PYROCLAST_CHIPS=gfx1010
export PYROCLAST_KERNELS=probe,qwen4,qwen4k,qwen4k3,qwen4km,qwen4i,qwen4a,qwen4g,qwen4f
cargo build --release
```

See `tools/build-rdna1.sh` for a small wrapper.

## Smoke-test result

With `PYROCLAST_CHIPS=gfx1010` and the Qwen4 kernel set, using the existing GSQ-RCO IQ3_XXS GGUF:

```bash
export PYROCLAST_ROCM=...
export PYROCLAST_HIP=$PYROCLAST_ROCM/lib/libamdhip64.so.7
export LD_LIBRARY_PATH=$PYROCLAST_ROCM/lib:$PYROCLAST_ROCM/llvm/lib
./target/release/pyroclast probe
./target/release/pyroclast serve \
  --model /path/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ctx 8192 --reserve 2 --threads 12 --bind 127.0.0.1 --port 8084
```

`probe` output on the RX 5700 XT:

- `GPU AMD Radeon RX 5700 XT (gfx1010, RDNA 1) | 7.8 of 8.0 GiB free`
- matrix-unit data-order check passed ("ordinary instructions do their work: data order as assumed")
- Q8 GEMV 296–310 GB/s; launch and mailbox tests passed.

Server load:

- page-locked 21.2 GiB, then 13.9 GiB of RAM
- weights loaded after 561 s; **ready after 778 s** (cold, main GGUF + 21.7 GB Q8_0 ngram table on disk)
- **2413 of 10240 experts in VRAM**, ~6.7 GB VRAM, max context 8192, 228 µs per expert over PCIe.

Smoke generations (`temperature=0`):

- `Reply with exactly: OK` → `OK` (prompt 40.5 tok/s, short decode ~31 tok/s)
- `17*23+45` → `**436**` (prompt 55.2 tok/s, short decode ~22.5 tok/s)

Short generations are slow because RDNA1 has no dot-product instructions (the fallback uses plain FMA/IMUL) and because only 2413 experts fit in 8 GB. Expect better numbers with an RDNA 2/3 card; this branch is only for getting gfx1010 running.

## Known limitations

- Only the **Qwen4** kernel set was built/tested.
- `nemochonk.cpp` crashes AMD clang 23 when targeting gfx1010; the full kernel build is therefore not recommended yet.
- `probe` exits nonzero when `PYROCLAST_KERNELS` omits other model kernels; its hardware checks themselves pass.
- Model loading is slow on the test machine (~13 min cold for the GSQ IQ3_XXS + 21.7 GB Q8_0 ngram table).
- Decode is slightly below PolyStrata on the same card in the standard-v1 suite, while prompt processing is faster; correctness was verified by `probe`, `bench`, short generations and the standard-v1 sanity checks (10/12, same I2/R4 failures as PolyStrata GSQ), not yet by a full `pyroclast check` run.
- Only the f16 dot-product fallback has been optimized; packed-FP16 / other kernel tuning is not done yet.

## Tuning experiments (RX 5700 XT 8 GB)

Tested on the same VM106 setup with GSQ-RCO IQ3_XXS, `--ctx 8192 --reserve 2 --threads 12`, `bench --pp 1024 --tg 128 --rounds 2`. All numbers are tok/s unless noted.

### 1. RDNA1 dot-product fallback optimization

Initial fallback did `mov_dpp8` + two f16→f32 conversions + two FMAs per output lane for every `dot2_of`. The optimized version converts each packed f16 pair once, then accumulates both halves with two `v_fmac_f32_dpp` instructions per lane (`dots_of_half`, `dots_four_half`, `mmul_led`, `mmuls_led`). `probe` still passes the f16 tiny-number / data-order checks.

| build | read 1024 tokens | write 128 tokens | CPU per token | tokens/pass |
|---|---|---|---|---|
| initial fallback | 319 / 323 | 61.1 / 71.3 | 6.23 / 5.12 ms | 1.53 / 2.54 |
| optimized fallback | **420 / 483** | 62.0 / 72.3 | 6.16 / 5.13 ms | 1.53 / 2.70 |

Prompt reading improved by **+32 % / +50 %**; decode was essentially unchanged because it is dominated by expert swapping/PCIe. The optimization was merged into `kernels/prelude.h`.

### 2. Built-in `tune` sweep (`tune --n 200`, 4 chats, mean writing tok/s)

| knob | values | results |
|---|---|---|
| `swaps` | 16 / 8 / 24 / 32 | 55.3 / 56.8 / 57.1 / 57.3 |
| `guess` | 0 / 3 / 5 / 7 | 53.5 / 55.7 / 57.2 / 54.6 |
| `bar` | 0.2 / 0.35 / 0.5 | 51.8 / 55.4 / 57.3 |
| `memory` | 80 / 160 / 240 | 55.5 / 57.2 / 55.9 |
| `copy` | 3 / 7 / 15 | 57.1 / 56.7 / 55.2 |

Differences outside `bar 0.2` / `guess 0` were within run-to-run noise (~±2 tok/s). Defaults `swaps=16, guess=5, bar=0.35, memory=160, copy=7` are fine; `guess=5` is clearly better than turning guessing off.

### 3. Startup settings (bench)

| settings | read | write | experts in VRAM |
|---|---|---|---|
| `--reserve 2 --threads 12` (baseline) | 420 / 483 | 62.0 / 72.3 | 2413 |
| `--reserve 1.5 --threads 12` | 416 / 448 | 63.7 / 71.1 | 2790 |
| `--reserve 1.5 --threads 12 --swaps 32 --bar 0.5` | 420 / 471 | 64.5 / 71.8 | 2790 |
| `--reserve 1.5 --threads 14 --belt 8 --swaps 32 --bar 0.5` | 408 / 413 | **43.4 / 45.6** | 2790 |
| `--reserve 1.5 --threads 14 --belt 4 --swaps 32 --bar 0.5` | 411 / 431 | **42.0 / 46.6** | 2790 |

- **`--threads 14` is the regression**: CPU time per token doubled (7.7–10.2 ms vs ~5 ms) and writing fell ~35 %; keep `--threads 12` on the 14-core host.
- `--reserve 1.5` adds experts in VRAM (2413 → 2790) but writing was roughly flat; keep `--reserve 2` for headroom.
- `--belt 8` did not improve anything; auto/4 is fine.
- Load time is dominated by reading ~37 GB of model + ngram table from disk (110–423 s when partially cached, 778 s cold). Page-locked 35 GB evicts the page cache between runs, so repeat loads vary a lot.

**Recommended VM106 Pyroclast invocation:**

```bash
./target/release/pyroclast serve \
  --model /path/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ctx 8192 --reserve 2 --threads 12 --bind 127.0.0.1 --port 8084
```

A `--prefill-cpu-cost 2` run was attempted but did not finish within a 520 s timeout because of a cold model load; not measured yet.

## Standard-v1 benchmark (RX 5700 XT 8 GB)

GSQ-RCO IQ3_XXS, `serve --ctx 32768 --reserve 2 --threads 12 --bind 127.0.0.1 --port 8084`, 2413 of 10240 experts in VRAM, ready after 874 s cold, suite runtime 5 min 23 s after load. The frozen `standard-v1` suite (21/21 required requests, 0 failed) ran against Pyroclast through a small shim that only supplies the Strata `/health`, `/props`, `/v1/status` and `/metrics` status fields; chat completions and all timings are Pyroclast's.

Reference is the PolyStrata GSQ-RCO IQ3_XXS standard-v1 run on the same card (131072 ctx, q8_0 KV, MTP).

| Case | Pyroclast prompt tok/s | PolyStrata prompt tok/s | Pyroclast decode tok/s | PolyStrata decode tok/s | Pyroclast TTFT s | PolyStrata TTFT s |
|---|---|---|---|---|---|---|
| short (~80 tok) | n/a | n/a | 57.2 (51.3–58.6) | 60.6 (43.1–61.7) | 1.34 (1.03–3.50) | 0.52 (0.38–0.61) |
| prompt-4k | **490.2** (466.7–528.7) | 442.3 (424.4–460.3) | 52.2 (51.2–52.4) | 56.1 (43.5–56.7) | 9.04 (8.41–9.50) | 9.21 (8.85–9.58) |
| prompt-16k | **475.4** (446.9–524.5) | 448.0 (446.7–465.5) | 46.1 (39.3–48.6) | 44.9 (43.6–59.4) | 35.65 (32.30–37.52) | 36.55 (35.18–36.65) |

- Prompt reading is **+10.8 % (4k)** and **+6.1 % (16k)** faster than PolyStrata; decode is **−5.6 % (short)**, **−6.9 % (4k)** and **+2.7 % (16k)** respectively.
- Sanity: **10/12** for both (instruction 3/4, retrieval 3/4, tool calls 4/4); the same two cases fail, `I2` and `R4`, because the answer is not a single strict JSON value.
- 16k requests were capped on 2/3 Pyroclast runs vs 3/3 PolyStrata runs, so their total times are not directly comparable (42.6 s vs 48.1 s).
- The report is marked **nonconforming** only because the Strata commit is unknown and the model file was not hashed; all 21 required requests completed.

