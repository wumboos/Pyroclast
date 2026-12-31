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
- Performance is well below PolyStrata on the same card; correctness was verified only by short generations, not by a full `pyroclast check` / `bench` run.
- RDNA1 kernel optimizations (packed FP16, better DPP scheduling or native half2 operations where the ISA permits) are not implemented yet.
