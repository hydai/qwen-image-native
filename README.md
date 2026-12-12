# qwen-image-native

A native Qwen-Image-2.1 text-to-image engine for **Apple silicon on macOS (Metal)** and **AMD RDNA 3.5 on Linux (HIP)**. Both backends run the Qwen3-VL-8B text encoder, 32-block DiT, Euler sampler, and 64-channel RGBA WanVAE decoder from the same checkpoints. The inference executable has no Python dependency.

[Build and run on macOS](#macos-with-apple-silicon) · [Build and run on AMD](#linux-with-amd-rdna-35) · [Kyoto image example](#kyoto-fox-woman-in-the-rain)

The HIP backend targets the Radeon 8060S Strix Halo (`gfx1151`) using native `v_wmma_i32_16x16x16_iu4`, `v_wmma_i32_16x16x16_iu8`, and `v_wmma_f32_16x16x16_bf16` instructions.

The AMD kernels were tuned with closed-loop `rocprofv3` hardware PMC profiling and the companion silicon-calibrated simulator [`rdna35-roofline-estimator`](https://github.com/AyaSakura-comp/rdna35-roofline-estimator) (`2.09–3.29%` MAE across all INT4 GEMMs and FlashAttention kernels).

### Headline Result (`1824×1216` 3:2, 8-step Turbo, AMD Radeon 8060S Strix Halo)

- **ComfyUI Official BF16 Turbo**: `130.51 s` (`~14,000 ms/step`)
- **Native W8A8 + BF16 FA**: **`32.00 s`** (`3,895 ms/step`, **`4.08×`** faster, `29.23 dB / SSIM 0.9667`)
- **Native 100% ALL-INT4 DiT (`W4A4-g128` GEMMs + `A4W4-Full BN=64` FlashAttention)**:
  - **`20.77 s` E2E Compute** (`TE 38.6 ms` + `8-step DiT 19.89 s` (`2,495 ms/step`) + `VAE 847 ms`) — **`6.28×` faster than ComfyUI Turbo**
  - **`24.19 dB` PSNR / `0.9021` SSIM** vs official BF16
  - **`SPILL = 0`** across all **98** device kernels
  - **100% bit-exact repeat determinism** (`cmp` identical PNG bytes across runs)
  - **`12.56 GiB` peak GTT** (net `+7.34 GiB` over system idle; DiT INT4 stage net `+4.26 GiB`, zero leaks across TE → DiT → VAE)

---

## Visual Comparison (`1824×1216` 3:2, Seed 42, 8-step Euler)

| Official BF16 Turbo (`130.51 s`, Ref) | Native W8A8 + BF16 FA (`32.00 s`, `29.23 dB`) |
| :---: | :---: |
| ![BF16 Turbo](assets/bf16_turbo_130s.jpg) | ![Native W8A8](assets/native_w8a8_32s.jpg) |

| Native `INT4-g64 + FA-A4W4-Full` (`23.28 s`, `22.60 dB`) | Native **100% ALL-INT4** (`20.77 s`, `24.19 dB`) |
| :---: | :---: |
| ![Native INT4-g64 + FA-INT4](assets/native_i4g64_fai4_23s.jpg) | ![Native 100% ALL-INT4](assets/native_all_int4_20s.jpg) |

---

## Anime Examples (`100% ALL-INT4`, `1824×1216` 3:2, 8-step Turbo)

All four `1824×1216` anime illustrations below were generated end-to-end on the **100% ALL-INT4** path (`w4a4_h256_gptq_g128` + `--fa-i4 2`, peak GTT **`10.19 GiB`**) in **`21.0–21.4 s`** each:

| Moonlit Shrine (`21.04 s`, seed `101`) | Cyberpunk Arcade (`21.22 s`, seed `202`) |
| :---: | :---: |
| ![Moonlit Shrine Bunny Girl](assets/bunny_1_moonlit.jpg) | ![Cyberpunk Arcade Bunny Girl](assets/bunny_2_cyberpunk.jpg) |

| Sunlit Patisserie Café (`21.40 s`, seed `303`) | Theater Spotlight (`21.28 s`, seed `404`) |
| :---: | :---: |
| ![Sunlit Cafe Bunny Girl](assets/bunny_3_cafe.jpg) | ![Theater Stage Bunny Girl](assets/bunny_4_stage.jpg) |

<details>
<summary>Exact prompts &amp; reproduction commands</summary>

```bash
# Prepare any custom prompt on CPU (writes tok_ids.bin, noise.bin, sigmas.bin)
python3 tools/prepare_prompt.py \
  --prompt "High-quality Japanese anime illustration, cel-shaded light novel key visual style, a cute anime bunny girl with long flowing silver-white hair, soft tall white rabbit ears with pink inner fur, and sparkling crimson eyes, wearing an elegant dark navy and gold kimono-inspired bunny outfit with white lace ribbons, sitting on a wooden veranda overlooking a glowing lantern-lit mountain shrine under a giant luminous full moon and starry night sky, drifting cherry blossom petals, crisp clean lineart, vibrant anime lighting, masterpiece, ultra detailed" \
  --seed 101 --width 1824 --height 1216 --out-dir ./prompts/bunny_1_moonlit

# Run 100% ALL-INT4 native engine (~21.0 s E2E)
./build/qwen_image_native \
  --mode generate --width 1824 --height 1216 \
  --ref-dir ./prompts/bunny_1_moonlit \
  --i4-path /path/to/w4a4_h256_gptq_g128.safetensors \
  --i4-mask 15 --fa-i4 2 \
  --out-png bunny_1_moonlit.png
```

</details>

---

## AMD End-to-End Benchmarks (`1824×1216`, 8-step Turbo)

| Configuration | DiT (med/step) | DiT 8-step | VAE | **E2E Compute** | vs BF16 (PSNR / SSIM / MAE) | Peak GTT |
|---|---:|---:|---:|---:|---|---:|
| ComfyUI Official BF16 Turbo | `~14,000 ms` | `~112 s` | `16.1 s` | `130.51 s` | Reference | — |
| Native W8A8 + BF16 FA | `3,895 ms` | `31.10 s` | `0.86 s` | `32.00 s` | `29.23 dB / 0.9667 / 2.27` | — |
| Native W8A8 + `FA-A4W4-QK` (`--fa-i4 1`) | `3,761 ms` | `30.06 s` | `0.86 s` | `30.95 s` | `25.37 dB / 0.9390 / 4.25` | `12.66 GiB` |
| Native W8A8 + `FA-A4W4-Full` (`--fa-i4 2`) | `3,551 ms` | `28.39 s` | `0.85 s` | `29.27 s` | `18.27 dB / 0.7723 / 13.38` | `12.68 GiB` |
| Native `INT4-g64` + BF16 FA | `3,139 ms` | `25.17 s` | `0.87 s` | `26.08 s` | `23.30 dB / 0.8669 / 7.20` | — |
| Native `INT4-g64` + `FA-A4W4-QK` (`--fa-i4 1`) | `3,020 ms` | `24.10 s` | `0.85 s` | `24.98 s` | `21.61 dB / 0.8434 / 8.50` | `12.55 GiB` |
| Native `INT4-g64` + `FA-A4W4-Full` (`--fa-i4 2`) | `2,789 ms` | `22.38 s` | `0.86 s` | **`23.28 s`** | **`22.60 dB / 0.8482 / 8.19`** | `12.56 GiB` |
| Native `INT4-g128` + BF16 FA | `2,819 ms` | `22.62 s` | `0.87 s` | `23.53 s` | `17.78 dB / 0.7313 / 14.87` | — |
| Native `INT4-g128` + `FA-A4W4-QK` (`--fa-i4 1`) | `2,724 ms` | `21.83 s` | `0.84 s` | **`22.71 s`** | **`24.80 dB / 0.9027 / 5.88`** | `12.55 GiB` |
| **Native `INT4-g128` + `FA-A4W4-Full` (100% ALL-INT4)** | **`2,495 ms`** | **`19.89 s`** | **`0.85 s`** | **`20.77 s`** | **`24.19 dB / 0.9021 / 6.23`** | **`12.55 GiB`** |

---

## Architecture & RDNA 3.5 Kernel Engineering

### 1. Native INT4 WMMA DiT GEMMs (`src/kernels_gemm_i4.hip`)
- Uses native `v_wmma_i32_16x16x16_iu4_w32` (`16 cyc/SIMD32`, **`105.7 TOP/s`** @ `2.58 GHz`) on offline-packed `[N/BN, K/128, BN, 64B]` tiles that preserve 16/16 LPDDR5X sub-channel parallelism (`96.8%` row hit).
- **32 KiB double-buffered XOR-swizzled LDS** (`128×128×128`, 8 waves, `<= 208 VGPRs` → `3 WGs/WGP = 24w/WGP`, `SPILL = 0`) with dual-WMMA `ds_load_b128` scheduling and shared-memory `X` group-scale staging.
- Fused epilogues: **Split-QKV** (`12288×4096`), **SwiGLU** (`24576×4096`), **GateResid** (`4096×4096`, `4096×12288`), plus fused **AdaLN + Hadamard-256 ConvRot + dynamic per-group INT4 quant** and optional **SVDQuant rank-32** low-rank branch.
- Sustained `rocprofv3` PMC performance @ `1824×1216` (`M=8664`): `GateUp 23.19 ms` (`75.2 TOP/s`), `MlpOut 11.57 ms` (`75.4 TOP/s`), `QKV 10.96 ms` (`79.6 TOP/s`), `AttnOut 3.68 ms` (`79.0 TOP/s`).

### 2. Native INT4 WMMA FlashAttention (`src/kernels_fa_i4.hip`)
RDNA 3.5 has no mixed `iu8×iu4` WMMA instruction; only symmetric `iu4×iu4` (`signA`, `signB` independently selectable) delivers the `2×` matrix-core throughput boost. We ship two hardware-verified modes:
- **Mode 1 (`--fa-i4 1`, `A4W4-QK + BF16-PV`)**: Deterministic 2-stage K-mean centering + in-register `H_128` Walsh-Hadamard rotation + per-group64 signed INT4 `Q4@K4` (`BN=32`, `Q4` pinned in 16 VGPRs vs 64 in BF16, `24.5 KiB` double-buf LDS, `183 VGPRs` → `2 WGs/WGP = 32w/WGP`) + BF16 `PV`. Measured: **`30.14 ms/blk` (`41.09 TF/s`)**.
- **Mode 2 (`--fa-i4 2`, `A4W4-Full BN=64`)**: `K-smooth + H_128 + g64 Q4@K4` + **`H_128` per-token signed `V4`** with per-token `s_v[j]` folded into importance-weighted `P_w = exp2(s - m) * s_v[j]` quantized on-the-fly to **unsigned `u4` (`[0..15]`)** for signed×unsigned `v_wmma_i32_16x16x16_iu4(true, V_i4, false, P_u4)` + **fused wave-local `H_128` inverse-rotation epilogue** in dead `smem` (zero extra DRAM pass).
  - Solves the Qwen-Image-2.1 concatenated text-prefix outlier problem (62 high-magnitude text tokens mixed with 8,664 image tokens destroy naive per-channel `V4`).
  - `BN=64` double-buffered LDS (`17.5 KiB`, `191 VGPRs` → `2 WGs/WGP = 32w/WGP`, `SPILL = 0`), 512-thread balanced `16B` coalesced loader, 6-`shfl_xor` in-wave butterfly `V4` transpose, and XOR-swizzled `Vt` (`0` bank conflicts on `ds_load_b128`).
  - Measured: **`22.77 ms/blk` (`54.40 TF/s` @ `2.64 GHz`)** — **`1.55×` faster than BF16 FA (`35.30 ms`)**, exceeding 100% of peak BF16 WMMA throughput end-to-end!

### 3. Text Encoder & NHWC Hybrid VAE (`src/qwen_te.hip`, `src/kernels_vae.hip`)
- **Qwen3-VL-8B INT8 ConvRot TE**: Single-pass `BM=80` + deterministic Split-K (`38.6 ms` @ `S=76`, reading `6.95 GB` weights once at `~220 GB/s`).
- **64-ch RGBA WanVAE BF16 NHWC Decoder**: Winograd `F(2×2, 3×3)` for `C >= 576`, exact algebraic 2×2 phase-decomposed `Up2x+Conv3x3` (`2.25×` FLOP cut), 1-pass `RMSNorm+SiLU`, and zero-copy `DupUp3D` → **`847 ms`** at `1824×1216` (**`19×` faster** than ComfyUI's `16.1 s`).
- **Deterministic Memory Lifecycle**: Explicit `free_all()` / RAII destructors on TE, DiT, and VAE plus live sysfs GTT/VRAM + `/proc/self/status` `VmHWM` telemetry (`[MEM]`), ensuring stages never overlap in GTT.

---

## Repository Layout

```text
├── Makefile                        # Selects Metal on Darwin and HIP on Linux
├── src/
│   ├── common.h                    # Vector types, BF16/RNE helpers, Wave32 reductions, GPU timer
│   ├── safetensors.h               # Zero-copy mmap SafeTensors reader + offline INT8/INT4 tile packers
│   ├── png_writer.h                # Standalone zlib RGBA PNG encoder
│   ├── kernels.h                   # Shared kernel launcher declarations
│   ├── metal/                      # Metal runtime, dispatch and compute shaders
│   ├── kernels_gemm_i8.hip         # Native INT8 WMMA GEMMs (Split-QKV, SwiGLU, GateResid, Split-K)
│   ├── kernels_gemm_i4.hip         # Native INT4 WMMA GEMMs (32KiB XOR LDS, g64/g128, SVDQuant r=32)
│   ├── kernels_fa_bf16.hip         # Head-Major BF16 FlashAttention-2 + TE GQA causal FA
│   ├── kernels_fa_i4.hip           # Native INT4 FlashAttention (Mode 1 A4W4-QK & Mode 2 A4W4-Full BN64)
│   ├── kernels_glue.hip            # Fused AdaLN+ConvRot+Quant, 3D RoPE, Euler step, TE glue
│   ├── kernels_vae.hip             # NHWC BF16 WMMA VAE (Winograd F(2x2,3x3), Exact 2x2 Up2x, Direct 3x3)
│   ├── qwen_te.hip                 # Qwen3-VL-8B INT8 ConvRot encoder driver
│   ├── qwen_dit.hip                # Qwen-Image-2.1 32-block DiT driver (Prefix KV Cache + INT8/INT4/FA-INT4)
│   ├── qwen_vae.hip                # WanVAE 64-ch RGBA decoder driver
│   └── main.hip                    # CLI entry point (generate / verify / trace / pmc + live [MEM] tracker)
├── tools/
│   ├── prepare_prompt.py           # CPU-only Qwen3-VL tokenizer + Gaussian noise & sigma preparer for custom prompts
│   ├── test_i4_kernels.hip         # Standalone GPU vs CPU FP32 unit tests for INT4 GEMM & SVDQuant kernels
│   ├── test_fa_i4.hip              # Standalone GPU vs CPU FP32 unit tests for INT4 FlashAttention Modes 1 & 2
│   ├── gptq_w4a4_ablation.py       # FP32 -> Hadamard-256 GPTQ/RTN/SVDQuant W4A4 quantizer & checkpoint exporter
│   ├── fa_quant_ablation.py        # FP32 FlashAttention quantization ablation (v1)
│   ├── fa_quant_ablation_v2.py     # H128 per-token V4 + s_v-folded Pu4 ablation (v2)
│   ├── eval_img_quality.py         # PSNR / SSIM / MAE evaluator against BF16 & W8A8 references
│   ├── calibrate_sim_from_pmc.py   # Closed-loop rocprofv3 PMC -> rdna35_pipeline_dram_sim.py calibrator
│   ├── baseline_profile_and_dump.py# ComfyUI reference dumper (tok_ids, noise, sigmas, parity tensors)
│   ├── export_ref_bin.py           # Reference tensor binary exporter
│   └── verify_parity.py            # Numerical parity checker (TE / DiT / VAE)
├── prof/
│   ├── pmc_groups.txt              # 3-pass rocprofv3 hardware counter config
│   ├── silicon_calibration.txt     # Initial gfx1151 calibration report
│   └── final_pmc_calibration.txt   # Closed-loop PMC calibration report
└── assets/                         # 912x608 visual comparison previews for README
```

---

## Build & Usage

### macOS with Apple silicon

Before benchmarking a Metal change, check the completed experiments for the closest measured variant, its result and the command to reproduce it. [Metal experiment register](docs/metal-performance.md)

Install the Xcode Command Line Tools and build from the repository root. The executable embeds its Metal shader source and compiles it through the system Metal framework on launch. The numerical tests run on the GPU and use generated inputs, so you can check the backend before downloading weights. Use `MTL_DEBUG_LAYER=1 make test-metal` to check Metal resource bindings as well.

```bash
make -j4
make test-metal
```

For an 8-step Turbo run, download the three checkpoints into the default macOS model directories with the Hugging Face CLI. They take about 16 GiB on disk. The Linux and macOS backends also accept explicit `--te-path`, `--dit-path` and `--vae-path` arguments. [Model files](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/main)

```bash
hf download Comfy-Org/Qwen-Image-2.1 --local-dir models \
  text_encoders/qwen3vl_8b_int8_convrot.safetensors \
  diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors \
  vae/qwen_image_2.1_vae_bf16.safetensors
```

If you have a prepared prompt directory, pass it directly to the executable. To prepare a new prompt, use a Python environment with `numpy`, `torch`, and `transformers`. The tokenizer uses three files from ComfyUI. [Tokenizer files](https://github.com/Comfy-Org/ComfyUI/tree/master/comfy/text_encoders/qwen25_tokenizer)

```bash
mkdir -p build/tokenizer
for f in vocab.json merges.txt tokenizer_config.json; do
  curl -fsSL "https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/text_encoders/qwen25_tokenizer/$f" \
    -o "build/tokenizer/$f"
done
python3 tools/prepare_prompt.py --tokenizer build/tokenizer \
  --prompt "A studio photograph of a single bright red apple with a green leaf on a plain white background." \
  --seed 42 --width 768 --height 768 --out-dir build/apple-768

./build/qwen_image_native --mode generate --ref-dir build/apple-768 \
  --width 768 --height 768 --out-png apple.png --json-out metrics.json
```

The default uses W8A8 projections and BF16 attention. On macOS 26.4 or later, a build with the macOS 26 SDK can use Metal 4 INT8 matrix multiplication. This path uploads row-major checkpoint weights directly and scales the INT32 dot products in the same kernel. The startup line reports the selected W8A8 kernel. GPUs without the tensor pipeline use SIMD-group matrix tiles. On Apple GPU family 9 or later with macOS 15 or later and a matching SDK, image tokens use MPSGraph scaled dot-product attention on the existing Metal buffers.

On M5 Max, `--mode generate` automatically uses MPSGraph for all five VAE upsampling stages and the wide W8A8 MLP down projection when each pipeline is available. The startup line and metrics JSON report both settings. To reproduce the earlier generation path, pass `--vae-mps-stage none --no-dit-wide-down`. Verification and trace runs use the original defaults. Other Metal devices can select either optimization explicitly.

For an opt-in M5 Max W8A8 experiment, add `--metal-latency-trial` to `--mode generate` with BF16 attention. Leave `--dit-mlp-row-quant` off. This option changes large weight uploads, CPU timestep modulation, image row quantization and native VAE matrix operations. On supported devices, widths divisible by 32 also use a [specialized RGBA output convolution](docs/metal-performance.md#experiment-18--vae-output-convolution). Before that addition, four pairs of fresh 1824×1216 Tokyo runs averaged 28.715 s with the defaults and 24.375 s with the trial. All eight PNGs matched byte for byte. [Measurements and reproduction](docs/metal-performance.md#experiment-7--single-image-latency)

To test [paired gate/up and fused DiT QKV](docs/metal-performance.md#experiment-19--fused-dit-generation) on the same M5 Max configuration, add `--dit-fused` alongside `--metal-latency-trial` in `qwen_image_native` or `qwen_image_native_metallib`. The option keeps all image rows and all eight scheduled DiT evaluations. Four fresh Tokyo pairs averaged 31.43 s with the latency trial alone and 30.77 s with fusion. All eight PNGs matched byte for byte, with considerable timing variation between runs. The Metal generation JSON records `dit_fused` and the `dit_step_ms` array in sampler order.

Metal `generate` runs the text encoder, eight scheduled DiT steps for this example, and one VAE decode. For warmed benchmarks, add `--warmup` to run an extra text encode, DiT step and VAE decode before their respective timers. The metrics JSON records the warmup setting.

The initial W8A8 comparison on an M5 Max running macOS 26.7.3 predates the VAE and wide-down optimizations. Two runs of the 768×768 apple example used the same prompt, noise, checkpoints and eight-step schedule for each version. Compute measures the text encoder, DiT and VAE. Process time measures startup through PNG output and includes checkpoint loading and any warmup.

| 768×768 W8A8 | Previous default (`6fe0ada`, with warmup) | Initial W8A8 optimization (`da1ab2d`) |
| --- | ---: | ---: |
| Eight DiT steps | 49.03–61.05 s | 3.97–3.99 s |
| VAE decode | 9.98–11.99 s | 9.73–9.85 s |
| Total compute | 59.14–73.15 s | 13.86–13.96 s |
| Process time | 96.60–102.80 s | 16.04–16.33 s |

A separate optimized run with `--warmup` took 14.66 s of compute and 27.80 s of process time. All three optimized runs produced identical PNGs. Against the previous Metal output, RGB PSNR was 44.90 dB and mean absolute error was 0.38 on the 0–255 scale. Peak sampled Metal allocation was 7.20 GiB.

The 1824×1216 Tokyo example (seed 42, eight steps) took 72.73 s of compute and 75.84 s from startup through PNG output. Its VAE decode accounted for 48.23 s. The warmed run took 72.85 s of compute and produced the same PNG. The previous Metal run recorded 565.31 s of compute. Full-resolution RGB PSNR between the two outputs was 29.29 dB. Against the repository's AMD W8A8 JPEG preview, after Lanczos resizing to 912×608, the previous and optimized Metal outputs measured 26.22 dB and 24.86 dB respectively.

Metal also supports the repository's H256 W4A4 checkpoints with group sizes 64, 128 or 256, per-projection `--i4-mask`, optional rank-32 SVDQuant, and `--fa-i4 1` or `2`. For all four W4A4 projections, pass `--i4-path PATH --i4-mask 15`. With a partial mask or skipped blocks, also supply the matching INT8 DiT checkpoint.

For 1824×1216 single-image latency on M5 Max, use W8A8 MLP projections. Switching gate/up or down to W4A4-g128 saved DiT memory but increased generation time across three seeds. [Mixed-precision timings, allocations and image comparisons](docs/metal-performance.md#experiment-4--mixed-int4int8-mlp-projections)

Metal supports `generate`, `verify`, `te`, and `trace`. For a numerical comparison, run `--mode verify --ref-dir DIR --out-dir DIR` with a matching ComfyUI reference export and image dimensions. Then run `python3 tools/verify_parity.py --bundle PATH/TO/ref_bundle.pt --nat-dir DIR` on the resulting dumps. The AMD-specific `pmc` mode and `--fa-variant` tuning options require HIP.

#### Kyoto fox woman in the rain

![A semi-realistic anime portrait of a purple fox woman in a plum kimono holding a wagasa on a rain-soaked street in Kyoto's Gion district](assets/kyoto_fox_wagasa.jpg)

Qwen-Image-2.1-Turbo on M5 Max with W8A8 DiT projections, BF16 attention, 1824×1216, eight steps and seed 42.

```bash
python3 tools/prepare_prompt.py --tokenizer build/tokenizer \
  --prompt "A cinematic still from a semi-realistic hand-painted Japanese animated feature film. In a narrow Kyoto Gion alley at midnight in heavy rain, an adult fox woman has subtly stylized anime eyes, softly painted facial features and natural adult proportions, with long lavender hair, pointed violet fox ears and a single fluffy violet tail. She wears a deep plum silk kimono with silver wisteria embroidery and a pale gold obi, holding a dark violet wagasa oil-paper umbrella. Delicate drawn contours, layered painterly shading, fine silk weave and softly lit fur. Warm amber lanterns and faint violet neon reflect across wet stone between wooden machiya houses, with atmospheric depth, softly blurred distant lights and subtle 35mm film grain." \
  --seed 42 --width 1824 --height 1216 --out-dir build/kyoto-fox-wagasa-semi-realistic

./build/qwen_image_native --mode generate --ref-dir build/kyoto-fox-wagasa-semi-realistic \
  --width 1824 --height 1216 --steps 8 --vae-mps-stage all --dit-wide-down \
  --out-png build/kyoto-fox-wagasa-semi-realistic.png
```

#### VAE convolution experiment

Use `--vae-mps-stage up2` to select only that decoder stage for MPSGraph 3×3 convolutions. The selector accepts `none` for native convolutions, `up0` through `up4` for a single stage, or `all` for all five stages. MPSGraph requires Apple GPU family 9 or later and macOS 15 or later with a matching SDK. The graphs bind the existing NHWC buffers, take the checkpoint's BF16 weights in OIHW order, and accumulate bias and any residual in FP32 before rounding to BF16. The 2× upsampling convolution repeats each input pixel before applying zero padding.

For an A/B comparison, run the same prepared prompt directory with `--vae-mps-stage none` and `--vae-mps-stage all`. Use `--no-dit-wide-down` in both runs to reproduce the convolution experiment below. Measure startup through PNG output with `/usr/bin/time -p`. Use `--profile-vae` in a separate run to synchronize the GPU at each stage boundary. The `mid` measurement includes the input projection and `up4` includes the RGBA output head.

The separate `--vae-mid-attention native|sdpa|tiled` switch controls bottleneck attention. The default is `native`. Select `sdpa` for fused MPSGraph attention on Apple GPU family 9+ with macOS 15+, or `tiled` for query stripes on the Metal 4 tensor pipeline. Both alternatives reduce the score workspace and can change the PNG slightly. [Decode timings, memory and image comparisons](docs/metal-performance.md#experiment-2--vae-bottleneck-attention)

Replaying the same denoised 1824×1216 Tokyo latent on an M5 Max gave the following first-decode times. Each column starts a new process. The timer covers graph creation on first use.

| Decoder stage | Native Metal | MPSGraph in `up2` | MPSGraph in all five stages |
| --- | ---: | ---: | ---: |
| mid | 1.38 s | 1.37 s | 1.39 s |
| up0 | 2.11 s | 2.10 s | 0.12 s |
| up1 | 8.19 s | 8.24 s | 0.37 s |
| up2 | 9.45 s | 0.63 s | 0.63 s |
| up3 | 9.40 s | 9.50 s | 0.67 s |
| up4 | 6.28 s | 6.53 s | 0.67 s |
| **VAE decode** | **36.81 s** | **28.37 s** | **3.86 s** |

On the native path, Metal's GPU start and end timestamps accounted for 9.41 s of the 9.45 s spent in `up2`, across 24 command buffers. Replacing just that stage saved 8.44 s per decode.

Full eight-step W8A8 runs on the same M5 Max (macOS 26.7.3) used seed 42, two fresh processes per configuration, and neither model warmup nor stage profiling. Each resolution used the same input files across runs. Speedup is the ratio of mean process times, including checkpoint loading and writing the RGBA PNG. The OS file cache was shared across runs.

| Resolution | Native process | All five stages with MPSGraph | Speedup | Native VAE → MPSGraph VAE |
| --- | ---: | ---: | ---: | ---: |
| 768×768 | 16.79–19.90 s | 7.22–7.29 s | 2.53× | 10.52–11.09 s → 0.99–1.00 s |
| 1824×1216 | 76.73–80.19 s | 28.88–38.10 s | 2.34× | 49.08–49.62 s → 4.33–6.04 s |

At 1824×1216, the eight DiT steps took 22.29 s and 29.81 s in the two MPSGraph VAE runs. Peak sampled Metal allocation increased from 7.31 to 10.35 GiB. At 768×768 it was 7.20 GiB in both configurations. Against each native PNG, full-resolution RGB PSNR was 61.97 dB at 768×768 and 62.30 dB at 1824×1216. Mean absolute RGB error was 0.041 and 0.038 respectively on the 0–255 scale. The largest alpha difference was one level in both images. Each configuration reproduced its own PNG byte for byte.

#### DiT operator and command-buffer experiments

On M5 Max, the all-GPU INT8 path was faster than offloading any of the four image-block projections to ANE. The dedicated benchmark measures a complete block with shared IOSurfaces and GPU attention. [ANE hardware trace, timing and image quality](docs/metal-performance.md#experiment-6--ane-projections-with-gpu-attention)

To generate several images at the same resolution on Metal, append `--next-image INPUT_DIR OUTPUT.png` for each additional request. The CLI retains the text encoder, DiT, VAE and reusable graphs between images. Each input directory supplies its own prompt, noise and schedule. Add `--unload-between-images` to release each model after its stage and reduce resident memory. The optional target `make build/qwen_image_native_metallib` embeds the precompiled Metal 4 tensor kernels. [Startup and repeat-generation measurements](docs/metal-performance.md#experiment-5--startup-and-repeat-generation)

For Metal `--mode generate`, add `--profile-dit ops` or `--profile-dit batches` to an existing generation command. The profiler measures the second denoising step, or the first step for a one-step run. Use at least two steps to measure with the prefix KV cache filled. Operator mode synchronizes each dispatch and reports the median GPU time for each operator. Batch mode preserves the usual submission cadence and measures the interval from the first underlying Metal command buffer's GPU start to the last buffer's GPU end in each batch. It reports the gaps between consecutive batches separately. Use a fresh run with profiling disabled for end-to-end timings.

The wide W8A8 MLP down projection uses a 64×128 output tile for sequences longer than 512 tokens. The GPU processes up to eight adjacent token tiles for each group of output channels. This reuses checkpoint weights in their existing layout. The kernel requires the Metal 4 INT8 pipeline and 32 KiB of threadgroup memory. To reproduce the A/B, use the same prompt directory, eight-step schedule and `--vae-mps-stage all` for both runs. Select `--no-dit-wide-down` for the original projection and `--dit-wide-down` for the wide one.

Add `--dit-mlp-row-quant` to select the 512-thread BF16-to-INT8 row quantizer between SwiGLU and the down projection in W8A8 image MLPs. It uses one scale across all 12,288 channels of each token. The option requires a Metal pipeline that supports 512 threads per group. [MLP timings, output checks and eight-step comparisons](docs/metal-performance.md#experiment-3--swiglu-to-mlp-down)

On an M5 Max at 1824×1216 (8,664 image tokens and 62 prefix tokens), one instrumented W8A8 run measured 27.03 ms for attention, 20.56 ms for MLP gate/up, 12.12 ms for MLP down, 9.63 ms for QKV and 3.51 ms for attention output per image block (medians over 32 blocks). The 128 activation quantization dispatches had a median of 0.90 ms. A separate run with normal batching measured 35.80 ms between 25 GPU batches over one step. Two trials that split attention into 2,048- or 4,096-query chunks or groups of eight heads took 33.84–35.46 ms per block against 29.99–30.34 ms for the original MPSGraph attention in the same trials. Deferring waits across DiT batches gave mean process times of 30.36 s versus 29.76 s for synchronous submission, with two runs each.

In the tile sweep, 32×64 and 64×32 were slower than 64×64 on all four image projections. The 12,288-to-4,096 MLP down projection benefited from wider output tiles. A 64×128 cooperative-tensor register output also improved MLP down over the original 64×64 tile, but slowed QKV and gate/up in both trials. In a separate weight-layout sweep, the checkpoint-layout 64×128 kernel took 10.51–10.67 ms on MLP down, ahead of all tested transposed layouts. On identical inputs from eight evenly spaced blocks of the second denoising step, four alternating dispatches per kernel and block gave median-of-block-medians of 12.48 ms for the original kernel and 10.06 ms for the wide kernel. The wide kernel was faster in each block, and every BF16 output matched byte for byte.

Ten unprofiled runs interleaved five fresh processes per setting using the Tokyo prompt, seed 42, eight steps, and MPSGraph VAE. Both settings used the same executable and shared OS file cache. Every PNG matched the prior VAE experiment byte for byte.

| M5 Max, 1824×1216 | Original 64×64 | Wide MLP down |
| --- | ---: | ---: |
| Process time, mean | 32.78 s | 31.22 s |
| Process time, median | 34.10 s | 31.82 s |
| Process time, range | 28.67–34.80 s | 28.65–33.31 s |
| Eight DiT steps, mean | 25.95 s | 24.42 s |
| Runs below 30 s | 1 of 5 | 1 of 5 |
| Peak sampled Metal allocation | 10.35 GiB | 10.35 GiB |

A second experiment interleaved three fresh processes each for the original, wide down, and wide down plus a paired gate/up kernel. The prototype interleaved 32 gate and 32 up weight rows at load time and used one 64-column matrix product per tile. Reusing the original SwiGLU epilogue preserved BF16 rounding. In a separate operator comparison, the median over eight block medians fell from 35.99 to 31.91 ms. Each block used four alternating measurements per kernel on identical inputs, with all BF16 elements checked.

| M5 Max, 1824×1216, three runs each | Original | Wide down | Wide down + paired gate/up |
| --- | ---: | ---: | ---: |
| Process time, mean | 35.28 s | 34.72 s | 35.19 s |
| Process time, median | 34.85 s | 32.53 s | 32.41 s |
| Eight DiT steps, mean | 28.21 s | 26.07 s | 26.13 s |

All nine Tokyo PNGs matched the reference byte for byte. The combined prototype also matched the 768×768 apple reference. Pairing gate/up gave no consistent end-to-end gain over wide down, so only the wide down switch is included.

### Linux with AMD RDNA 3.5

- AMD RDNA 3.5 GPU (`gfx1151`, e.g., Ryzen AI MAX+ 395 / Radeon 8060S Strix Halo)
- ROCm 7.x (`ROCM_PATH` defaults to `/opt/rocm-7.14.0` in `Makefile`; override via `make ROCM_PATH=/opt/rocm`)
- `zlib` (`-lz`)

### Build Engine & Run Standalone Kernel Unit Tests

```bash
# Build native engine (all 98 device kernels compile with SPILL=0)
make -j4

# Build & run standalone INT4 FlashAttention unit test vs exact CPU FP32 reference
hipcc -O3 --offload-arch=gfx1151 -std=c++17 -ffast-math -c tools/test_fa_i4.hip -o build/test_fa_i4.o
hipcc --offload-arch=gfx1151 build/test_fa_i4.o build/kernels_fa_i4.o build/kernels_fa_bf16.o -o build/test_fa_i4
./build/test_fa_i4
```

### Generate `1824×1216` 8-Step Turbo Image

```bash
SIGMAS="1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"

# 1. Fastest — 100% ALL-INT4 DiT (20.77 s E2E, 24.19 dB / SSIM 0.9021 vs BF16)
./build/qwen_image_native \
  --mode generate --width 1824 --height 1216 --sigmas "$SIGMAS" \
  --te-path /path/to/qwen3vl_8b_int8_convrot.safetensors \
  --vae-path /path/to/qwen_image_2.1_vae_bf16.safetensors \
  --i4-path /path/to/w4a4_h256_gptq_g128.safetensors \
  --i4-mask 15 --fa-i4 2 \
  --ref-dir ./ref_dump_1824x1216 \
  --out-png out_all_int4.png --json-out metrics.json

# 2. Highest-fidelity W4A4 + INT4 FA (23.28 s E2E, GPTQ-g64 weights + A4W4-Full FA)
./build/qwen_image_native \
  --mode generate --width 1824 --height 1216 --sigmas "$SIGMAS" \
  --i4-path /path/to/w4a4_h256_gptq_g64.safetensors \
  --i4-mask 15 --fa-i4 2 \
  --out-png out_g64_fai4.png

# 3. Near-lossless W8A8 + A4W4-QK FlashAttention (30.95 s E2E, 25.37 dB / SSIM 0.9390)
./build/qwen_image_native \
  --mode generate --width 1824 --height 1216 --sigmas "$SIGMAS" \
  --dit-path /path/to/qwen_image_2.1_turbo_int8_convrot.safetensors \
  --i4-mask 0 --fa-i4 1 \
  --out-png out_w8a8_fai4qk.png
```

### Hardware PMC Profiling

```bash
rocprofv3 -i prof/pmc_groups.txt -d /tmp/pmc_out -o pmc -- \
  ./build/qwen_image_native --mode pmc --width 1824 --height 1216 \
  --i4-path /path/to/w4a4_h256_gptq_g128.safetensors --i4-mask 15 --fa-i4 2
```

---

## License

[MIT](LICENSE)
