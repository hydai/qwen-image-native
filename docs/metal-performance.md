# Metal image-generation experiments

This is the experiment register for the eight-step Qwen-Image-2.1-Turbo CLI. For single-image latency, time a fresh process from launch through PNG output. Use 1824×1216, the Tokyo prompt, seed 42, the W8A8 checkpoints, BF16 attention, and `--vae-mps-stage all --dit-wide-down` as the control. Interleave runs on the same GPU, record its model, compare outputs and report process and DiT times separately. Record operator profiles in separate runs.

At commit `124df27`, the M5 Max control averaged 31.22 s in five fresh processes. The second DiT step had 8,664 image tokens and 62 prefix tokens. The comparable M4 baseline is open. Earlier trials cover MPSGraph VAE convolutions, projection tiles, MPSGraph query/head splitting, deferred command-buffer waits and paired gate/up. [Earlier measurements](../README.md#dit-operator-and-command-buffer-experiments)

| ID | Candidate and status | Next comparison |
| --- | --- | --- |
| 1 | Full-sequence DiT attention · measured, retain MPSGraph token-major | Compare MPSGraph's token-major output with head-major output consumed directly by ConvRot. Then compare a multi-query Metal kernel that streams K/V tiles with the full-length MPSGraph operator. Check attention output, quantization, and complete generation. |
| 2 | VAE bottleneck attention · measured, SDPA and query stripes opt-in | Both alternatives reduced fixed-latent decode time and peak Metal allocations on M5 Max. Keep native for reference-identical output. A matched M4 measurement is open. |
| 3 | SwiGLU to MLP down · open | Reduce intermediate BF16 writes and reads between SwiGLU and ConvRot/INT8 quantization. Preserve row scales and BF16 rounding. Compare the entire MLP on identical inputs before testing generation. |
| 4 | Mixed INT4/INT8 · existing code, target benchmark open | At 1824×1216, keep BF16 attention fixed and change one MLP projection mask at a time. Compare process time, allocation, and quality across seeds against W8A8. The earlier full-INT4 Metal generation was at 768×768. |
| 5 | Startup and repeat generation · open | Measure a precompiled Metal library on the first image. Separately measure model and graph reuse for the second and subsequent images, including resident memory. |
| 6 | ANE projections with GPU attention · open | Time one real DiT block sharing IOSurface buffers across ANE and GPU, including layout conversion, synchronization and load costs. Compare against the all-GPU block before implementing the full model. |

The ANE reference reports 39 s on an M4 mini at 1088×720 with a 4-bit model. Match the checkpoint, inputs, resolution, and timing boundary for a direct hardware comparison. [Qwen-Image ANE](https://github.com/AyaSakura-comp/qwen-image-ane#readme) · [maderix/ANE](https://github.com/maderix/ANE#readme)

## Experiment 1 · full-sequence DiT attention

The benchmark runs after Q/K normalization and RoPE, using the model's actual head-major BF16 Q/K/V, including the text prefix. Replay samples blocks 0 and 16 of the second step. The GPU timer covers attention and the following ConvRot/INT8 quantization in a single batch. Each candidate gets one untimed warm-up per block and rotates through each position in the timed order. The benchmark checks every BF16 element in token order, every INT8 result and all row scales against the full-length MPSGraph control.

Build the dedicated experimental executable on macOS with the Metal 4 tensor pipeline. Use the same model path overrides as for normal generation if the checkpoints are outside this checkout.

```sh
make -j4 build/bench_dit_attention
./build/bench_dit_attention --mode generate --ref-dir build/tokyo-1824 \
  --width 1824 --height 1216 --steps 2 --vae-mps-stage all --dit-wide-down \
  --attention-experiment replay
```

For a fresh-process run, set `--steps 8`, add `--out-png` and `--json-out` paths, and measure with `/usr/bin/time -p`. Select `mps_token` for the control, `mps_head` for head-major output, or a tiled kernel name from the results. The selected variant applies to image blocks. Prefix attention keeps its original causal computation.

### MPSGraph output layout

On the M5 Max (macOS 26.7.3), the initial layout A/B interleaved four fresh eight-step processes per setting. Each row gives the process time in seconds, including checkpoint load and PNG writing. The control and candidate shared the same binary and OS file cache.

| Pair | Run order | Token-major | Head-major |
| --- | --- | ---: | ---: |
| 1 | control first | 28.33 | 31.91 |
| 2 | candidate first | 41.88 | 37.55 |
| 3 | candidate first | 38.94 | 40.48 |
| 4 | control first | 38.87 | 37.95 |
| Mean | | 37.01 | 36.97 |

The eight DiT steps averaged 29.64 s and 29.55 s respectively. Head-major won two pairs and lost two. All eight Tokyo PNGs matched the existing W8A8 reference byte for byte. Both layouts also reproduced the 768×768 apple reference.

### K/V tile sweep

The Metal 4 candidates compute Q×Kᵀ with tensor matrix multiplication, update online softmax over all keys, and multiply each probability tile by V. The first three retain FP32 scores and round probabilities to BF16 for P×V. The striped versions also store the score tile in BF16 and split P×V along the output channels to fit threadgroup memory.

| Attention + ConvRot, GPU ms | Block 0 | Block 16 |
| --- | ---: | ---: |
| MPSGraph token-major | 36.30 | 35.92 |
| MPSGraph head-major | 38.25 | 36.84 |
| `tiled_sdpa_16x64` | 130.15 | 129.73 |
| `tiled_sdpa_32x64` | 115.67 | 112.55 |
| `tiled_sdpa_32x128` | 78.31 | 85.01 |
| `tiled_stripe_64x64` | 130.90 | 140.22 |
| `tiled_stripe_64x128` | 105.77 | 112.03 |
| `tiled_stripe_128x64` | 138.98 | 145.93 |

These are medians over eight rotated runs per variant per block. Head-major reproduced all 35,487,744 BF16 attention values, all quantized INT8 values, and every scale in each block. All six tiled variants had relative L2 error below 1% on both attention outputs. The fastest tiled candidate, 32×128, had relative L2 errors of 0.133% and 0.147%. An earlier register-accumulation prototype produced large numerical errors and was excluded from the sweep and generation results.

Two additional eight-step pairs tested the fastest custom tile in the final benchmark binary. The first pair ran the tile first, the second the control first.

| M5 Max, 1824×1216 | MPSGraph token-major | Custom 32×128 |
| --- | ---: | ---: |
| Process times | 36.72, 37.40 s | 52.70, 52.22 s |
| Mean process time | 37.06 s | 52.46 s |
| Mean eight-step DiT | 29.53 s | 44.72 s |

The custom kernel added 15.40 s per image on average. Against the control PNG, full-resolution RGB PSNR was 28.09 dB and mean absolute RGB error was 2.41 levels on a 0–255 scale. Alpha PSNR was 71.89 dB. Each setting reproduced its own PNG exactly. The generation default remains the full-length MPSGraph path with token-major output.

## Experiment 2 · VAE bottleneck attention

The 1824×1216 decoder attends over 8,664 spatial positions with a single 1,152-channel head. The native path materializes 143.17 MiB of BF16 scores, applies row softmax in place, then multiplies by V. The MPSGraph scaled dot-product attention (SDPA) path binds the same Q, K, V and output buffers directly. It omits the explicit score allocation. Graph compilation on first use is included in first-decode timings.

### M5 Max measurements

The first comparison used the same Tokyo latent (SHA-256 prefix `829e899683367f14`), BF16 VAE and all five MPSGraph upsampling stages on macOS 26.7.3. A synchronized operator profile measured 345.83 ms for native attention in a 1,364.94 ms mid stage (25.3%). SDPA took 136.82 ms on its first call and 18.45 ms on its second. Native attention took 343.82 ms on its second call.

In four interleaved pairs of fresh replay processes, native decode averaged 3.796 s and SDPA averaged 3.460 s, saving 0.336 s (8.8%). SDPA won all four pairs. After VAE preparation, Metal allocations decreased from 5,951,455,232 to 5,801,312,256 bytes.

Eight-step generation used the register's W8A8 Tokyo control. Each process started without warm-up. Wall time includes checkpoint load and PNG output. VAE and DiT columns show the mean time spent in those stages.

| Attention | Process time, pairs 1–4 (s) | Mean process (s) | Mean VAE (s) | Mean DiT (s) | Max Metal at stage boundaries (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Native | 25.64, 38.16, 37.68, 41.08 | 35.64 | 5.159 | 28.293 | 10.354 |
| SDPA | 29.84, 33.45, 36.07, 41.16 | 35.13 | 4.839 | 28.154 | 10.222 |

Pairs 1 and 4 ran native first. SDPA won two of the four whole-process comparisons. The mean difference of 0.51 s sits within the observed variation, including changes in the preceding DiT stage. Both modes reached 14.245 GiB peak process RSS in these runs.

### Query stripes with Metal 4 tensor matmul

The `tiled` variant processes up to 256 queries at once. Each stripe attends over every key. It stores 4.23 MiB of scores at 1824×1216, rounds scaled scores to BF16, uses the native softmax and rounds probabilities to BF16 before multiplying by V. The Metal 4 matrix multiply can accumulate in a different order from the native SIMD-group kernel. A separate two-decode profile measured 16.19 ms on first use and 24.40 ms on reuse for this attention path.

A second replay series rotated all three modes through each position over three rounds. Every decode started a fresh process with the same Tokyo latent. Decode times varied between series, so compare within each series. Peak allocations come from one separate replay per mode with 1 ms polling.

| Mode | First-decode times (s) | Mean decode (s) | Peak sampled Metal (GiB) | Peak saving vs. native (MiB) |
| --- | --- | ---: | ---: | ---: |
| Native | 5.673, 5.699, 5.826 | 5.733 | 10.371 | — |
| SDPA | 4.959, 4.768, 4.928 | 4.885 | 10.239 | 135.2 |
| Tiled | 4.789, 5.676, 4.809 | 5.091 | 10.236 | 139.0 |

A second eight-step generation series used one executable for all three modes and rotated their order across rounds. The order was native/tiled/SDPA, SDPA/native/tiled, then tiled/SDPA/native.

| Mode | Process time, rounds 1–3 (s) | Mean process (s) | Mean VAE (s) | Mean DiT (s) |
| --- | --- | ---: | ---: | ---: |
| Native | 36.80, 39.70, 38.94 | 38.48 | 5.270 | 30.967 |
| SDPA | 40.14, 36.93, 38.66 | 38.58 | 5.215 | 30.653 |
| Tiled | 37.03, 35.90, 36.22 | 36.38 | 5.143 | 28.974 |

Tiled averaged 2.10 s less wall time than native in this series. The DiT stage preceding the VAE was already 1.99 s faster in those runs. The measured VAE difference was 0.127 s for tiled and 0.055 s for SDPA. The fixed-latent tests isolate the decoder speedup for both modes. Variation in the DiT stage accounts for most of the observed whole-process difference.

### RGBA output

Each native replay reproduced the existing W8A8 PNG byte for byte. All seven Tokyo replays per mode for native and SDPA, and all three for tiled, produced identical FP32 outputs across repetitions of the same mode. Both alternatives produced small pixel differences against native. The table compares decoded PNG samples with native. MAE and maximum error use 8-bit channel levels. The final column compares RGB values in the FP32 RGBA output before PNG quantization, with a unit peak for PSNR.

| Image | Mode | RGB PSNR (dB) | RGB MAE | Max RGB error | Alpha PSNR (dB) | Max alpha error | FP32 RGB PSNR (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokyo 1824×1216 | SDPA | 61.53 | 0.045 | 9 | 84.42 | 1 | 64.83 |
| Tokyo 1824×1216 | Tiled | 61.94 | 0.041 | 12 | 84.70 | 1 | 65.33 |
| Apple 768×768 | SDPA | 61.30 | 0.048 | 5 | 81.04 | 1 | 64.80 |
| Apple 768×768 | Tiled | 61.68 | 0.044 | 3 | 81.02 | 1 | 65.26 |

Every eight-step PNG matched its mode's replay on both inputs. All three full-resolution replays also reproduced their FP32 and PNG outputs under Metal API Validation. The single-head GPU tests check a single token and an odd 259-token sequence against a CPU reference. Native remains the default for reference-identical output. Select `sdpa` or `tiled` to trade small output differences for lower decoder latency and memory use on the tested M5 Max. The next untested item is experiment 3, SwiGLU and the MLP down projection.

### Reproduce the decoder comparison

Build the replay driver on macOS. It reads a flat FP32 NCHW latent with 64 channels at 1/16 the output height and width and uses MPSGraph in all five upsampling stages. For a ComfyUI reference bundle, export the latent with `tools/export_ref_bin.py` and select `unscaled`. For a denoised latent captured before the native decoder applies its channel means and standard deviations, select `normalized`. Use the same file for every mode. The driver writes the decoded RGBA channels as both FP32 and an 8-bit PNG.

```sh
make -j4 build/bench_vae_attention
for mode in native sdpa tiled; do
  ./build/bench_vae_attention 1824 1216 models/vae/qwen_image_2.1_vae_bf16.safetensors \
    ref_dump_1824x1216/final_latent.bin unscaled "$mode" time 1 "build/vae-$mode"
done
```

Use `profile 2` to see the first and second attention calls in one process. The `mid` timer includes the nested `mid.attention` measurement. Use `memory 1` in a separate process to sample `MTLDevice.currentAllocatedSize` at 1 ms intervals during decode. Shorter-lived allocations can fall between samples.

For an eight-step Tokyo run, prepare the same prompt, noise and sigma schedule as in the register. Change the attention selector and output filenames between runs. Add checkpoint path overrides if needed.

```sh
/usr/bin/time -p ./build/qwen_image_native --mode generate --ref-dir build/tokyo-1824 \
  --width 1824 --height 1216 --steps 8 --dit-wide-down --vae-mps-stage all \
  --vae-mid-attention sdpa --out-png build/tokyo-sdpa.png --json-out build/tokyo-sdpa.json
```
