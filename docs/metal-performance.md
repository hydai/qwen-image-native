# Metal image-generation experiments

This is the experiment register for the eight-step Qwen-Image-2.1-Turbo CLI. For single-image latency, time a fresh process from launch through PNG output. Use 1824×1216, the Tokyo prompt, seed 42, the W8A8 checkpoints, BF16 attention, and `--vae-mps-stage all --dit-wide-down` as the control. Interleave runs on the same GPU, record its model, compare outputs and report process and DiT times separately. Record operator profiles in separate runs.

On M5 Max, ordinary generation selects both control settings automatically when supported. Check `vae_mps_up_mask` (31 for all five stages) and `dit_wide_down` (true for the wide projection) in the metrics JSON. Use `--vae-mps-stage none` or `--no-dit-wide-down` to isolate either change in future comparisons.

All experiments below have M5 Max measurements. A matched M4 run is still open. Before starting a related trial, find the closest row and identify what changes in the hardware, kernel, layout, precision or workload. Add the new observation to that experiment with its control, timing boundary and output comparison. Give a distinct hypothesis a new ID.

| ID | Measured variants | M5 Max result and decision |
| --- | --- | --- |
| [1 · DiT attention](#experiment-1--full-sequence-dit-attention) | MPSGraph token-major and head-major output, six custom streaming K/V tiles | The two layouts averaged 37.01 and 36.97 s per image. The fastest custom tile added 15.40 s in its paired comparison. Keep token-major MPSGraph. |
| [2 · VAE bottleneck attention](#experiment-2--vae-bottleneck-attention) | Native scores, MPSGraph SDPA, Metal query stripes | Both alternatives reduced fixed-latent decode time and peak allocation, with small pixel changes. Keep native for reference-identical output. SDPA and stripes are opt-in. |
| [3 · SwiGLU and MLP down](#experiment-3--swiglu-to-mlp-down) | Row quantization at 256, 512 and 1,024 threads, striped execution, direct fusion | The 512-thread quantizer saved 0.98 ms per sampled block (2.1%) and preserved the PNG. It is opt-in. Balanced stripes reduced scratch to 69 MiB. Direct fusion was slower and changed BF16 results. |
| [4 · DiT projection precision](#experiment-4--mixed-int4int8-mlp-projections) | W4A4 gate/up only and down only across three seeds, [all four W4A4 projections on Tokyo seed 42](#all-four-w4a4-projections-on-the-tokyo-control), and [packed INT4 TensorOps replay and generation](#packed-int4-weights-with-metal-tensorops). | Full W4A4 projections took 206.06 s versus 36.94 s. TensorOps sped up the matched W4A4 down replay by 3.30×. The fastest W4A8 down variant averaged 44.78 s in generation versus 36.53 s for W8A8 in the same session. Keep W8A8 for latency. |
| [5 · Startup and repeated generation](#experiment-5--startup-and-repeat-generation) | Source vs. precompiled Metal library, fresh process, stage unloading, resident models and graphs | Precompilation won two of four process-time pairs. Residency avoided model setup, held about 24.8 GiB of Metal allocations and overlapped fresh-process timings. Keep residency opt-in. |
| [6 · ANE projections](#experiment-6--ane-projections-with-gpu-attention) | Individual and combined W8A8 projections, plus [g128 W4A4 down with packed, expanded and split weights](#w4a4-down-projection-on-ane) | All four W8A8 projections on ANE took 263–275 ms per block versus 68–78 ms on GPU. The split g128 model ran on ANE and took 381.64 ms per block versus 196.79 ms on GPU. Keep the all-GPU block. |
| [7 · Single-image latency](#experiment-7--single-image-latency) | Parallel uploads and modulation, SIMD H256 quantization and tiled native VAE operations | The trial saved 4.34 s per image on average across four pairs with identical Tokyo PNGs. Keep it opt-in pending wider validation. |
| [8 · DiT throughput](#experiment-8--dit-throughput) | Repeated tiles, live INT8 products, real projections, BF16 SDPA and full blocks | Four live raw products alone took 32.67–34.91 ms per block. The 10 s target allows at most 25.32 ms per block at the measured non-DiT cost. |
| [9 · Exact reuse](#experiment-9--exact-reuse) | Full INT8 image rows at matching positions and layers across adjacent steps | Zero identical rows in 7,762,944 comparisons. Skip a previous-step row cache for this workload. |
| [10 · Projection tiles](#experiment-10--projection-tiles) | Fixed epilogues and direct traversal at 64×64, 64×128 and 128×64 | 64×64 gate/up saved 0.76 s on average across four pairs. Two wins, one tie and one regression. Keep this in the benchmark. |
| [11 · Paired gate/up](#experiment-11--paired-gateup) | Adjacent 64-channel panels, 32-block replay and coalesced weight upload | The grouped 64×128 paired tile reduced median matched gate time by 14.94% and matched block time by 3.63%. |
| [12 · Attention layouts and QKV fusion](#experiment-12--attention-layouts-and-qkv-fusion) | Full-length BF16 SDPA and fused W8A8 projection, RMSNorm and RoPE | Grouped QKV fusion saved 9.62–10.27% in matched operator trials. The eight matched steps saved 3.23% with fusion and 0.10% with the best repeatable SDPA layout. |
| [13 · INT8 projection stores](#experiment-13--int8-projection-stores) | Cooperative register output, tile order, SIMD groups and adjacent output channels | Processing four channels per thread saved 10.51–11.00% in attention output and 5.63–6.47% in MLP down in matched tests. Keep the fused QKV kernel from experiment 12. |
| [14 · Exact INT8 deltas](#experiment-14--exact-int8-deltas) | Temporal and spatial matches, per-row differences and grouped reductions | No unchanged 64×128 tile in either input. Reordering skipped at most 3.09% of a sampled projection. Keep ordinary W8A8 multiplication. |
| [15 · Cross-step DiT cache](#experiment-15--cross-step-dit-cache) | Hold, velocity extrapolation, corrected updates and middle-block residuals | Reusing six steps reached 9.98 s on Tokyo with SSIM 0.5784. Correcting a single step retained far more detail. Keep eight complete evaluations for reference output. |
| [16 · Spatial DiT token merging](#experiment-16--spatial-dit-token-merging) | Fixed and adaptive 2×2 merges across full blocks or MLP alone | One MLP-only step kept SSIM at 0.9925 on Tokyo and 0.9917 on Kyoto, removing 1.62% of projection work. Four-way merging in all blocks reduced Tokyo SSIM to 0.3379. Keep full rows. |
| [17 · Cross-step compensation](#experiment-17--cross-step-compensation-for-merged-tokens) | Saved position differences, partial recovery and blending of group means | The step 5 blend improved SSIM from 0.9678 to 0.9834 on Tokyo and from 0.9690 to 0.9869 on Kyoto. Using the same saved mean for six consecutive steps reduced Tokyo SSIM to 0.5908. Keep the full grid. |
| [18 · VAE output convolution](#experiment-18--vae-output-convolution) | Compute 32 pixels per SIMD group and reuse four rows of RGBA weights | At 1824×1216 the layer median fell from 84.82 to 5.34 ms with identical BF16 output. The full process won one of two pairs. Keep it in the opt-in M5 Max trial. |
| [19 · Fused DiT generation](#experiment-19--fused-dit-generation) | Paired gate/up, fused QKV on image and text rows, and an early return in the final prefix block | The trial won three of four Tokyo pairs, averaging 30.77 s against 31.43 s. All reference PNGs matched. Keep `--dit-fused` opt-in because process timing varied widely. |
| [20 · Register gate/up](#experiment-20--gateup-in-cooperative-tensors) | Pair INT32 gate and up results within a lane before SwiGLU | The 64-row variant saved 0.33% and 1.45% in matched eight-step replays. Fresh processes averaged 0.355 s slower. Keep it in the benchmark. |
| [21 · Attention concentration](#experiment-21--spatial-attention-mass) | Sample 8×8 spatial query tiles across all heads, blocks and steps | Even with full scores available, retaining 99.99% mean attention mass required 124.48 of 150 image tiles on Tokyo and 124.81 on Kyoto. Keep full attention. |
| [22 · Temporal attention](#experiment-22--temporal-attention-reuse) | Rank blocks by change in quantized attention output, reuse selected blocks on the next step | Ranking recovered 90 of 96 low-drift selections on each prompt. Reusing 16 blocks at step 5 gave SSIM 0.9846 and 0.9907. Keep fresh attention for reference output. |
| [23 · Sampled queries](#experiment-23--spatial-updates-for-cached-attention) | Refresh half or a quarter of image queries with full K/V and interpolate changes from the preceding step | Matched steps 4–5 saved 10.41% or 24.82% with half gain. Every live candidate changed the PNG. Keep dense attention. |
| [24 · Skipping DiT blocks](#experiment-24--skipping-contiguous-dit-blocks) | Reuse a contiguous residual selected by drift or a fixed suffix | Reusing the last 16 blocks at step 5 saved 14.73% on matched steps 3–5. Skipping 96 of 256 blocks took 27.17 s with SSIM 0.7194 on Tokyo. Keep dense generation. |
| [25 · H256 input quantization](#experiment-25--h256-input-quantization) | Rotate groups of 4 or 16 adjacent channels and combine paired gate/up with H256 | Both layouts preserved the PNG but increased mean wall time. Both fused gate variants lost all 32 blocks. Keep the original row quantizer. |
| [26 · Pipelining QKV and attention](#experiment-26--pipelining-qkv-and-attention) | Split 32 heads over two Metal queues, compare per-group and final waits, pad SDPA for BF16 parity | The exact split took 8.16% longer in matched eight-step replay. Unpadded groups changed both PNGs. Keep the single graph. |
| [27 · Sustained DiT performance](#experiment-27--sustained-dit-performance) | Two five-image bursts, continuous GPU samples and eight paired main-thread QoS trials | User-initiated QoS won five wall pairs and three DiT pairs. Mean wall time increased by 0.326 s. Keep the default QoS. |
| [28 · Text encoder read-ahead](#experiment-28--text-encoder-read-ahead) | File order and one-layer read-ahead with measured page residency | With zero resident samples, adaptive read-ahead saved a median 2.55 s of TE load across four pairs and won 4/4 wall comparisons. Keep it in the benchmark. |
| [29 · DiT pipeline threadgroup sizes](#experiment-29--dit-pipeline-threadgroup-sizes) | Four descriptor settings with unchanged 128-thread dispatches | Capping at 128 saved 0.37% on the projection total in one sweep and cost 0.04% in the next. Two of four wall wins. Keep the default pipelines. |
| [30 · Head-major attention and INT8 projection stores](#experiment-30--head-major-attention-and-int8-projection-stores) | Four layouts on the same latent, then two series of fresh launches | Matched DiT time fell 3.97%. The combination won 6/8 PNG pairs. Keep both changes in the benchmark. |
| [31 · Fused MLP projection stores](#experiment-31--fused-mlp-projection-stores) | Gate/up, down, both and a scalar specialized down control | Down saved 5.62–6.51% in isolation. Four-channel down won 6/8 fresh PNG pairs. Keep it experimental. |
| [32 · DiT weight row spacing](#experiment-32--dit-weight-row-spacing) | Fixed K views and 256-byte gaps in fused QKV and paired gate/up | Padding won 5/8 fresh PNG pairs but lost 6/8 matched DiT steps and cost 288 MiB. Keep the original layout. |
| [33 · SDPA key and value alignment](#experiment-33--sdpa-key-and-value-alignment) | Dense K/V, zero mask and masked 32, 64 or 128-row alignment | The 32-row alignment won 3/4 PNG pairs at higher GPU frequencies. All padded SDPA medians were slower in both sweeps. Keep the original layout. |
| [34 · Head-major attention with fused projection stores](#experiment-34--head-major-attention-with-fused-projection-stores) | Head-major SDPA and four-channel projection stores on the generation prefix | Full4 saved 5.06% in matched DiT time and won 4/6 PNG groups. The median saving was 0.872 s. Keep it experimental. |
| [35 · Token-major attention with four-channel INT8 stores](#experiment-35--token-major-attention-with-four-channel-int8-stores) | Attention output and MLP down stores, with and without gate/up on the original SDPA graph | Both residuals saved 2.60% in matched DiT time. Each candidate won 3/6 PNG groups and took longer on average. Keep the original stores. |
| [36 · SDPA output order and head grouping](#experiment-36--sdpa-output-order-and-head-grouping) | Token-major 1 × 32, head-major 1 × 32 and head-major 4 × 8 with identical residual projection stores | Head-major 1 × 32 saved 0.932 s through PNG but cost 1.37% in matched DiT replay. Head-major 4 × 8 lost all eight matched steps. Keep token-major. |
| [37 · Precompiled DiT layouts with duplicate controls](#experiment-37--precompiled-dit-layouts-with-duplicate-controls) | Token-major twice and head-major at 1 × 32 with a compiled library, plus head-major from source | Head-major cost 3.66% in matched DiT and 0.782 s through PNG. Precompilation saved 276 ms on the first Metal timer but won 2/6 PNG comparisons. Keep token-major. |
| [38 · INT8 MLP tile order](#experiment-38--int8-mlp-tile-order) | Dynamic panels, fixed-height indexing and three alternative 8 × 8 traversals | Fixed indexing saved 1.09% in the initial matched replay but cost 0.296 s through PNG. Morton order beat the original in 2/6 launches. Keep dynamic panels. |
| [39 · Exact Strassen gate and up projections](#experiment-39--exact-strassen-gate-and-up-projections) | Seven INT8 products with sparse carry correction against the original paired projection | Raw products saved 7.81–11.60% in replay. Full lost all 24 gate pairs and added 8.206 s through PNG on average. Keep the fused gate. |
| [40 · Strassen products in one threadgroup](#experiment-40--strassen-products-in-one-threadgroup) | Reuse one 32 × 128 or 64 × 128 tile for all seven products and sparse corrections | Saved 1.388 GiB of scratch. The two kernels added 10.319 and 5.364 s through PNG over experiment 39’s stored products. Keep the original fused gate. |
| [41 · Exact zero skipping in INT8 projections](#experiment-41--exact-zero-skipping-in-int8-projections) | Count zero products and conditional tensor operations on real inputs and controlled masks | Zero operands accounted for 2.56–2.57% of MACs. Neither prompt had a skippable 16-channel segment at the current tile sizes. Keep the dense path. |

Earlier work established the control. It already covers the Metal 4 INT8 tensor path and warm-up policy, native and MPSGraph VAE upsampling convolutions, projection tiles and weight layouts, query/head splitting, deferred command-buffer waits and paired gate/up. At `124df27`, the wide-down control averaged 31.22 s over five fresh processes. [Metal backend and warm-up](../README.md#macos-with-apple-silicon) · [VAE convolution](../README.md#vae-convolution-experiment) · [DiT projections and command buffers](../README.md#dit-operator-and-command-buffer-experiments)

Use the Tokyo `DEFAULT_PROMPT` in `tools/baseline_profile_and_dump.py` with `tools/prepare_prompt.py` and seed 42 to recreate `build/tokyo-1824`. The prepared token IDs, noise and sigmas have SHA-256 prefixes `0010f2a15fdf5bc4`, `dd641c1cd125c6c4` and `fe5385494537d4b7`, respectively. The eight-step M5 Max W8A8 control with native bottleneck attention produced PNG SHA-256 `fea20ec05f4590dd56a8855ffadee709785e6ecfd814aa8042d4ded8f3b22b4f`.

The M5 Max generation defaults reproduced that control PNG with both tuning flags omitted. Disabling both optimizations reproduced the previous CLI default at `52b2f63` (PNG SHA-256 `ff51fc295daaec4adc36678b9f60ed2a4b4e427232055648dcfc026ea1d53f57`).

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

Every eight-step PNG matched its mode's replay on both inputs. All three full-resolution replays also reproduced their FP32 and PNG outputs under Metal API Validation. The single-head GPU tests check a single token and an odd 259-token sequence against a CPU reference. Native remains the default for reference-identical output. Select `sdpa` or `tiled` to trade small output differences for lower decoder latency and memory use on the tested M5 Max.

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

## Experiment 3 · SwiGLU to MLP down

At 1824×1216 the image MLP produces 106,463,232 BF16 SwiGLU values per block. The gate/up projection writes 203.06 MiB and the quantizer reads it back. This is the logical buffer traffic. Cache hits affect how much reaches DRAM. W8A8 down projection uses one FP32 scale across all 12,288 intermediate channels of a token, including all 48 independent 256-channel ConvRot transforms.

The replay uses the actual residual immediately after attention output in blocks 0, 8, 16 and 24 of denoising step two. It restores the same residual before each sample, then times AdaLN/INT8 quantization, gate/up and SwiGLU, ConvRot/INT8 quantization, and the wide gated residual down projection together. Each complete-MLP sample uses a synchronized wall clock and normal Metal batching. Separate operator profiles report GPU dispatch time. The input restore and numerical checks are outside the timer. Prefix blocks use the regular path.

| Mode | Implementation | Intermediate scratch at 8,664 tokens |
| --- | --- | ---: |
| `base` | Existing BF16 SwiGLU and generic quantizer | 203.06 MiB |
| `row`, `row512`, `row1024` | A dedicated quantizer rotates each segment immediately after loading it. Each threadgroup owns all channels of one token and shares one row scale. The three sizes process one, two or four segments concurrently. | 203.06 MiB |
| `stripe` | Run the existing MLP on up to 1,024 tokens before advancing to the next stripe. Reuse the same BF16 buffer. | 24.00 MiB |
| `compact` | Balance the tokens across stripes of up to 4,096 rows and use the 256-thread row quantizer. The Tokyo stripes contain 2,944, 2,944 and 2,776 rows. | 69.00 MiB |
| `fused` | A 16×256 Metal tensor kernel computes gate and up, rounds SwiGLU to BF16, rotates in threadgroup memory, and writes FP32 rotated values and 48 partial maxima per row. A second dispatch applies the row scale. Use the same 1,024-row stripe. | 48.19 MiB |

An initial M5 Max replay (macOS 26.7.3) rotated four variants across eight measurements per variant per block. The control's standalone post-SwiGLU quantization took 2.66–2.75 ms. The table gives median **complete MLP** times in milliseconds.

| Mode | Block 0 | Block 8 | Block 16 | Block 24 |
| --- | ---: | ---: | ---: | ---: |
| Base | 28.63 | 28.72 | 28.52 | 29.28 |
| Row, 256 threads | 27.85 | 27.89 | 27.84 | 28.56 |
| Stripe | 30.43 | 30.54 | 30.51 | 31.58 |
| Fused | 36.36 | 36.44 | 36.37 | 37.50 |

The 256-thread row quantizer and original-kernel stripe matched every INT8 code, FP32 row scale and BF16 residual at all four blocks. The fused path changed 1,058–1,173 of 106,463,232 rounded SwiGLU values per block and ran slower. It is retained in the experimental replay. An earlier SIMD-shuffle prototype changed row scales even when its INT8 codes matched at block 0. The row kernels use the existing threadgroup ConvRot arithmetic.

The first fresh-process series rotated base/row/stripe, stripe/base/row, then row/stripe/base. All settings used the same executable. For the 472-row final stripe the down projection uses the existing short-sequence tile. The 1,024-row stripe reduced the Metal allocation after DiT load from 7.23 to 7.06 GiB. The full-process stage-sampled peak was 10.354 GiB for all three, reached during VAE decoding.

| Mode | Process time, rounds 1–3 (s) | Mean process (s) | Mean eight-step DiT (s) |
| --- | --- | ---: | ---: |
| Base | 26.96, 38.25, 37.54 | 34.25 | 27.018 |
| Row, 256 threads | 28.80, 37.61, 39.07 | 35.16 | 27.900 |
| Stripe | 32.32, 37.05, 39.62 | 36.33 | 28.739 |

### Row width and balanced stripes

A second run rotated all seven variants over 14 samples each per block. Complete-MLP times varied between sessions. Compare variants within the same run. The last column is the median of the four complete-MLP block medians.

| Mode, ms | Block 0 | Block 8 | Block 16 | Block 24 | Median of blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 46.01 | 45.40 | 44.98 | 47.73 | 45.71 |
| Row, 256 threads | 44.60 | 45.21 | 43.22 | 47.92 | 44.91 |
| Row, 512 threads | 44.82 | 44.32 | 44.64 | 46.94 | 44.73 |
| Row, 1,024 threads | 45.60 | 47.77 | 43.90 | 47.38 | 46.49 |
| Stripe | 48.70 | 50.53 | 47.76 | 49.85 | 49.28 |
| Compact | 45.40 | 45.29 | 44.22 | 46.12 | 45.34 |
| Fused | 57.33 | 57.59 | 57.34 | 59.05 | 57.47 |

With per-operator synchronization, the 256-thread quantizer took 2.51–3.04 ms against 3.40–4.32 ms for the generic control. It won the standalone quantization comparison at every sampled block. The 512-thread kernel won the complete MLP comparison against base in all four blocks. All three widths and both stripe variants preserved the INT8 codes, row scales and BF16 residuals at all four blocks.

In a fresh-process comparison of balanced stripes, the rounds ran compact/row/base, base/compact/row, then row/base/compact. Each setting shared the same executable and eight-step inputs.

| Mode | Process time, rounds 1–3 (s) | Mean process (s) | Mean eight-step DiT (s) |
| --- | --- | ---: | ---: |
| Base | 39.29, 37.75, 36.46 | 37.83 | 30.075 |
| Row, 256 threads | 37.25, 39.57, 38.37 | 38.40 | 30.866 |
| Compact | 36.77, 39.18, 36.03 | 37.33 | 29.742 |

Compact won two of the three whole-process comparisons. Its 0.51 s lower mean is small relative to the variation between runs. DiT allocation after loading fell from 7.23 to 7.10 GiB, and the full-process stage-sampled Metal peak was 10.354 GiB in both settings.

### 512-thread option in the generation CLI

Two additional eight-step pairs in the benchmark executable measured 37.87 and 37.07 s for base (mean 37.47 s) and 36.04 and 34.94 s for `row512` (mean 35.49 s). The first pair ran the candidate first and the second ran base first. Mean DiT times were 29.862 s and 27.921 s respectively. Two pairs are an initial estimate in light of the process-time variation above.

The normal `qwen_image_native` executable accepts `--dit-mlp-row-quant` for W8A8 image MLPs. Prefix MLPs and blocks using INT4 gate/up or down projections use their existing quantizers. This switch requires a 32-lane Metal pipeline that supports 512 threads per group. Generation JSON records `dit_mlp_row_quant`. The benchmark executable selects the same shader with `--mlp-experiment row512`.

Two further pairs exercised the normal generation CLI with the new switch. The runs used the same executable in the order base/row512, then row512/base. They produced the following startup-through-PNG times.

| CLI setting | Pair 1 (s) | Pair 2 (s) | Mean process (s) | Mean eight-step DiT (s) |
| --- | ---: | ---: | ---: | ---: |
| Control | 27.73 | 36.95 | 32.34 | 25.244 |
| `--dit-mlp-row-quant` | 28.37 | 31.19 | 29.78 | 22.778 |

The switch added 0.64 s in pair 1 and saved 5.76 s in pair 2. The 2.56 s difference between means is sensitive to run order. The same-input MLP comparison measured about 0.98 ms saved per block (2.1%). The process results support keeping the quantizer opt-in while collecting additional hardware measurements.

Every measured eight-step Tokyo and apple PNG from the bit-identical candidates matched the corresponding W8A8 reference byte for byte. Metal API Validation covered the row-scale floor, last-segment outliers, and the live MLP tensors. The M4 comparison remains open.

### Reproduce the comparison

```sh
make -j4 build/bench_dit_mlp
./build/bench_dit_mlp --mode generate --ref-dir build/tokyo-1824 \
  --width 1824 --height 1216 --steps 2 --dit-wide-down --vae-mps-stage all \
  --mlp-experiment replay
```

Use the register's W8A8 checkpoints and seed-42 input directory. For full generation, select a mode, run eight steps with `--out-png` and `--json-out`, and use `/usr/bin/time -p` to include process startup and PNG output. All measurements here use native VAE bottleneck attention.

To try the 512-thread quantizer in the ordinary eight-step generation CLI, add `--dit-mlp-row-quant` to the register's control command. Omit the switch for a matched baseline.

## Experiment 4 · mixed INT4/INT8 MLP projections

On the M5 Max (macOS 26.7.3), each of the 32 DiT blocks used W4A4 for either gate/up (mask 1) or down (mask 2). Mask 0 used W8A8 throughout. The two mixed modes used the RTN group-128 checkpoint, with per-group INT4 weights and activations in the selected projection. The 73 tensors common to the two DiT checkpoints, including normalization and shared weights, matched byte for byte. Every run used BF16 attention, the same INT8 text encoder, the native VAE bottleneck, all five MPSGraph VAE upsampling stages and `--dit-wide-down`. The latter applies to the W8A8 image down projection.

The RTN test weights came from the rotated INT8 Turbo checkpoint. For each group of 128 input channels in a weight row, set `m = max(1, max(abs(w8)))`, round `w8 * (7 / m)` to nearest-even, and pack two signed nibbles per byte with the even input channel in the low nibble. Store `(m / 7) * row_scale` as the FP32 group scale. Q, K and V rows are concatenated in that order. Shared BF16 tensors are copied unchanged.

Each timing covers a fresh process from launch through 1824×1216 PNG output, including checkpoint loading. We used the same executable at `b60493e`, no warm-up and a shared OS file cache. Each seed used identical token IDs and eight-step sigmas. Only the initial noise changed between seeds. The seed-42 control reproduced the preceding W8A8 experiment's PNG byte for byte.

| Projection choice | Seed 42 (s) | Seed 101 (s) | Seed 202 (s) | Mean process (s) | Mean eight-step DiT (s) | Metal after DiT load (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A8 | 25.48 | 32.92 | 34.33 | 30.91 | 23.95 | 7.23 |
| W4A4 gate/up | 94.75 | 111.02 | 110.40 | 105.39 | 98.40 | 5.88 |
| W4A4 down | 76.50 | 73.65 | 74.33 | 74.83 | 67.62 | 6.59 |

Gate/up took 3.41× the mean W8A8 process time and down took 2.42×. Each mode ran once in each of the three positions. Using W4A4 saved 1.35 GiB after DiT load for gate/up and 0.64 GiB for down. The largest Metal allocation recorded at stage boundaries was 10.354 GiB after VAE decode in all nine runs. Peak process RSS was 14.245 GiB in each run and was already reached during text encoder loading to the precision of the stage log.

Separate seed-42 GPU profiles measured each projection across the 32 image blocks in step two. The W8A8 path uses Metal 4 INT8 tensor matmul. The current W4A4 kernel unpacks 4-bit weights and activations into half-precision tiles, runs SIMD-group matmul, and applies scales to each group of 128 channels. The slowdown was concentrated in the projection switched to W4A4.

| Median GPU time per dispatch | W8A8 | W4A4 gate/up | W4A4 down |
| --- | ---: | ---: | ---: |
| Gate/up (ms) | 26.73 | 357.61 | 23.54 |
| Down (ms) | 12.44 | 11.21 | 189.00 |

Each image was compared with its own seed's full-resolution W8A8 output. PSNR and MAE use straight 8-bit RGB values. SSIM uses non-overlapping 8×8 luminance blocks. Alpha is measured separately.

| Seed | W4A4 projection | RGB PSNR (dB) | Luma SSIM | RGB MAE (0–255) | Alpha PSNR (dB) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | gate/up | 19.47 | 0.8001 | 11.26 | 68.88 |
| 42 | down | 24.78 | 0.9150 | 5.11 | 72.10 |
| 101 | gate/up | 22.10 | 0.8896 | 7.16 | 61.77 |
| 101 | down | 24.01 | 0.9169 | 5.68 | 66.78 |
| 202 | gate/up | 19.65 | 0.8284 | 11.49 | 65.94 |
| 202 | down | 22.71 | 0.8902 | 7.00 | 67.14 |

W4A4 down stayed closer to the W8A8 reference on all three seeds. Keep W8A8 for single-image latency with the current M5 Max kernels. A matched M4 run remains open.

### All four W4A4 projections on the Tokyo control

At `a86eba2`, the M5 Max generated the 1824×1216 Tokyo image with seed 42 and eight Turbo steps. Each run started a fresh process with the same prepared input directory, INT8 text encoder, BF16 attention, BF16 VAE and M5 Max generation defaults. We ran W8A8, W4A4, W4A4, then W8A8 with a shared OS file cache and no warm-up or profiling. Wall time includes checkpoint loading and PNG output through process exit.

| DiT projections | Two wall times (s) | Mean wall (s) | Mean eight-step DiT (s) | DiT checkpoint (GiB) | Metal after DiT load (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| W8A8 ConvRot | 26.20, 47.68 | 36.94 | 25.59 | 6.76 | 7.23 |
| W4A4 RTN, group 128 | 193.75, 218.37 | 206.06 | 197.01 | 3.71 | 4.14 |

W4A4 took 5.58× the mean wall time and 7.70× the mean DiT time. In all four runs the highest Metal allocation sampled at stage boundaries was 10.354 GiB after VAE decode, and process peak RSS was 14.245 GiB. Each precision reproduced its own PNG byte for byte across repetitions. The W8A8 PNG matched the register control. The W4A4 PNG had SHA-256 `a6202803ef877a5e6f9748b9a3d2cf461df9ce41e549e984629349db69af98bd`. Against W8A8, it measured 18.51 dB RGB PSNR, 0.7382 block luma SSIM, 13.808 RGB MAE on the 0–255 scale and 67.84 dB alpha PSNR.

To reproduce, use the Tokyo control with `--fa-i4 0` in both runs. Select `--i4-mask 0` for W8A8. Select `--i4-mask 15 --i4-path models/diffusion_models/qwen_image_2.1_turbo_w4a4_rtn_g128.safetensors` for W4A4. Mask 15 covers QKV, attention output, MLP gate/up and MLP down in all 32 blocks. The RTN checkpoint uses the packing recipe above.

### Packed INT4 weights with Metal TensorOps

The macOS 27.2 SDK accepted signed INT8 activations and signed packed INT4 weights with INT32 output in a Metal 4.0 `matmul2d` shader targeting macOS 26.4. The same probe with signed packed INT4 on both operands failed to compile. The mixed operand combination ran on M5 Max under macOS 26.7.3. [Metal packed numeric types](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf#page=79) · [Apple TensorOps overview](https://developer.apple.com/videos/play/wwdc2026/330/)

The probe uses synthetic inputs at the Tokyo MLP down shape (8,664 × 12,288 by 12,288 × 4,096), the same integer codes for both weight storage widths, 64×64 output tiles and FP32 scale accumulation. Each variant ran once to warm up and five more times in rotated order. The last output row and column were included in 32 exact CPU spot checks per dispatch.

| Weight storage | Channels along K per scale | Median GPU time (ms) |
| --- | ---: | ---: |
| INT8 | 12,288 | 11.16 |
| Packed INT4 | 12,288 | 10.73 |
| INT8 | 128 | 36.20 |
| Packed INT4 | 256 | 22.87 |
| Packed INT4 | 128 | 36.57 |
| Packed INT4 | 64 | 64.24 |
| Packed INT4 | 32 | 121.54 |

This kernel writes each group's INT32 result to threadgroup memory, synchronizes, then multiplies by that group's activation and weight scales and accumulates in FP32. The 128-channel results were close across both weight storage widths. The same packed INT4 operands took longer as the number of scale boundaries rose. The one-scale probe gives each activation token and each weight output channel a single scale. It measures the kernel shape with coarser quantization. Image fidelity, activation quantization cost and the DiT projection epilogues need a live replay.

#### Live MLP down replay

The dedicated MLP benchmark compares the paths on the same BF16 SwiGLU activations and residual from blocks 0, 8, 16 and 24 of Tokyo denoising step two. Each sample measures activation quantization through the BF16 gated residual update in a synchronized batch. Restoring the residual, loading weights, and profiling individual dispatches are outside that timer. A check pass warms each variant and compares every output element. The relative L2 denominator is the W8A8 residual update before and after the projection, so residual values shared by the two paths do not hide projection errors.

- `down-a4` uses the existing g128 weights, A4 activation codes and scale products. It sign-extends the A4 codes to the INT8 TensorOps operand. Both projection kernels use the same gated residual epilogue.
- `down-a8-g128` reuses the g128 weights and uses the existing single-scale-per-token A8 activation quantizer.
- `down-a8-g256` and `down-a8-channel` use A8 activations and requantize the original W8A8 down weights on load. They use the same symmetric RTN recipe as the g128 checkpoint with 256 or all 12,288 input channels per scale.

In replay mode, the existing g128 W4A4 down path advances the model after each comparison. In generation mode, the selected experimental kernel replaces down in both the prefix and image blocks. The other three projections use W8A8, and attention stays BF16. The generation modes include weight preparation in process time.

| Mode | Block 0 (ms) | Block 8 (ms) | Block 16 (ms) | Block 24 (ms) | Median of block medians (ms) | Relative update L2 vs. W8A8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A8 | 11.04 | 11.11 | 11.00 | 11.04 | 11.04 | — |
| W4A4 SIMD-group, g128 | 135.19 | 135.08 | 135.12 | 135.10 | 135.11 | 3.90–13.77% |
| W4A4 codes in an INT8 operand, g128 | 40.88 | 40.91 | 41.09 | 41.17 | 41.00 | 3.90–13.77% |
| W4A8 g128 | 37.48 | 37.52 | 37.60 | 37.87 | 37.56 | 3.07–10.03% |
| W4A8 g256 | 24.89 | 24.95 | 24.98 | 24.95 | 24.95 | 3.31–10.79% |
| W4A8 per output channel | 13.53 | 13.70 | 13.59 | 13.53 | 13.56 | 4.03–14.34% |

The block columns are medians from six rotated runs per setting. With the same INT4 weight and activation codes and the same scales, TensorOps shortened the projection and quantization by 3.30×. Between 1,659 and 3,717 of the 35,487,744 BF16 residual elements per block differed from the SIMD-group output. Relative to the W8A8 update norm, the difference between the two W4A4 paths was 0.00069–0.00241%. The largest absolute BF16 difference was 0.03125. W4A8 g128 had the closest update to W8A8 in all four blocks.

Separate synchronized operator samples put the median SIMD-group projection at 131.04 ms and the TensorOps projection with the same codes at 36.75 ms. Widening A4 codes took 0.52 ms. A8 activation quantization was about 2.68 ms across group sizes. W4A8 projection time decreased from 34.74 ms at g128 to 22.17 ms at g256 and 10.68 ms with one scale per output channel.

#### Eight-step Tokyo generation

Ten fresh processes used the same 1824×1216 seed-42 control input and M5 Max (macOS 26.7.3). The order was W8A8, W4A4 SIMD-group, widened A4, A8 g128, A8 g256, A8 per channel, then per channel, g256, g128 and W8A8. Each process ran through PNG output and exit. The two W4A4 rows have one measurement each. The W8A8 times varied by 16.83 s, so use the replay for the controlled speed comparison.

| Down projection | Wall times (s) | Mean wall (s) | Mean DiT (s) | Metal after DiT load (GiB) | RGB PSNR vs. W8A8 (dB) | Luma SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A8 | 28.11, 44.94 | 36.53 | 29.12 | 7.23 | — | — |
| W4A4 SIMD-group, g128 | 69.36 | 69.36 | 61.77 | 6.59 | 24.78 | 0.9150 |
| W4A4 codes in an INT8 operand, g128 | 52.70 | 52.70 | 44.90 | 6.59 | 25.08 | 0.9202 |
| W4A8 g128 | 47.99, 56.43 | 52.21 | 44.19 | 6.59 | 20.19 | 0.8112 |
| W4A8 g256 | 44.82, 49.26 | 47.04 | 38.79 | 6.56 | 17.92 | 0.7568 |
| W4A8 per output channel | 45.06, 44.51 | 44.78 | 36.65 | 6.54 | 17.86 | 0.7597 |

Each repeated mode reproduced its own PNG byte for byte, including the register's W8A8 control. With the same W4A4 codes, the two kernels' PNGs differed at 26.97 dB RGB PSNR and 0.9520 luma SSIM. The A8 g128 candidate was closer to W8A8 on every sampled block update, while its full PNG had lower similarity to W8A8 than either A4 run. VAE decode set the highest stage-boundary Metal allocation in every process (10.354 GiB). W8A8 remains the generation default. Further work on packed INT4 can use the grouped TensorOps path and this replay to test reducing partial-result traffic or calibrating the INT4 weights on representative activations.

#### Reproduce the TensorOps comparison

Run with the three standard model files, the g128 RTN checkpoint described above and the prepared Tokyo input directory.

```bash
make -j4 all build/bench_dit_mlp
int4=models/diffusion_models/qwen_image_2.1_turbo_w4a4_rtn_g128.safetensors
common=(--mode generate --ref-dir build/tokyo-1824 --width 1824 --height 1216
        --fa-i4 0 --dit-wide-down --vae-mps-stage all)
int4_down=(--i4-mask 2 --i4-path "$int4")
./build/bench_dit_mlp "${common[@]}" "${int4_down[@]}" --steps 2 --mlp-experiment down-replay \
  > build/tokyo-down-replay.log
for variant in down-a4 down-a8-g128 down-a8-g256 down-a8-channel; do
  /usr/bin/time -p ./build/bench_dit_mlp "${common[@]}" "${int4_down[@]}" --steps 8 \
    --mlp-experiment "$variant" --out-png "build/$variant.png" --json-out "build/$variant.json" \
    > "build/$variant.log"
done
```

Use `./build/qwen_image_native` with the same common options and eight steps to produce the W8A8 reference. Include the `int4_down` options with that binary for the existing g128 W4A4 down control. Compare the full-resolution PNGs with `tools/eval_img_quality.py --reference` and collect process timings outside profiling or API Validation.

### Reproduce the mixed-precision comparison

Use the default macOS W8A8 and VAE checkpoint paths and place the matching W4A4 checkpoint at the path below. Prepare input directories with `tools/prepare_prompt.py`, the Tokyo text in `DEFAULT_PROMPT` in `tools/baseline_profile_and_dump.py`, size 1824×1216 and seeds 42, 101 and 202. The SHA-256 prefixes for the three `noise.bin` files in that order were `dd641c1cd125c6c4`, `4ccfb3752683b6d3` and `0a2d496218917296`.

```sh
make -j4 all
int4=models/diffusion_models/qwen_image_2.1_turbo_w4a4_rtn_g128.safetensors
for pair in 42-0 42-1 42-2 101-2 101-0 101-1 202-1 202-2 202-0; do
  seed=${pair%-*}
  mask=${pair#*-}
  /usr/bin/time -p -o "build/$pair.time" ./build/qwen_image_native \
    --mode generate --ref-dir "build/seed-$seed" --width 1824 --height 1216 --steps 8 \
    --fa-i4 0 --dit-wide-down --vae-mps-stage all --i4-path "$int4" --i4-mask "$mask" \
    --out-png "build/$pair.png" --json-out "build/$pair.json" > "build/$pair.log"
done
for seed in 42 101 202; do
  python3 tools/eval_img_quality.py --reference "build/$seed-0.png" \
    "build/$seed-1.png" "build/$seed-2.png"
done
```

For per-operator GPU medians, repeat seed 42 separately for each mask with `--steps 2 --profile-dit ops` and separate output paths. The profile covers the second denoising step.

## Experiment 5 · startup and repeat generation

### First image with a precompiled library

The optional `build/qwen_image_native_metallib` executable embeds the Metal 4 tensor library compiled by Xcode. On a compatible GPU it loads the binary library and creates the same initial INT8 compute pipeline as the source build. Both executables create the remaining pipelines on demand. The startup log identifies which library the process actually used.

Four pairs of fresh processes generated the eight-step W8A8 Tokyo image at 1824×1216 on the M5 Max (128 GB, macOS 26.7.3). Both variants used the register's wide-down and VAE settings. The library timer covers loading or compiling the library and creating the initial pipeline. The external process timer ends after PNG output and process exit. The runs shared the normal OS and driver caches.

| Pair | First executable | Source library + pipeline (ms) | Metallib + pipeline (ms) | Source process (s) | Metallib process (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Source | 156.947 | 86.580 | 25.02 | 27.55 |
| 2 | Metallib | 1.144 | 0.919 | 30.42 | 28.59 |
| 3 | Metallib | 2.423 | 0.848 | 37.61 | 34.91 |
| 4 | Source | 1.115 | 0.692 | 38.23 | 38.33 |

Precompilation saved 70.4 ms on the first observed pair and 0.74 ms on average in pairs 2–4. The first pair reflects the cache state on this machine at the start of the trial. Whole-process means were 32.82 s for source and 32.35 s for metallib, with each winning two pairs. All eight PNGs matched the existing W8A8 reference byte for byte. The source build remains the default for single-image generation.

### Three requests in one process

Each process used the same models and 1824×1216 geometry. Image 1 used the Tokyo prompt and seed 42. Image 2 replaced Tokyo with Paris and used seed 101, keeping the 62-token prefix length. Image 3 used the README's apple prompt and seed 202 with a 27-token prefix. Each request rereads its inputs, runs the text encoder, rebuilds text KV, runs all eight denoising steps and writes its own PNG.

The resident mode retains all three models, their work buffers and shape-compatible graphs across requests. A changed prefix length reallocates DiT geometry. The unload control uses the same process and releases each model and its associated buffers after the stage, including the VAE convolution graphs. Process-wide Metal pipelines can be reused in either mode.

| Run | Image 1 (s) | Image 2 (s) | Image 3 (s) | Mean images 2–3 (s) | Mean setup, images 2–3 (s) | Three-image process total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh 1 | 43.70 | 43.64 | 45.17 | 44.41 | 1.955 | 132.51 |
| Unload 1 | 39.32 | 42.71 | 41.62 | 42.16 | 1.781 | 123.67 |
| Resident 1, after idle interval | 24.31 | 25.20 | 27.79 | 26.50 | 0.003 | 77.47 |
| Resident 2 | 40.09 | 36.52 | 39.78 | 38.15 | 0.002 | 116.54 |
| Unload 2 | 39.11 | 40.45 | 38.46 | 39.45 | 2.306 | 118.05 |
| Fresh 2 | 35.89 | 36.73 | 37.49 | 37.11 | 1.793 | 110.11 |
| Resident 3, final-build repeat | 38.65 | 38.71 | 36.06 | 37.39 | 0.003 | 113.58 |

The table follows execution order. Fresh rows time each command through exit and sum all three commands. Batch rows time each image through PNG write and per-image cleanup. A separate process timer includes final teardown. Setup measures checkpoint loading and buffer preparation, including a resize when the text length changes. Graph execution and on-demand compilation are included in stage timings.

A five-minute interruption preceded Resident 1. Its DiT averaged 22.22 s for images 2–3, compared with 32.19 s in Resident 2 using the same prompts and executable. In the uninterrupted second round, retaining the models saved 1.30 s per repeat image compared with unloading in the same process. Separate fresh processes averaged 1.04 s faster than resident in that round. Outside the timed DiT, repeat images averaged 5.96 s resident, 8.60 s with unloading and 7.54 s fresh.

After the second round and the validation tests, a final-build resident repeat averaged 37.39 s per repeat image, including 5.61 s outside the DiT. Across the resident batches, reusing the same geometry reduced model setup below the timer's 0.1 ms reporting precision. Changing the prefix length took 4.6–5.3 ms of preparation. Model residency consistently avoided checkpoint setup, while full-image timings overlapped the fresh-process results. Keep residency opt-in for multi-image workloads.

After each PNG, resident mode held 24.762–24.780 GiB in Metal allocations and about 14.54 GiB of current process RSS. Unload mode held 4.811 GiB in Metal allocations and 0.44–0.45 GiB of current RSS at the same point. These counters describe different views of unified memory. All modes produced the same PNG for each input (SHA-256 prefixes `fea20ec05f4590dd`, `d877a144dbba004e`, `98e213cf4bbd4b1c`).

Metal API Validation also covered a 768×768 resident batch using the precompiled library. Its three requests used one, two and two denoising steps, with a growing prefix and then a different prompt of equal length. Each PNG matched its corresponding fresh source-build output. A matched M4 measurement remains open. Experiment 6 compares ANE projections and GPU attention in one real DiT block.

### Reproduce on Metal

Build both executables with `make -j4 all build/qwen_image_native_metallib`. Use the ordinary W8A8 checkpoints and prepare three same-resolution input directories using `tools/prepare_prompt.py`. For the first-image comparison, use only the first input and run each executable through `/usr/bin/time -p`.

```sh
./build/qwen_image_native --mode generate --width 1824 --height 1216 --steps 8 \
  --dit-wide-down --vae-mps-stage all --ref-dir build/tokyo-42 --out-png build/image-1.png \
  --next-image build/paris-101 build/image-2.png --next-image build/apple-202 build/image-3.png
```

Add `--unload-between-images` for the low-memory control. For fresh-process timing, run each input separately with `--ref-dir` and `--out-png`. Give each mode its own output paths and use `cmp` on each corresponding pair. The batch prints per-image wall time, Metal allocation and current process RSS after each PNG. In batch mode, `--json-out` describes the first image.

To repeat the two rounds in forward and reverse mode order, run the script below with a new results directory. It times each process, saves logs and PNGs, and compares every output byte for byte against the first round's fresh processes. Extra generation arguments may follow the three input directories.

```sh
tools/bench_metal_reuse.sh build/reuse-results build/tokyo-42 build/paris-101 build/apple-202
```

## Experiment 6 · ANE projections with GPU attention

On M5 Max (macOS 26.7.3), keep the image block on the GPU for latency. Across three W8A8 tile sizes, even the smallest increase in median time from offloading a single projection was 5.1 ms. Moving all four projections to ANE took 3.5–3.9× the wall time of the matched GPU block. A matched M4 measurement remains open.

### Matched block replay

The benchmark snapshots the input to image block 0 during the second denoising step of the 1824×1216 Tokyo generation (seed 42, 8,664 image tokens and 62 prefix tokens). Each policy runs the ordinary block code on identical activations, cached prefix K/V and modulation. BF16 attention, normalization, RoPE, ConvRot activation quantization and the projection epilogues run on Metal. The GPU control includes the wide INT8 down projection. There is one warm-up per policy, then six rounds rotating all six policies through each position. Each cell is the median synchronized wall time of six **complete blocks**. Compare policies within a row.

| ANE graph and token tile | Predictions with all four offloaded | All GPU (ms) | QKV only (ms) | Attention out only (ms) | Gate/up only (ms) | Down only (ms) | All four on ANE (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A8, 1,024 | 36 | 78.10 | 113.06 | 94.03 | 136.43 | 162.90 | 274.91 |
| W8A8, 2,176 | 16 | 68.12 | 101.77 | 82.96 | 132.72 | 143.09 | **262.73** |
| W8A8, 8,672 | 4 | 72.99 | 99.34 | 78.11 | 149.40 | 135.98 | 273.59 |
| FP16, 1,024 | 36 | 88.24 | 178.80 | 118.25 | 265.00 | 457.96 | 801.32 |

Each Core ML model performs a fixed-shape 1×1 convolution on the original block-0 checkpoint coefficients. The gate/up model has two outputs. Metal writes the already-quantized input as exact FP16 multiples of 1/128 into a channel-first IOSurface, zero-pads the tail and reads the result from a second shared surface. Core ML and Metal bind the same surfaces, with output identity checked after prediction. The W8A8 graph uses activation quantize/dequantize and stored INT8 weights. The FP16 graph uses the same numerical coefficients. Metal restores the checkpoint's activation and weight scales before applying each original epilogue. This is a serial handoff with an explicit wait in each direction. The reference project also describes a shared-IOSurface GPU/ANE design. [maderix/ANE](https://github.com/maderix/ANE#architecture) · [Core ML pixel-buffer-backed arrays](https://developer.apple.com/documentation/coreml/mlmultiarray/init(pixelbuffer:shape:))

### Transfer, prediction and load costs

| W8A8 tile | Metal pack + wait (ms) | Synchronous Core ML predictions (ms) | Metal unpack, epilogue + wait (ms) |
| ---: | ---: | ---: | ---: |
| 1,024 | 18.24 | 199.85 | 22.10 |
| 2,176 | 13.68 | 201.78 | 14.83 |
| 8,672 | 10.96 | 210.58 | 10.31 |

These are component medians for the all-four policy. The block timer also includes the surrounding GPU work and synchronization. Cutting predictions from 36 to four roughly halved the time in pack and unpack. The predictions alone still took longer than the complete GPU block.

The benchmark requires a compute plan assigning every convolution to the Neural Engine, with GPU execution disabled for the Core ML predictions. A separate Instruments Core ML trace of one live image block at tile 2,176 captured **16 ANE hardware prediction intervals** (four per model), totaling **185.77 ms**. QKV took about 8.51 ms per prediction, attention out 3.04 ms, gate/up 16.65 ms and down 18.24 ms. This trace is separate from the wall-time series. [Apple MLComputePlan](https://developer.apple.com/documentation/coreml/mlcomputeplan-1w21n)

On the first observed 2,176-token run, loading the four compiled models took 834 ms, compute-plan inspection 790 ms and shared-surface creation 2.9 ms. A later process using the same assets measured 55 ms, 91 ms and 3.3 ms respectively. These setup costs are outside the block medians. Offline export of the four packages and conversion to compiled models are separate from runtime loading.

### Output checks

Replay compares all 35,487,744 BF16 values in the block output and checks each timed repeat byte for byte against its own warm-up. Offloading all four projections produced relative RMS error 0.1436%, cosine similarity 0.999998969 and maximum absolute error 1.0 against the GPU block. Replay restores the control output before continuing denoising. All four replay configurations reproduced the ordinary two-step PNG byte for byte.

A separate eight-step run applied all four ANE projections in **block 0 on every denoising step**, keeping the other 31 blocks and the text prefix on the GPU. Against the matching W8A8 PNG, full-resolution RGB PSNR was 27.63 dB, luminance SSIM 0.9655, RGB MAE 2.58 levels (0–255) and alpha PSNR 72.00 dB. The single fresh-process pair took 25.54 s on GPU and 31.14 s with block 0 offloaded. The block replay provides the repeated latency comparison. Metal API Validation covered a single-tile handoff with the eight padding tokens at the tail.

### Reproduce the comparison

Use the register's W8A8 checkpoints and prepared Tokyo directory. Export only block 0; the measured host used coremltools 9.0 with Python 3.12. The benchmark needs macOS 14.4+ for compute-plan inspection and the same Metal 4 INT8 pipeline as the control.

```sh
make -j4 build/bench_ane_block
dit=models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors
python3 tools/export_ane_block.py "$dit" build/ane2176 --tile 2176 --quantized
for package in build/ane2176/*.mlpackage; do
  xcrun coremlcompiler compile "$package" build/ane2176
done
QWEN_ANE_MODELS=build/ane2176 ./build/bench_ane_block --ane-experiment replay \
  --mode generate --steps 2 --ref-dir build/tokyo-1824 --width 1824 --height 1216 \
  --dit-path "$dit" --dit-wide-down --vae-mps-stage all --out-png build/replay.png
```

The replay log uses masks 1 (QKV), 2 (attention out), 4 (gate/up) and 8 (down), with 0 for GPU and 15 for all four. To measure image differences, switch to `--ane-experiment apply --steps 8` and use a separate output path. Generate the reference with the ordinary executable and identical inputs, then run `tools/eval_img_quality.py --reference` on the two PNGs. For the FP16 comparison export into a new directory without `--quantized`.

### W4A4 down projection on ANE

On M5 Max, Core ML Tools 9.0 accepted signed INT8 output from the MIL `quantize` operation, and rejected INT4 and UINT4 output for both the macOS 15 and macOS 26 targets. A model storing the existing g128 down weights as packed INT4 with `constexpr_blockwise_shift_scale` converted and compiled. With `CPUAndNeuralEngine`, the 2,176- and 8,672-token versions both listed CPU as the sole supported device for convolution. The benchmark aborted both runs at compute-plan inspection. [Core ML supported quantization formats](https://apple.github.io/coremltools/docs-guides/source/opt-overview.html)

For the hardware control, the Metal pack kernel reads the original A4 codes and g128 activation scales and writes FP16 into the same IOSurface. The exporter expands the existing signed W4 codes and their g128 weight scales to FP16. Core ML runs the FP16 convolution. Metal converts the output to the BF16 gated residual using the same epilogue as the GPU control. Compiled weights occupied about 96 MiB with the FP16 model and 25 MiB with packed INT4.

Replay used the same second-step Tokyo image block, BF16 attention and W4A4 g128 GPU down as the control. Each row has one warm-up and six order-rotated matched block timings per policy. The other three projections still used W8A8 on Metal. The wall timer includes the entire block. Prediction and transfer columns report the offloaded projection only, summed across its tiles per run before taking the median.

| FP16 ANE tile | Predictions per block | GPU block (ms) | Hybrid block (ms) | Metal pack + wait (ms) | Core ML predictions (ms) | Metal unpack + wait (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 9 | 199.03 | 456.15 | 12.57 | 368.07 | 6.75 |
| 2,176 | 4 | 192.36 | 413.01 | 5.29 | 345.36 | 2.82 |
| 8,672 | 1 | 195.48 | 603.28 | 3.23 | 536.19 | 1.16 |

Instruments captured four `mlp_down` ANE hardware prediction intervals for a separate 2,176-token application, totaling 342.78 ms. The matched hybrid block took 2.15× as long as the GPU block. Reducing the number of calls from four to one reduced handoff time and increased prediction time. All three tiles reproduced the same block-output metrics against the GPU control (0.03557% relative RMS, maximum BF16 difference 1.0). Each policy reproduced its own output across the timed repetitions. The current Core ML implementation favors keeping this projection on GPU.

```sh
make -j4 build/bench_ane_block
int4=models/diffusion_models/qwen_image_2.1_turbo_w4a4_rtn_g128.safetensors
model=build/ane-down-fp16-2176
python3 tools/export_ane_w4a4_down.py "$int4" "$model" --tile 2176 --expanded
xcrun coremlcompiler compile "$model/mlp_down.mlpackage" "$model"
QWEN_ANE_W4A4_DOWN=1 QWEN_ANE_MODELS="$model" ./build/bench_ane_block \
  --mode generate --ane-experiment replay --steps 2 --ref-dir build/tokyo-1824 \
  --width 1824 --height 1216 --dit-wide-down --vae-mps-stage all \
  --i4-mask 2 --i4-path "$int4"
```

For the packed weight placement check, omit `--expanded` and use a fresh model directory. For the ANE trace, use the Instruments Core ML template and launch the expanded model with `--ane-experiment apply --steps 1`. Export the `ane-hw-intervals` table and select the `mlp_down` prediction intervals.

#### Re-express the packed g128 projection

On the same M5 Max, a 4-bit palette with one LUT per original group and output channel preserved the dequantized FP16 weight values and still gave a CPU-only convolution. We checked both macOS 15 and macOS 26 deployment targets at the original 12,288-input, 4,096-output, 2,176-token shape. A per-output-channel palette supported ANE at the same shape. That layout control used a single scale per output channel and therefore changed the weight values.

Splitting activations along the input dimension lets each 128-channel convolution use one palette per output channel. This preserves the original 4-bit codes and g128 weight scales, and sums the FP16 partial results. For the two-group subproblem, Core ML preferred ANE for both convolutions, the split, and the addition. Instruments recorded three hardware predictions (1.89–2.84 ms each), with repeatable outputs on synthetic inputs.

The full 2,176-token model contains 96 such convolutions and a balanced tree of 95 additions. The compiled model occupies about 36 MiB. Core ML's `CPUAndNeuralEngine` compute plan preferred ANE for all 96 convolutions, all 95 additions, and the split. A Tokyo application recorded four hardware predictions for the complete down projection, totaling 302.80 ms. In that trace process, model loading and compute-plan inspection took 260.16 s combined. The subsequent untraced replay loaded the model and its plan in 172.91 ms combined, outside the block timer.

The untraced replay used six rotated pairs on the same Tokyo block. Median wall time was 196.79 ms with GPU W4A4 down and 381.64 ms with the split ANE graph. The median for the four Core ML predictions was 303.48 ms. Metal handoff medians were 12.18 ms to pack and 3.91 ms to unpack. The block output relative RMS difference was 0.06043% against the GPU control. Both policies reproduced their respective outputs on all six timed repetitions.

To reproduce the split model, use `--split-groups` in place of `--expanded` in the export command above and give it a fresh model directory. The same benchmark command validates the split, all 96 convolutions and all 95 additions against Core ML's compute plan before replay or application. For the CPU-only palette comparison, use `--group-palette` and select the deployment target via `--target macOS15` or `--target macOS26`.

<details>
<summary>Paired block timings in round order</summary>

| Tile and weight format | GPU wall time (ms) | Hybrid wall time (ms) |
| --- | --- | --- |
| 1,024 expanded | 197.44, 199.59, 198.47, 196.59, 207.72, 200.10 | 446.21, 451.83, 457.34, 454.97, 458.46, 458.00 |
| 2,176 expanded | 192.41, 192.32, 189.31, 199.70, 189.64, 194.45 | 411.72, 414.84, 412.89, 425.33, 413.13, 410.07 |
| 8,672 expanded | 198.97, 194.85, 196.11, 192.29, 196.79, 191.25 | 603.02, 599.26, 605.78, 610.00, 603.54, 598.75 |
| 2,176 split | 197.16, 196.76, 187.83, 197.26, 188.32, 196.83 | 377.48, 383.58, 379.69, 386.94, 377.51, 385.57 |

The four ANE hardware prediction intervals in the separate 2,176-token trace were 85.43, 85.55, 86.36 and 85.44 ms for expanded, and 76.02, 75.69, 75.51 and 75.59 ms for split. Totals above use the unrounded intervals.

</details>

## Experiment 7 · single-image latency

The `--metal-latency-trial` option combines four changes for M5 Max W8A8 generation. It requires BF16 attention and is incompatible with `--dit-mlp-row-quant`. JSON records the switch in `metal_latency_trial` and model load and buffer setup time in `setup_s`.

- Copy each QKV and gate/up weight directly into its final shared buffer. Split host uploads of 16 MiB or more across four CPU tasks.
- Parallelize independent rows of the timestep modulation projections. Keep the accumulation order within each dot product.
- Use 16 adjacent SIMD lanes per H256 segment. The first two transform stages use shuffles and the last two operate within each thread. The final stage preserves the scalar kernel's observed rounding on this system. A different association changed quantized values on live inputs.
- Compute 32×32 output tiles for eligible native VAE matrix products and convolutions. Reuse BF16 inputs across 8×8 products and accumulate in FP32. Keep the existing path for upsampling convolutions and unsupported shapes.

One executable ran the Tokyo control and trial on an M5 Max running macOS 26.7.3. Each image used a fresh process, the same prepared inputs, a shared OS file cache, no warm-up and no profiling. Wall time covers launch through PNG output and exit. A used the M5 Max defaults and B added only the trial flag.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) |
| --- | ---: | ---: | ---: | ---: |
| AB | 24.98 | 21.21 | 18.606 | 17.883 |
| BA | 27.92 | 23.02 | 21.593 | 19.724 |
| BA | 29.84 | 24.49 | 23.067 | 20.993 |
| AB | 32.12 | 28.78 | 25.127 | 24.831 |
| Mean | 28.715 | 24.375 | 22.098 | 20.858 |

Setup averaged 1.818 s for A and 0.835 s for B. VAE decode averaged 4.325 s and 2.362 s. Both series slowed over time. The trial saved 3.34–5.35 s per pair, with a 15.1% reduction in mean wall time. At the trial's mean non-DiT time of 3.517 s, a 10 s target leaves 6.483 s for eight DiT steps. All eight PNGs matched the control SHA-256 above. These comparisons cover the tested inputs and compiler. Check rounding again on other systems.

To reproduce a pair, build with `make -j4` and prepare the Tokyo inputs described above. Use new output names for each pair and reverse the order as shown in the table.

```bash
common=(--mode generate --ref-dir build/tokyo-1824 --width 1824 --height 1216 --steps 8)
/usr/bin/time -p ./build/qwen_image_native "${common[@]}" \
  --out-png build/control.png --json-out build/control.json
/usr/bin/time -p ./build/qwen_image_native "${common[@]}" --metal-latency-trial \
  --out-png build/trial.png --json-out build/trial.json
cmp build/control.png build/trial.png
```

`MTL_DEBUG_LAYER=1 make test-metal` compares the two paths on the M5 Max, including the INT8 codes and FP32 row scales, VAE convolution boundaries, matrix tails across a dispatch stripe and large concatenated weight uploads.

## Experiment 8 · DiT throughput

How much of the 10 s gap can better dispatch, layout and epilogues close? Build the dedicated benchmark on M5 Max. These experiments use the same Tokyo input and the opt-in path from experiment 7. The ordinary executable has no benchmark instrumentation. Use separate process runs for each mode.

```bash
make -j4 build/bench_dit_throughput
common=(--mode generate --ref-dir build/tokyo-1824 --width 1824 --height 1216 --steps 8 --metal-latency-trial)
for mode in replay rows tiles; do
    ./build/bench_dit_throughput "${common[@]}" --dit-experiment "$mode" \
      --out-png "build/$mode.png" --json-out "build/$mode.json" > "build/$mode.log"
    shasum -a 256 "build/$mode.png"
done
```

All three modes complete the unmodified denoising schedule after their probes. Each output matched the reference PNG. Their generation timers include diagnostic work. Use only the individual replay intervals for comparisons. For each block, the benchmark warms up each case once, then rotates timed cases over six runs. Each interval includes command encoding and GPU completion. Data restoration and output checks run outside the interval.

### Repeated operands

Six configurations per precision repeat one pair of input tiles for the equivalent of an 8,192×8,192×4,096 product. Depth is 4,096. Each output contributes to a checksum. The benchmark verifies every tile against CPU column sums. Small signed integer operands keep the BF16 calibration exactly representable. The highest median rates in the first sweep were 120.510 TOPS for INT8 (128×64, register output) and 63.842 TFLOPS for BF16 (64×64, threadgroup output). The second sweep reached 117.241 and 62.015 respectively.

Count a multiply and an add separately. With 8,664 image tokens and 62 text tokens, the 256 image blocks require the following work.

| Products | Eight-step work in operations | Time at the first sweep's best medians |
| --- | ---: | ---: |
| INT8 projections | 256 × 2 × 8,664 × 4,096² × (3 + 1 + 6 + 3) = 967.50 trillion | 8.028 s |
| BF16 QK and PV | 256 × 4 × 8,664 × 8,726 × 4,096 = 317.10 trillion | 4.967 s |

That gives a **12.995 s estimate** for serial products with favorable operand reuse. It excludes softmax, quantization, activation functions, other DiT work, setup, text encoding, VAE and PNG output. This extrapolation does not establish a hardware limit or measure image latency.

### Live tensors

Replay blocks 0 and 16 at denoising step 2. The full block restores the original input residual before each timed pass. The four isolated projections use frozen activations and scales from that same block. They include layout, rescaling, SwiGLU and residual stores. SDPA uses the real head-major Q, K and V. All checks of normalized queries, keys, values, SwiGLU, SDPA and block output matched byte for byte.

| Median in ms | Block 0 | Block 16 |
| --- | ---: | ---: |
| Full block | 61.442 | 65.900 |
| Duplicate control | 61.427 | 65.410 |
| Four production projections | 36.620 | 39.687 |
| MPSGraph SDPA | 24.274 | 24.889 |
| Raw 64×64 products | 36.561 | 39.132 |
| Raw 64×128 products | 32.674 | 34.913 |

The raw variants read real activations and weights and emit checksums only. The first and last tile of each product pass a CPU checksum comparison. Those variants cannot generate an image. Even the faster variant exceeds the entire per-block budget of 6.483 s / 256 = 25.32 ms before attention. The full block needs a 2.43–2.60× speedup at the sampled rates, with further allowance for prefix and other work.

## Experiment 9 · exact reuse

Could a previous-step cache avoid enough projections to close that gap? The `rows` mode checks every image token at the same block and position across the seven adjacent pairs. It compares the 4,096 INT8 codes in each QKV, attention output and gate/up row, and all 12,288 INT8 codes for MLP down. It also checks the FP32 scale when codes match. This captures even cases where one could reuse an unscaled integer dot product and apply a different scale.

The benchmark checks all 128 projection calls per step in order and copies the previous step's codes and scales into about 6.35 GiB of host memory. It synchronizes before every comparison and skips text tokens. Across 7 × 32 × 4 × 8,664 = **7,762,944** row pairs, there were **zero identical code rows**. This rules out direct reuse at those coordinates on this input. It says nothing about approximate caching, non-adjacent steps or other prompts.

## Experiment 10 · projection tiles

The raw 64×128 products in experiment 8 suggested a potential gain. Restore all output writes, keep the original weight layout and compare the existing kernels with a 64×128 generic kernel and three kernels specialized by epilogue. The specialized kernels use direct tile order. The generic 64×128 version visits up to eight adjacent token tiles together. The two production controls occupy different positions in the rotation.

An early version that multiplied the dot product by the weight scale first changed 194 of 35,487,744 BF16 query values in block 0. Multiplying both scales first changed 196 values. With reassociation disabled in the specialized kernel, multiplying the dot product by the input scale first and the weight scale last matched every tested output. The final sweep compares raw Q, K and V, the attention residual, SwiGLU and the final residual on every pass. All six cases passed in both blocks.

| Block and projection, median ms | Control | Generic 64×128 | Specialized 64×64 | Specialized 64×128 | Specialized 128×64 | Repeated control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 QKV | 17.016 | 16.758 | 16.400 | 16.611 | 16.425 | 17.092 |
| 0 Attention out | 7.155 | 7.623 | 6.341 | 6.623 | 7.235 | 6.177 |
| 0 Gate/up | 31.827 | 33.082 | 28.155 | 30.004 | 29.851 | 32.052 |
| 0 MLP down | 16.778 | 17.652 | 18.422 | 16.620 | 17.744 | 17.042 |
| 16 QKV | 17.061 | 13.614 | 15.333 | 14.294 | 14.060 | 12.643 |
| 16 Attention out | 4.865 | 5.126 | 5.129 | 5.266 | 4.947 | 5.981 |
| 16 Gate/up | 29.629 | 28.992 | 27.016 | 28.088 | 29.802 | 28.754 |
| 16 MLP down | 14.070 | 14.028 | 15.516 | 13.776 | 15.039 | 14.277 |

The GPU ran at different rates across sweeps. Compare only within each row. The two control columns show substantial variation for some projections. The 64×64 gate/up variant beat both controls in both blocks. The full-image trial below replaces only this kernel at all 256 image blocks. The benchmark checks the number of replacements on each step.

A selects `--dit-experiment control` and B selects `--dit-experiment tuned` in the dedicated executable. Both use `--metal-latency-trial`. Each run uses a fresh process, the shared file cache, the same Tokyo inputs, no warm-up and no profiling. All eight PNGs matched the reference SHA-256. Sampled peak Metal allocation stayed at 10.354 GiB.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A − B wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AB | 25.44 | 26.68 | 21.8136 | 22.7763 | −1.24 |
| BA | 32.82 | 29.17 | 28.2772 | 25.2161 | 3.65 |
| BA | 33.53 | 33.53 | 29.3548 | 28.7803 | 0.00 |
| AB | 32.82 | 32.19 | 28.6204 | 27.8921 | 0.63 |
| Mean | 31.1525 | 30.3925 | 27.0165 | 26.1662 | 0.76 |

The mean process saving was 2.44% and the mean DiT saving was 3.15%. One pair accounts for more than the entire net saving. The control slowed from 25.44 s to 32.82 s, and VAE times varied even though its code was unchanged. These four pairs do not establish a consistent gain. Keep this change in the experiment only. Do not subtract this session's savings from experiment 7's faster timings.

To repeat, use the build and `common` arguments from experiment 8. Choose a fresh output directory.

```bash
out=$(mktemp -d build/dit-pairs.XXXXXX)
for run in control-a tuned-a tuned-b control-b tuned-c control-c control-d tuned-d; do
    /usr/bin/time -p ./build/bench_dit_throughput "${common[@]}" --dit-experiment "${run%-*}" \
        --out-png "$out/$run.png" --json-out "$out/$run.json" > "$out/$run.log" 2>&1 || break
    cmp "$out/control-a.png" "$out/$run.png" || break
    grep '^real ' "$out/$run.log"
done
```

## Experiment 11 · paired gate/up

Can faster gate/up products reduce the cost of the full block without changing the output? Experiment 10 sampled two blocks, and the earlier [paired experiment](../README.md#dit-operator-and-command-buffer-experiments) interleaved 32 rows of each weight matrix. This trial interleaves 64 rows of gate and 64 rows of up for a single 64×128 product, with one barrier before SwiGLU. The two original scale vectors keep their checkpoint order. The activation scale is applied first, then the weight scale. The grouped version visits up to eight adjacent token tiles before switching weight panels.

### Matched step-two replay

The `gates` mode captures the exact INT8 codes and row scales at each of the 32 image MLPs. The `blocks` mode restores the same incoming BF16 residual for each complete block, including attention, both MLP products, quantization and residual updates. Each mode advances to the next block using the reference path. Replays cannot feed errors into later blocks. The benchmark allocates scratch space and copies the paired weights outside the timed interval. Timed intervals include host encoding and waiting for the GPU.

Each case runs an untimed pass in block 0 and four timed passes per block. The starting case rotates by block. Each rotation is paired with its reverse. The two controls run the same kernel in different positions. For each block, take the mean of the two control medians and compare each candidate's median to that reference. The table shows the median percentage reduction over 32 such comparisons and the interquartile range. The last column counts blocks where the candidate beat **both** controls.

| Scope | Candidate | Median saving | Middle 50% | Wins / 32 |
| --- | --- | ---: | ---: | ---: |
| Gate/up | Specialized 64×64 from experiment 10 | 7.62% | 6.94–8.19% | 32 |
| Gate/up | Two 64×64 products, one barrier | −0.20% | −0.81–1.43% | 9 |
| Gate/up | Two products, grouped traversal | 2.29% | 1.50–4.13% | 28 |
| Gate/up | Paired 64×128 | 13.95% | 13.00–15.14% | 32 |
| Gate/up | Paired 64×128, grouped traversal | 14.94% | 14.06–16.12% | 32 |
| Full block | Specialized 64×64 | 2.26% | 0.35–3.43% | 22 |
| Full block | Paired 64×128, grouped traversal | 3.63% | 1.67–5.68% | 26 |

All 896 isolated and 512 full-block timed executions passed the BF16 SwiGLU comparison. Full-block outputs also matched the reference residual byte for byte. The median absolute gap between duplicate controls was 0.83% for gate/up and 1.51% for the full block. Their respective reference medians were 19.084 ms and 120.487 ms. The GPU ran at different rates between these sessions. Use the comparisons within the same block, and exclude the instrumented processes from single-image latency.

### Fresh processes

Reordering the 32 layers in scratch buffers took 255.42 ms during the gate replay and 585.29 ms during the separate block replay. The `packed` experiment instead copies four disjoint groups of weight panels directly from the mapped checkpoint into the final buffer at load time. It verifies 32 weight uploads, 32 prefix projections and 256 image projections per generation. All outputs use the original eight-step schedule. On the Kyoto prompt with 157 prefix tokens, Metal API Validation ran to completion and the packed output matched the existing reference PNG (SHA-256 prefix `6111f2bb63f1d37e`).

A uses the ordinary `control` image path with the latency trial enabled. B selects `packed` with the same binary, Tokyo seed 42, a fresh process per image, shared file cache, no warm-up and no profiler. The timings include the weight upload. Each output matched the Tokyo reference PNG. The sampled peak Metal allocation was 10.354 GiB in all eight runs.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A setup (s) | B setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 33.74 | 28.72 | 27.1876 | 24.0574 | 3.4772 | 0.9477 |
| BA | 41.98 | 36.60 | 34.4761 | 31.6214 | 3.3118 | 1.1587 |
| BA | 41.70 | 39.48 | 36.1415 | 33.6720 | 1.3651 | 1.4295 |
| AB | 43.75 | 41.89 | 37.9965 | 36.6334 | 1.3166 | 1.2635 |
| Mean | 40.2925 | 36.6725 | 33.9504 | 31.4961 | 2.3677 | 1.1999 |

All four pairs favored B. The mean DiT saving was 2.4544 s (7.23%) and the mean wall saving was 3.6200 s (8.98%). Setup contributed 1.1678 s of the mean difference. In the last two pairs setup differed by less than 65 ms per pair. The average wall saving in those two was 2.04 s. Control times drifted by over 10 s, so retain this in the dedicated benchmark and avoid extrapolating the savings to the fastest run from experiment 7. Only the combined gate/up checkpoint was tested.

### Reproduction

After building the experiment 8 target, run the following from the directory with the checkpoints and prepared inputs. The analysis checks sample counts and the reference hash before reporting medians.

```bash
out=$(mktemp -d build/dit-blocks.XXXXXX)
mkdir "$out/pairs"
bin=./build/bench_dit_throughput
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --ref-dir build/tokyo-1824)
for mode in gates blocks; do
    "$bin" "${args[@]}" --dit-experiment "$mode" --out-png "$out/$mode.png" \
        --json-out "$out/$mode.json" > "$out/$mode.log" 2>&1 || break
done
for run in control-a packed-a packed-b control-b packed-c control-c control-d packed-d; do
    /usr/bin/time -p "$bin" "${args[@]}" --dit-experiment "${run%-*}" \
        --out-png "$out/pairs/$run.png" --json-out "$out/pairs/$run.json" \
        > "$out/pairs/$run.log" 2>&1 || break
done
python3 tools/analyze_dit_blocks.py "$out/gates.log" "$out/blocks.log" --pairs "$out/pairs"
```

## Experiment 12 · attention layouts and QKV fusion

This experiment starts from `packed` in experiment 11. All arms use the same W8A8 checkpoint, full-length BF16 attention, 1824×1216 Tokyo input, eight steps and latency trial. The changes apply to image blocks in `bench_dit_throughput` only. Prefix computation stays on the reference path.

### Operator comparisons

Both sweeps replay the real second step on all 32 blocks, with 8,664 queries, 8,726 keys and 32 heads of width 128. Each sweep uses the warm-up, rotated order, four timed passes, duplicate controls and per-block median comparison from experiment 11. The timings include GPU synchronization and exclude output checks. Only the reference advances the sampler. Each column below is a separate process. Positive values mean less time.

* `sdpa-sweep` measures SDPA through rotation and INT8 quantization. The control uses MPSGraph's token-major result. The new kernel reads two adjacent heads per 256-channel transform directly from head-major output, keeping one scale per 4,096 channels. Reshaping the 32 heads to four batches of eight or 32 batches of one still uses one graph call. The padding cases extend only queries to 8,704 or 8,726 rows, include the copy cost and discard extra output rows.
* `qkv-sweep` measures the INT8 projection through Q/K RMSNorm and RoPE after input quantization. Each 64×128 tile of the fused kernel covers one head. It applies the activation scale before the weight scale, rounds to BF16 and reuses the accumulator storage in threadgroup memory to normalize and rotate Q/K before writing them. The grouped version processes up to eight adjacent token tiles per weight panel.

| Stage | Candidate | Median saving 1 | Median saving 2 | Faster than both controls, out of 32 |
| --- | --- | ---: | ---: | ---: |
| SDPA | 1×32 head-major | 0.88% | 0.56% | 21 / 16 |
| SDPA | 4×8 head-major | 1.25% | 1.07% | 21 / 17 |
| SDPA | 32×1 head-major | 1.46% | 0.41% | 21 / 16 |
| SDPA | 1×32, Q padded to 8,704 | −0.39% | −0.13% | 11 / 11 |
| SDPA | 1×32, Q padded to 8,726 | −0.78% | −1.14% | 6 / 5 |
| SDPA | 4×8, Q padded to 8,704 | 0.05% | −0.02% | 11 / 14 |
| QKV | Separate 64×128 | 5.67% | 6.23% | 32 / 32 |
| QKV | Separate 64×64 | 4.00% | 3.90% | 29 / 32 |
| QKV | Fused 64×128 | 7.03% | 6.96% | 32 / 32 |
| QKV | Fused 64×128, grouped | 9.62% | 10.27% | 32 / 32 |

All 1,024 timed SDPA samples in each run matched the control's BF16 elements in token order, INT8 codes and FP32 scale bits. A deliberate corruption of the last token verified the mismatch counters. The median absolute gaps between duplicate SDPA controls were 1.20% and 0.55% at reference medians of 30.001 and 47.026 ms. The 4×8 layout gave the most consistent small saving. Padding did not help.

Six QKV cases including the controls passed every comparison of the post-RoPE Q/K and V buffers, including the K/V prefix, for 768 timed samples per run. Two other kernels using SIMD shuffles to exchange RoPE pairs changed Q and K in every block. They were excluded on the first mismatch per block. Grouped fusion saved a median 1.110 and 1.218 ms per block at reference medians of 10.980 and 11.860 ms. Duplicate controls differed by 1.00% and 0.87%.

### Matched eight-step replay

`attn-steps` keeps the text prefix cached and warms both graph layouts and the fused kernels once on step one. Each step runs all four variants on the same latent in rotating order and again in reverse. The table sums the mean of the two `forward_step` times at each step. Prefix preparation, Euler updates, the VAE and PNG writing are outside these intervals. Only the control velocity drives Euler. All 64 timed velocities matched bit for bit across 554,496 FP32 elements per step. The final PNG matched the Tokyo reference.

| Variant | Sum (s) | Saving (s) | Saving | Faster steps / 8 |
| --- | ---: | ---: | ---: | ---: |
| `packed` | 22.6655 | — | — | — |
| `sdpa-b4` | 22.6426 | 0.0229 | 0.10% | 4 |
| `qkv-fused` | 21.9323 | 0.7332 | 3.23% | 7 |
| `attn-combo` | 22.2592 | 0.4063 | 1.79% | 7 |

In a separate Metal API Validation run, `attn-combo` applied both paths to all 256 image blocks on Kyoto with 157 prefix tokens. Its PNG matched the Kyoto reference (SHA-256 prefix `6111f2bb63f1d37e`). These checks cover two prompts on the M5 Max.

### Fresh processes

A selects `packed` and B adds only grouped QKV fusion with `qkv-fused`. The SDPA layout stays token-major. The same benchmark executable runs each image with a shared OS file cache, no profiling and no warm-up. Wall time includes startup through PNG output and process exit. All eight PNGs matched the Tokyo control byte for byte, and all sampled peak Metal allocations were 10.354 GiB.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A setup (s) | B setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 26.28 | 24.51 | 22.5707 | 20.7142 | 0.8653 | 0.8541 |
| BA | 28.56 | 24.48 | 23.9810 | 20.7404 | 0.9197 | 0.8536 |
| BA | 28.60 | 28.87 | 24.7154 | 23.9553 | 0.8618 | 1.7159 |
| AB | 27.66 | 27.24 | 23.4945 | 23.3438 | 0.8513 | 0.8917 |
| Mean | 27.7750 | 26.2750 | 23.6904 | 22.1884 | 0.8745 | 1.0788 |

B reduced mean wall time by 1.50 s (5.40%) with three wins, and mean DiT time by 1.502 s (6.34%) with four wins. The second pair accounts for 4.08 s of the 6.00 s total wall saving. In the third pair B spent 0.8541 s more in setup, offsetting a 0.7601 s DiT improvement. The spread in process timings and the smaller matched-step saving limit how much of the difference we can attribute to the new kernel.

Keep grouped fusion for further testing in the benchmark. Retain token-major MPSGraph for the next baseline. At B's mean non-DiT time of 4.087 s the ten-second goal leaves 5.913 s for all eight steps, about 23.1 ms per image block including a share of the rest of DiT. The measured average is 86.7 ms. Further changes to SDPA layout alone are unlikely to close that gap.

### Reproduction

Build `make -j4 build/bench_dit_throughput` and run from the directory with the checkpoints and prepared inputs. The analyzer checks experiment settings, coverage and PNG hashes. Use only the fresh processes for end-to-end latency.

```bash
set -e
out=$(mktemp -d build/dit-attention.XXXXXX)
mkdir "$out/pairs"
bin=./build/bench_dit_throughput
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --ref-dir build/tokyo-1824)
for run in sdpa-sweep-1 sdpa-sweep-2 qkv-sweep-1 qkv-sweep-2 attn-steps-1; do
    "$bin" "${args[@]}" --dit-experiment "${run%-*}" --out-png "$out/$run.png" \
        --json-out "$out/$run.json" > "$out/$run.log" 2>&1
done
for run in packed-a qkv-fused-a qkv-fused-b packed-b qkv-fused-c packed-c packed-d qkv-fused-d; do
    /usr/bin/time -p "$bin" "${args[@]}" --dit-experiment "${run%-*}" \
        --out-png "$out/pairs/$run.png" --json-out "$out/pairs/$run.json" \
        > "$out/pairs/$run.log" 2>&1
done
python3 tools/analyze_sdpa.py "$out"/*.log --pairs "$out/pairs" --trial qkv-fused
```

## Experiment 13 · INT8 projection stores

Can the INT8 matrix products feed the output operations more efficiently? Start from experiment 12's `qkv-fused`, including the paired gate/up weights from experiment 11, token-major BF16 attention and the latency trial. Use the same Tokyo inputs, M5 Max, 1824×1216 and eight steps. Only `bench_dit_throughput` includes these new modes. All keep INT8 multiplications, INT32 accumulation, FP32 scales and BF16 outputs.

### Operator replays

All four sweeps run in the second step across all 32 image blocks. Each trial uses the same live quantized inputs, scales and weights as its two reference dispatches. For residual projections the harness restores the entire incoming BF16 residual before each sample. For gate/up and the QKV vector sweep it fills the trial output with a sentinel before each sample, preserving the K/V prefix. It checks every output byte after GPU completion. Copies and checks are outside the measured intervals. Only the original control drives generation.

Each kernel warms once in block zero, then runs four times per block in the rotated and reversed order from experiment 11. For each block the reference time is the mean of the two control medians. Each percentage below is the median relative time saved over the 32 blocks, with negative values indicating a slowdown. Absolute timings vary between processes. The sweeps were developed in sequence, so the early probes and the final combined binary have different kernel inventories.

* `i8-sweep` compares threadgroup storage and direct access to cooperative tensor accumulator elements in registers. The latter uses the tensor's multidimensional indices for each store. At 64×128 and four SIMD groups, direct register output saved 5.70% and 4.73% in the attention projection but cost 5.58% and 4.69% in MLP down. The 128×256 and 256×128 register variants slowed both. Threadgroup storage with eight adjacent token tiles per weight panel gave the more useful starting point. The specialized 64×64 attention projection saved 5.88% and 4.73%, and 64×128 down saved 2.87% and 2.00%.
* `i8-gates` keeps the interleaved 64+64 weight panels. Reducing four SIMD groups to two increased median gate/up time by 87.15%. Increasing to eight cost 3.92%. Changing the number of token tiles per panel or fixing the depth at compile time gave no saving. Assigning each thread two adjacent channels saved 0.90%.
* `i8-refine` compares panel heights and groups of two, four or eight adjacent channels per thread. Each thread applies the activation scale first, then the weight scale. Image attention output uses a 64×64 tile. MLP down and paired gate/up use 64×128 tiles. The width controls how many adjacent channels a thread handles after multiplication. It leaves the quantization group size and precision unchanged.
* `i8-qkv` uses two copies of experiment 12's grouped fused QKV kernel as controls. It tests adjacent channels in the INT32-to-BF16 conversion while retaining the Q/K reduction order, RoPE and intermediate BF16 rounding. The six variants increased elapsed time by 4.92–5.92%. Keep the original grouped kernel for QKV.

| Projection | 2 channels, savings by run | 4 channels, savings by run | 8 channels, savings by run | 4 channels beat both controls, out of 32 |
| --- | ---: | ---: | ---: | ---: |
| Attention out | 9.01%, 8.95% | 11.00%, 10.51% | 9.88%, 8.84% | 30, 31 |
| Gate/up | 1.18%, 1.57% | 1.44%, 1.59% | 1.00%, 1.41% | 22, 23 |
| MLP down | 4.46%, 4.69% | 5.63%, 6.47% | 5.23%, 6.30% | 32, 32 |

The two refinement runs had median absolute differences between duplicate controls of 2.34% and 1.73% for attention out, 1.39% and 1.25% for gate/up, and 0.82% and 0.95% for MLP down. The gate/up gain is near this variation. Summing the three isolated projection medians within each block gave median savings of 1.3563 ms and 1.4780 ms. These intervals exclude the rest of the block. All 15,104 timed samples across the six sweeps passed their output comparisons, including the partial final tile. The sweep PNGs matched the Tokyo control.

### Combined kernels

`i8-tuned` uses four adjacent channels for attention output, gate/up and MLP down with four SIMD groups and eight token tiles per weight panel. Prefix computations stay unchanged. An independent Kyoto run with 157 prefix tokens under Metal API Validation confirmed 512 image residual projections, 256 image gate/up operations and 256 fused QKV calls. The PNG matched the Kyoto reference byte for byte.

The `i8-steps` mode compares the candidate and `qkv-fused` on identical latent inputs. Each step runs in both orders with alternating starting positions. Both variants warm on the first step. Only the reference velocity advances Euler. All 64 timed passes across two processes reproduced the 554,496 FP32 velocity values per step bit for bit. Both final PNGs matched. Summing the two-pass means across eight steps excludes warm-up, prefix preparation, Euler and output processing.

| Matched steps | `qkv-fused` (s) | `i8-tuned` (s) | Saving | Faster steps / 8 |
| --- | ---: | ---: | ---: | ---: |
| Before the fresh pairs | 25.3260 | 25.4860 | −0.63% | 4 |
| After the fresh pairs | 25.9799 | 25.3498 | 2.43% | 5 |

### Fresh processes

A uses `qkv-fused` from experiment 12 and B uses `i8-tuned`. Both run the same final benchmark binary with the same weights, input files, shared OS file cache and latency flag, without profiling or warm-up. Each wall time covers startup through PNG output and process exit. All eight PNGs matched the Tokyo control byte for byte. Each run reported a sampled peak Metal allocation of 10.354 GiB.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A setup (s) | B setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 24.92 | 25.95 | 21.1508 | 21.8433 | 0.8756 | 1.0375 |
| BA | 26.49 | 25.80 | 22.5089 | 21.9496 | 0.8575 | 0.8810 |
| BA | 29.26 | 27.72 | 25.2558 | 23.6005 | 0.9639 | 0.8786 |
| AB | 27.89 | 28.21 | 23.9247 | 24.1355 | 0.8670 | 0.9015 |
| Mean | 27.1400 | 26.9200 | 23.2101 | 22.8822 | 0.8910 | 0.9246 |

B averaged 0.22 s less wall time (0.81%) and 0.3278 s less DiT time (1.41%). **The first process in each pair was faster in all four pairs**, including both orders. The average difference between the first and second processes was 0.895 s. Both variants won twice. Keep the changes in the benchmark, as these results do not establish a repeatable improvement in full-image latency.

With B's mean non-DiT time of 4.038 s, reaching 10 s would leave 5.962 s for the eight DiT steps, or about 23.3 ms per block including a share of the prefix and all other DiT work. Experiment 8 measured 32.67–34.91 ms for four raw INT8 products alone in another session. Changing how threads write the output cannot account for the full gap at those rates.

### Reproduction

Build `make -j4 build/bench_dit_throughput` and run from the checkout with the checkpoints and prepared Tokyo inputs. `i8-sweep`, `i8-gates`, `i8-refine`, `i8-qkv` and `i8-steps` include replay work. Use `qkv-fused` and `i8-tuned` for fresh-process comparisons.

```bash
set -e
out=$(mktemp -d build/dit-int8.XXXXXX)
mkdir "$out/pairs"
bin=./build/bench_dit_throughput
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --ref-dir build/tokyo-1824)
for run in i8-sweep-1 i8-sweep-2 i8-gates-1 i8-refine-1 i8-refine-2 i8-qkv-1 i8-steps-1; do
    "$bin" "${args[@]}" --dit-experiment "${run%-*}" --out-png "$out/$run.png" \
        --json-out "$out/$run.json" > "$out/$run.log" 2>&1
done
for run in qkv-fused-a i8-tuned-a i8-tuned-b qkv-fused-b i8-tuned-c qkv-fused-c qkv-fused-d i8-tuned-d; do
    /usr/bin/time -p "$bin" "${args[@]}" --dit-experiment "${run%-*}" \
        --out-png "$out/pairs/$run.png" --json-out "$out/pairs/$run.json" \
        > "$out/pairs/$run.log" 2>&1
done
"$bin" "${args[@]}" --dit-experiment i8-steps --out-png "$out/i8-steps-2.png" \
    --json-out "$out/i8-steps-2.json" > "$out/i8-steps-2.log" 2>&1
python3 tools/analyze_sdpa.py "$out"/*.log --pairs "$out/pairs" --trial i8-tuned
```

## Experiment 14 · exact INT8 deltas

Can a smaller unit of reuse recover enough integer products to help when whole rows never repeat in experiment 9? Both probes use the ordinary W8A8 projections with `--metal-latency-trial`, 1824×1216 and eight steps on M5 Max. They leave the sampler on the original computation. Their process times include inspection or replay work and cannot measure generation latency.

### Where exact reuse is possible

`delta` scans the quantized inputs of QKV, attention output, gate/up and MLP down across all 32 image blocks. It compares each token with its previous step and separately with its left and upper neighbors in the current 114×76 grid, excluding boundaries. The Metal pass counts equal aligned groups from 1 to 256 codes and tests signed differences in 16 bits. An independent scalar check covers the first valid row, row 4,097 and the last row of each comparison. The probe retains 6.35 GiB of previous codes for one step.

Each input supplied 47,695,527,936 pairs of codes across seven step transitions. Neither had an equal full row out of 7,762,944 or an equal 64-token × 128-channel tile out of 5,849,088, including partial tiles of 24 tokens. Each 128-code match occurred in attention output. Block zero accounted for 61,804 of 61,805 matches on Tokyo and 62,642 of 62,645 on Kyoto, out of 372,621,312 groups per input.

The percentages below weight each input group by how many multiply-accumulates (MACs) it contributes. The four output widths are 12,288, 4,096, 24,576 and 4,096. MLP down also has three times the input depth. The estimates allow skipping every matching group independently at zero overhead. The first step contributes no temporal savings and is excluded from the temporal denominator.

| Input | Temporal, single code | Temporal, 4 codes | Temporal, 128 codes | Left, 128 codes | Above, 128 codes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tokyo, 62 prefix tokens | 3.2773% | 0.02747% | 0.00766% | 0.00112% | 0.00111% |
| Kyoto, 157 prefix tokens | 3.3153% | 0.02665% | 0.00776% | 0.00120% | 0.00122% |

Across steps, 3,602,837 differences on Tokyo and 3,542,197 on Kyoto exceeded signed INT8 range. These affected 6.98% and 7.01% of rows. Only 5,538 and 2,974 whole tiles, respectively, fit in signed INT4, under 0.1% on each input.

### Matched attention output replay

`delta-replay` samples blocks 0, 16 and 31 on all seven transitions. The cache holds the last INT8 codes and the exact INT32 product for each sampled block (169.22 MiB per block). Reconstruct the new product as `X_prev W + (X_now − X_prev) W`. A row with any difference outside [−128, 127] uses a full product of its current codes. Apply current activation and weight scales, gating and residual rounding after reconstruction.

* `dense` multiplies all differences with a 64×64 output tile and updates the cache.
* `prefix` also buckets token rows by the length of their unchanged leading groups, gathers them and skips the common prefix of each tile. The last tile uses the remaining 24 rows.
* `ranked` estimates the match frequency of each 128-channel group on the first transition. It permutes the input and weight channels together and uses that fixed ordering for steps 3–8. Each sampled block adds 16 MiB of permuted weights.

The synchronized times include difference encoding, history updates, multiplication, scale conversion and the residual write. Grouped paths include CPU bucketing, the synchronization it needs and GPU gathering. Allocation, restoring the incoming residual, verification and one-time calibration are outside these intervals. Each case runs four times in rotating and reversed order. The reference per step and block averages the medians of two copies of the ordinary projection. Percent changes are medians of matched ratios across 18 step/block pairs per process, excluding calibration step 2. Positive values mean slower.

| Run in execution order | Control (ms) | Dense delta | Prefix | Ranked | Duplicate control gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tokyo 1 | 4.1492 | +19.56% | +38.02% | +37.82% | 2.53% |
| Kyoto 1 | 4.2058 | +20.76% | +48.76% | +42.68% | 2.33% |
| Kyoto 2 | 4.2773 | +21.92% | +53.06% | +44.63% | 2.50% |
| Tokyo 2 | 4.3862 | +20.65% | +51.15% | +44.75% | 2.46% |

None of the three candidates beat both controls in any of the 72 held-out comparisons per candidate. Calibration took an additional 1.64–5.64 ms per sampled block. In the natural order the grouped path skipped nothing. Ranking omitted 28,288 of 4,990,464 row groups on Tokyo and 29,120 on Kyoto across the 18 samples per run. All savings came from block zero, with a maximum at step 6 of 7,792/277,248 (2.81%) and 8,560/277,248 (3.09%) respectively.

Each of the 1,008 timed candidate passes on real data (four processes × 21 samples × three cases × four repeats) matched all 35,487,744 direct INT32 products and every BF16 residual element. A separate self-test exercises overflow, partial and complete skips, including the tail. The scans and replays reproduced both control PNGs byte for byte. This verifies the original sampling trajectory and the sampled projection outputs. The candidates were never substituted for full-image generation.

### Synthetic prefixes

After the real replays, change the previous codes only, keeping step 8 block 31, the current input and the expected output fixed. Every row shares exactly the chosen number of leading groups. One byte changes by one in each remaining group. This removes overflow and fragmentation and measures the same `prefix` implementation with two controls. Synthetic cache preparation is outside the timer. Each point below counts how often the grouped projection beat both controls in four processes.

| Share of K omitted | 0% | 12.5% | 25% | 37.5% | 50% | 62.5% | 75% | 87.5% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wins out of four | 0 | 0 | 0 | 0 | 2 | 4 | 3 | 4 | 4 |

At 62.5% the grouped path saved 18.45–25.84%. Variation at 50% and 75% precludes an exact crossover estimate. Even the best real layer fell far short of the first point with any wins. Keep the experiment in the benchmark. No change to ordinary generation or claimed reduction in time to PNG.

### Reproduction

Use `make -j4 build/bench_dit_throughput` on the checkout with checkpoints and the prepared Tokyo input. Keep the JSON and PNG next to each log. For the second fixture use `build/kyoto-fox-wagasa-semi-realistic` as the reference directory and pass `--fixture kyoto` to the analyzer.

```bash
set -e
out=$(mktemp -d build/dit-delta.XXXXXX)
bin=./build/bench_dit_throughput
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --ref-dir build/tokyo-1824)
for run in delta-1 delta-replay-1 delta-replay-2; do
    "$bin" "${args[@]}" --dit-experiment "${run%-*}" --out-png "$out/$run.png" \
        --json-out "$out/$run.json" > "$out/$run.log" 2>&1
done
python3 tools/analyze_dit_delta.py "$out/delta-1.log" "$out"/delta-replay-*.log
```

## Experiment 15 · cross-step DiT cache

Experiment 14 found too little exact reuse in the quantized inputs. This benchmark measures what happens if we allow approximate reuse in the live sampler. It keeps 1824×1216, W8A8, BF16 attention, eight Euler updates and the original nine sigmas on M5 Max. A complete image pass uses experiment 12's `qkv-fused` kernel and packed gate/up. Text prefix computation stays unchanged. All variants are confined to `bench_dit_throughput`.

### What gets reused

Step numbers in the experiment name are one-based. For example, `cache-v-45` reuses the last fresh velocity on updates 4 and 5. A cached update still advances the latent, so the next fresh computation sees the modified trajectory. Reused whole steps reduce the number of network evaluations. They do not preserve eight full DiT evaluations.

| Mode | Behavior at a selected step |
| --- | --- |
| `cache-probe` | Run all blocks and measure prediction error on the reference trajectory. |
| `cache-v-4` | Keep the last FP32 velocity in place and skip 32 image blocks. |
| `cache-x-4` | Extrapolate in sigma from the two latest fresh velocities. No reuse in steps 1 or 2. |
| `cache-c-4` | Hold the latest velocity and correct the accumulated latent error at the next refresh. Step 8 must be fresh. |
| `cache-r4-4` | Recompute four blocks on each end and add the cached change across the middle 24 blocks to the current span input. Also accepts 1, 8 or 12 blocks per end. |

The residual path saves a BF16 span input and the FP32 difference between the span output and input. These buffers occupy 203.06 MiB. The Metal apply kernel adds the difference to the current input, rounds to BF16 and continues at the original block index with the current modulation. The final projection is fresh. Capture runs only if the next step needs it. The benchmark checks the actual QKV block order, the number of gate/up projections, all 32 prefix blocks, the cache source and finite output velocities.

For the corrected path, let `a` and `b` be the fresh steps bracketing the reused steps. Once the fresh velocity at `b` is available, add the following correction to the latent before its ordinary Euler update.

```text
sum over a < i < b of (sigma[i+1] - sigma[i]) * (sigma[i] - sigma[a]) / (sigma[b] - sigma[a]) * (v[b] - v[a])
```

This is a retrospective linear interpolation of the missing velocities. It uses the new velocity computed from the approximate latent. It cannot recover the exact trajectory. No future reference value enters generation.

### Selecting steps

For each step on the full trajectory, the probe computes the RMS of the one-update latent error, `abs(dt) * RMS(v[step] - v[step-1])`, across 554,496 elements. Both probe PNGs matched their controls byte for byte. The second fixture has 157 prefix tokens, compared with 62 on Tokyo.

| Step | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokyo | 0.01181 | 0.00826 | 0.00437 | 0.00497 | 0.01309 | 0.04912 | 0.15463 |
| Kyoto | 0.01470 | 0.00814 | 0.00490 | 0.00505 | 0.01214 | 0.04564 | 0.14913 |

Steps 4 and 5 had the smallest local errors. Linear extrapolation at step 4 increased the error to 0.01102 on Tokyo and 0.01083 on Kyoto. The ranking can change after the remaining network evaluations and VAE decode. We therefore compare the final PNGs, using the repository's non-overlapping 8×8 luminance SSIM, straight 8-bit RGB PSNR and mean absolute error (MAE). Alpha is measured separately.

### Live generation on Tokyo

Each row below represents the final PNG after all eight updates. All approximations changed the image. The two steps with the lowest local predictor error did not automatically give the closest final PNG.

| Mode | Image block calls | RGB PSNR (dB) | Luma SSIM | RGB MAE |
| --- | ---: | ---: | ---: | ---: |
| `cache-v-4` | 224 | 30.19 | 0.9771 | 2.201 |
| `cache-x-4` | 224 | 26.48 | 0.9525 | 3.967 |
| `cache-r4-4` | 232 | 30.31 | 0.9777 | 2.181 |
| `cache-r12-4` | 248 | 31.04 | 0.9812 | 1.919 |
| `cache-v-5` | 224 | 32.63 | 0.9828 | 1.892 |
| `cache-v-6` | 224 | 33.13 | 0.9834 | 1.987 |
| `cache-v-7` | 224 | 30.50 | 0.9537 | 3.249 |
| `cache-v-8` | 224 | 26.28 | 0.8341 | 5.495 |
| `cache-c-4` | 224 | 31.93 | 0.9851 | 1.610 |
| `cache-c-5` | 224 | 33.11 | 0.9849 | 1.678 |
| `cache-c-6` | 224 | 33.66 | 0.9860 | 1.735 |
| `cache-v-45` | 192 | 26.01 | 0.9404 | 4.356 |
| `cache-c-45` | 192 | 26.40 | 0.9460 | 3.951 |
| `cache-c-46` | 192 | 29.24 | 0.9683 | 2.820 |
| `cache-v-234567` | 64 | 14.73 | 0.5784 | 23.172 |

On Tokyo, correction improved SSIM at steps 4, 5 and 6 relative to holding the velocity. Applying two corrections with a fresh step between them worked better than correcting two consecutive hits together. The final step is sensitive to stale velocities, including alpha (37.29 dB for `cache-v-8` versus 75.18 dB for `cache-c-6`).

### Independent fixture and timing

Kyoto, using the same cache settings without refitting, gave the following full PNG comparisons.

| Mode | RGB PSNR (dB) | Luma SSIM | RGB MAE |
| --- | ---: | ---: | ---: |
| `cache-c-4` | 32.86 | 0.9803 | 1.571 |
| `cache-c-5` | 38.89 | 0.9923 | 0.916 |
| `cache-c-6` | 38.35 | 0.9891 | 1.168 |
| `cache-v-234567` | 16.97 | 0.6242 | 18.508 |

We selected `cache-c-5` for a fresh timing comparison because it led the three single-step corrections on Kyoto and stayed close to the highest SSIM on Tokyo. Both fixtures informed this choice. Two prompts cannot establish general visual equivalence.

All process comparisons include launch, model preparation, eight Euler updates, VAE decode, PNG writing and process exit. No model warm-up or profiler was enabled. An initial Tokyo sweep had large drift. The two `qkv-fused` controls took 54.71 and 29.66 s, including 7.68 and 0.92 s of model preparation. Two runs of `cache-c-4` took 37.83 and 27.56 s but produced identical PNG files. These sweep times do not give an isolated estimate of the speedup. Only `/usr/bin/time -p` results are included in process comparisons. Other launches were used for quality checks and synchronized DiT times only. DiT time always comes from the synchronized model timer and includes cache updates and checks.

The following two fresh-process pairs on Tokyo used the same executable and `/usr/bin/time -p`. A is `qkv-fused`. B is `cache-c-5`. The two A outputs matched the original Tokyo reference. The two B outputs matched each other and the exploratory step-5 correction.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A setup (s) | B setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 37.18 | 36.04 | 32.2503 | 30.3976 | 0.8485 | 1.6351 |
| BA | 45.87 | 35.86 | 39.0035 | 30.0311 | 1.5858 | 1.5199 |
| Mean | 41.525 | 35.950 | 35.6269 | 30.21435 | 1.21715 | 1.5775 |

An earlier pair in each order recorded 31.7868 vs. 26.7399 s and 21.5826 vs. 24.7468 s for the synchronized DiT stage alone (A vs. B). The direction changed between those pairs. A single skipped pass saves 32 of 256 image blocks, but the measured process effect varies with the run. These timings are evidence for this machine and these inputs only.

The stress test `cache-v-234567` produced a Tokyo PNG in 9.98 s including 4.4796 s of DiT. Only steps 1 and 8 computed fresh velocities. The figure, umbrella and background signs lost detail. Repeating the stress test reproduced the same damaged image. No tested schedule met both the time and fidelity goals. Leave the full eight-evaluation path unchanged.

### Reproduction

Run from a checkout containing the Metal checkpoints and prepared fixtures. The following example compares the Tokyo control and candidates. For Kyoto use `build/kyoto-fox-wagasa-semi-realistic` and its corresponding control. Keep each log beside its JSON and PNG. The analyzer requires NumPy and Pillow.

```bash
set -e
make -j4 build/bench_dit_throughput
out=$(mktemp -d build/dit-cache.XXXXXX)
bin=./build/bench_dit_throughput
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --ref-dir build/tokyo-1824)
for mode in qkv-fused cache-probe cache-v-4 cache-x-4 cache-r4-4 cache-r12-4 cache-c-4 \
            cache-v-5 cache-c-5 cache-v-6 cache-c-6 cache-v-7 cache-v-8 cache-v-45 cache-c-45 \
            cache-c-46 cache-v-234567; do
    /usr/bin/time -p "$bin" "${args[@]}" --dit-experiment "$mode" --out-png "$out/$mode.png" \
        --json-out "$out/$mode.json" > "$out/$mode.log" 2>&1
done
python3 tools/analyze_dit_cache.py "$out/qkv-fused.png" "$out"/*.log --json-out "$out/results.json"
```

## Experiment 16 · spatial DiT token merging

Experiment 15 reduced network evaluations. Here each run keeps all eight evaluations and 256 image blocks but varies the number of image rows within each block. The M5 Max control is `qkv-fused` with packed gate/up, 1824×1216 W8A8, BF16 attention, wide down, native VAE mid attention, all five MPS upsamplers, the latency trial and no warm-up. The normal generator has no token merging path.

### Spatial grouping and restoration

`tokens-METHOD-EDGE-STEPS` selects a contiguous span with `EDGE` full blocks at each end (0, 1, 4, 8 or 12). Step digits increase from 1 to 8. For example, `tokens-pair-4-456` changes the middle 24 blocks at steps 4, 5 and 6. All methods keep the text prefix intact. The 114×76 image grid contains 2,166 disjoint 2×2 cells.

| Method | Rows per affected projection | Grouping within a cell |
| --- | ---: | --- |
| `id` | 8,664 | Copy in raster order, including rotation tables, and restore full rows. |
| `grid` | 4,332 | Two horizontal pairs. |
| `pair` | 4,332 | Select horizontal or vertical pairs by the sum of the two cosine similarities. |
| `near` | 6,498 | Merge the most similar horizontal or vertical pair and keep both remaining rows. |
| `quad` | 2,166 | Average the four rows. |
| `mlp`, `mlpnear` | 4,332 or 6,498 | Repeat `pair` or `near` for each MLP after full attention. |

The pack kernel averages the BF16 features in FP32 and stores BF16 representatives. Similarity uses all 4,096 input channels. For attention, the code averages rotary phases on the unit circle. It uses one key per representative, so the attention weights can shift relative to text and to unmerged positions. After the selected span, each original row receives the change in its representative. Singletons copy the output exactly. The MLP-only paths repeat grouping and restoration for each affected block, avoiding changes to attention length at the cost of additional memory traffic.

A separate synthetic test covers all four best-edge choices, checks the expected owner of each position, checks per-channel means and rotary phases, and verifies reconstruction after adding a known residual. The generation path verifies all 32 QKV and gate/up row counts per step, the final grouping in each selected step, finite output velocities and paired prefix coverage. The analyzer reconstructs expected totals from the schedule and checks repeated PNG hashes.

We count image projection products in units of 4096² multiply-accumulates. Each attention row contributes four units (QKV and output), each MLP row nine (gate/up and down). The reduction is `1 - (4*qkv_rows + 9*mlp_rows)/(13*256*8664)`. This excludes attention scores, normalization, packing, restoration, text and VAE. The time saved must be measured separately.

### Single-step quality

Both identity passes through the middle 24 blocks at all eight steps reproduced the respective Tokyo and Kyoto PNG byte for byte. Here are the final Tokyo PNGs after changing just step 5. PSNR and MAE use RGB, SSIM uses non-overlapping 8×8 luma blocks.

| Method, edge 4 | Projection reduction | PSNR (dB) | SSIM | MAE |
| --- | ---: | ---: | ---: | ---: |
| `grid` | 4.69% | 30.57 | 0.9734 | 2.450 |
| `pair` | 4.69% | 32.64 | 0.9813 | 2.001 |
| `near` | 2.34% | 33.09 | 0.9861 | 1.672 |
| `quad` | 7.03% | 29.84 | 0.9678 | 2.895 |
| `mlp` | 3.25% | 31.04 | 0.9780 | 2.172 |
| `mlpnear` | 1.62% | 36.23 | 0.9925 | 1.170 |

Adaptive orientation improved similarity at the same projection count as horizontal pairs. Keeping full attention helped when merging just one pair per cell. When merging two pairs per cell, repeating the grouping before each MLP reduced similarity compared with the shared span.

### Extending the schedule

The single-step MLP-only winner on Tokyo also gave 40.33 dB, 0.9917 SSIM and 0.866 MAE on Kyoto. Extending it to three steps reduced similarity on both fixtures. The table includes the same test with shared representatives across attention and MLP.

| Mode | Projection reduction | Tokyo PSNR | Tokyo SSIM | Kyoto PSNR | Kyoto SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tokens-mlpnear-4-5` | 1.62% | 36.23 | 0.9925 | 40.33 | 0.9917 |
| `tokens-mlpnear-4-456` | 4.87% | 29.54 | 0.9680 | 31.27 | 0.9593 |
| `tokens-near-4-456` | 7.03% | 25.74 | 0.9376 | 27.95 | 0.9406 |
| `tokens-pair-4-456` | 14.06% | 26.58 | 0.9352 | — | — |

### Matched process timings

All process times use `/usr/bin/time -p` from a fresh launch through setup, computation, PNG output and exit. The first Tokyo sweep opened and closed with `qkv-fused` controls of 49.09 s and 38.61 s. Their setup times alone were 3.84 s and 1.01 s. We therefore repeated the most faithful Tokyo candidate with a fresh pair in each order. A is `qkv-fused`. B is `tokens-mlpnear-4-5`. All runs used the same executable. The controls reproduced the reference and the B runs reproduced the initial B image.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A setup (s) | B setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 43.53 | 38.13 | 36.6039 | 30.9302 | 2.1496 | 2.9812 |
| BA | 38.34 | 39.77 | 31.7635 | 34.1667 | 1.9140 | 0.9671 |
| Mean | 40.94 | 38.95 | 34.1837 | 32.5485 | 2.0318 | 1.9741 |

B finished 5.40 s earlier in AB and 1.43 s later in BA. In the first B run the affected step took 3.5655 s against 3.7375 s for the mean of its two neighbors. In the second it took 4.4849 s against 4.0493 s. These neighboring steps only provide a local measure of timing variation. With just 1.62% fewer projection products and a different relative result in each B run, these process timings cannot establish a repeatable speedup.

### Stress tests

The two 56.25% schedules each use 970,368 QKV and 970,368 MLP rows across eight steps. Keeping steps 1 and 8 at full length retained more structure on Tokyo than keeping the first and last four blocks at full length in every step. Both lost substantial detail. Each process time is a single observation unless two are shown.

| Mode | Projection reduction | Wall (s) | DiT (s) | RGB PSNR | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tokens-quad-4-12345678` | 56.25% | 17.67 | 12.5744 | 15.25 | 0.5811 |
| `tokens-quad-0-234567` | 56.25% | 16.46 | 11.4800 | 15.90 | 0.6374 |
| `tokens-quad-0-1234567` | 65.63% | 14.55 | 8.6635 | 14.85 | 0.6157 |
| `tokens-quad-0-2345678` | 65.63% | 15.53 | 9.4772 | 14.92 | 0.3436 |
| `tokens-quad-0-12345678` | 75.00% | 10.77 / 10.91 | 5.1156 / 5.8905 | 14.18 | 0.3379 |

At a fixed 65.625% reduction, preserving the last step gave much higher luma SSIM than preserving the first, even though RGB PSNR was slightly lower. The last step also improved alpha PSNR from 44.67 dB to 69.48 dB. When all steps were compressed the PNG was covered in colored speckles, obscuring the face and umbrella. Both runs of this extreme schedule produced identical output. Neither run met 10 s. None of the reduced-row schedules reproduced the reference. These results cover two inputs only. Keep the full grid for normal generation.

### Reproduction

Build from a checkout with the prepared fixtures and checkpoints. Run the tests with Metal validation and leave it disabled for timings. Keep each PNG, JSON and log together. Use Python with NumPy and Pillow for analysis.

```bash
set -e
make -j4 build/bench_dit_throughput build/metal_test_dit_tokens
MTL_DEBUG_LAYER=1 ./build/metal_test_dit_tokens
out=$(mktemp -d build/dit-tokens.XXXXXX)
bin=./build/bench_dit_throughput
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial)
run_one() {
    /usr/bin/time -p "$bin" "${args[@]}" --ref-dir "$fixture" --dit-experiment "$2" \
        --out-png "$out/$1.png" --json-out "$out/$1.json" > "$out/$1.log" 2>&1
}
fixture=build/tokyo-1824
for mode in qkv-fused tokens-id-4-12345678 tokens-{grid,pair,near,quad,mlp,mlpnear}-4-5 \
            tokens-{mlpnear,near,pair}-4-456 tokens-quad-4-12345678 \
            tokens-quad-0-{234567,1234567,2345678,12345678}; do
    run_one "t-$mode" "$mode"
done
run_one t-ab-a qkv-fused
run_one t-ab-b tokens-mlpnear-4-5
run_one t-ba-b tokens-mlpnear-4-5
run_one t-ba-a qkv-fused
python3 tools/analyze_dit_cache.py "$out/t-qkv-fused.png" "$out"/t-*.log --json-out "$out/tokyo.json"
fixture=build/kyoto-fox-wagasa-semi-realistic
for mode in qkv-fused tokens-id-4-12345678 tokens-mlpnear-4-5 tokens-{mlpnear,near}-4-456; do
    run_one "k-$mode" "$mode"
done
python3 tools/analyze_dit_cache.py "$out/k-qkv-fused.png" "$out"/k-*.log --json-out "$out/kyoto.json"
```

## Experiment 17 · cross-step compensation for merged tokens

Experiment 16 lost detail when neighboring image tokens shared one update across a span of DiT blocks. Here we restore differences between those positions from a previous full step. The M5 Max benchmark still uses W8A8, BF16 attention, `qkv-fused`, packed gate/up, 1824×1216, the original noise schedule, eight evaluations, wide down, all MPS upsampling stages and native VAE mid attention. Only the dedicated cache control skips any image blocks. The ordinary generator remains unchanged.

### Reusing differences within a group

Use `tokens-CORRECTION-METHOD-EDGE-STEPS` with the spatial methods from experiment 16. Both ends of the eight-step schedule stay full. For example, `tokens-detail-quad-4-46` saves the change across the middle 24 blocks on step 3 for use on step 4, then refreshes it on step 5 for use on step 6. Consecutive compressed steps read the same last full change. Group membership comes from the current step, even for adaptive pairs.

Let `p[i]` be the last full step's output minus input at position `i` across the selected span. Let `m` be its mean over the current group, `c` the change in the current compact representative, and `x[i]` the current full-grid input. At restoration, the kernel computes the following expression for each channel of each merged member.

```text
out[i] = BF16(x[i] + (1 - update) * m + update * c + detail * (p[i] - m))
```

| Correction | Detail | Update | Effect |
| --- | ---: | ---: | --- |
| Omitted (experiment 16) | 0 | 1 | Broadcast the current representative change. |
| `half` | 0.5 | 1 | Add half the saved within-group differences. |
| `detail` | 1 | 1 | Add the full within-group differences. |
| `blend` | 1 | 0.5 | Also average the old and new group changes. |
| `hold` | 1 | 0 | Use only the saved change. This is a diagnostic for `quad` groups. |

Singletons copy the current output directly. The benchmark saves a BF16 input and an FP32 difference (203.06 MiB together) only when a compressed run follows. All steps in a run read the same two buffers without a second model pass. The Metal kernel assigns each group and channel to a single thread. This avoids overlapping writes for repeated members in a pair. The diagnostic `hold` still computes and discards the compact output, so use `cache-r4-5` to measure the cost of reusing the saved change alone.

### Checks

The Tokyo control, `tokens-detail-id-4-456` and the original W8A8 PNG matched byte for byte. The `tokens-hold-quad-4-5` PNG matched `cache-r4-5`. The synthetic Metal tests compare full-grid outputs to independent CPU arithmetic using signed, spatially varying changes and exercise both reusing and refreshing the source step. The analyzer checks the capture steps, source indices and both coefficients as well as the block and projection row counts from experiment 16.

### Step 5 with 2×2 pooling

These runs combine each four-token cell across the middle 24 blocks. Each merged path removes 7.03% of all image projection multiply-accumulates. The residual-only control skips those 24 blocks entirely and removes 9.38%. PSNR (dB) and MAE use 8-bit RGB. SSIM uses non-overlapping 8×8 luma blocks. All values compare completed RGBA images to the corresponding original PNG.

| Mode | Tokyo PSNR | Tokyo SSIM | Tokyo MAE | Kyoto PSNR | Kyoto SSIM | Kyoto MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tokens-quad-4-5` | 29.84 | 0.9678 | 2.895 | 31.43 | 0.9690 | 2.146 |
| `tokens-half-quad-4-5` | 30.63 | 0.9709 | 2.655 | — | — | — |
| `tokens-detail-quad-4-5` | 31.77 | 0.9755 | 2.354 | 32.25 | 0.9744 | 1.863 |
| `tokens-blend-quad-4-5` | 33.33 | 0.9834 | 1.868 | 36.48 | 0.9869 | 1.251 |
| `cache-r4-5` | 32.51 | 0.9823 | 1.854 | 38.06 | 0.9905 | 1.092 |

On Tokyo, full detail recovery improved SSIM more than half recovery. Blending the two means improved SSIM a further 0.0079. Relative to just reusing the last full residual, the blend gained 0.0011 SSIM and 0.82 dB, with a slightly higher MAE. On Kyoto the same blend improved SSIM from 0.9690 to 0.9869 over the uncompensated merge. Reusing the full residual alone had higher SSIM (0.9905), higher PSNR and lower MAE on that input.

### Pairing and longer schedules

The first three Tokyo runs use adaptive pairs on step 5 with four full blocks on each end. The remaining runs use one representative per 2×2 cell in all 32 blocks of the indicated steps. The work estimate covers image projection products only, as in experiment 16. Each time below is a separate process observation.

| Mode | Projection reduction | Wall (s) | DiT (s) | PSNR | SSIM | MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tokens-pair-4-5` | 4.69% | 45.69 | 40.5411 | 32.64 | 0.9813 | 2.001 |
| `tokens-detail-pair-4-5` | 4.69% | 37.04 | 31.7390 | 33.24 | 0.9826 | 1.851 |
| `tokens-blend-pair-4-5` | 4.69% | 40.40 | 34.2863 | 34.70 | 0.9872 | 1.549 |
| `tokens-quad-0-46` | 18.75% | 33.04 | 27.5259 | 23.99 | 0.9080 | 6.179 |
| `tokens-detail-quad-0-46` | 18.75% | 32.49 | 26.3337 | 25.13 | 0.9332 | 5.081 |
| `tokens-blend-quad-0-46` | 18.75% | 35.17 | 28.3480 | 27.09 | 0.9520 | 3.975 |
| `tokens-quad-0-234567` | 56.25% | 23.28 | 14.2213 | 15.90 | 0.6374 | 19.283 |
| `tokens-detail-quad-0-234567` | 56.25% | 22.19 | 15.2443 | 15.98 | 0.6848 | 18.575 |
| `tokens-blend-quad-0-234567` | 56.25% | 23.04 | 15.9483 | 16.10 | 0.5908 | 20.699 |

With adaptive pairs the blend raised Tokyo SSIM from 0.9813 to 0.9872, removing 4.69% of projection products. On steps 4 and 6 the source steps were 3 and 5. Blending improved SSIM from 0.9080 to 0.9520 at the same projection count. Experiment 15's `cache-c-46` reached 0.9683 with six full evaluations, at the cost of skipping two passes. When compressing steps 2 through 7, every step reads the residual from step 1. Adding the saved detail still helped SSIM, but blending in that early mean hurt SSIM even as RGB PSNR increased. Different step selections and cache ages both changed between these schedules.

### Process timing and the 10 s budget

The first Tokyo sweep had large drift, with `qkv-fused` controls of 50.07 and 42.29 s. We selected the step 5 four-way blend for a separate comparison because it improved similarity over uncompensated pooling on Tokyo while preserving the same row counts. A is `qkv-fused` and B is `tokens-blend-quad-4-5`. The same executable ran serially with no warm-up. All wall times use `/usr/bin/time -p` through process exit, including setup, text encoding, sampling, decode and PNG output. DiT timings include the extra captures and compensation kernels. The repeated A files matched the control. The B files matched their first run.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A setup (s) | B setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 36.87 | 39.47 | 31.2704 | 28.8031 | 1.1375 | 6.0766 |
| BA | 33.47 | 34.07 | 28.1629 | 26.3933 | 1.6787 | 3.3131 |
| Mean | 35.17 | 36.77 | 29.7167 | 27.5982 | 1.4081 | 4.6948 |

The DiT stage was faster in both pairs, by 2.12 s (7.13%) on average. Setup averaged 3.29 s longer in the B launches, and wall time increased by 2.60 s and 0.60 s. Setup includes work outside the modified kernels. The first B run in the exploratory sweep recorded only 0.82 s of setup. Two pairs do not establish the cause of the variation or a reliable end-to-end speedup.

For the three aggressive schedules, subtract the logged synchronized times of steps 2–7 from process time. The remaining time includes the first and last steps, other DiT bookkeeping and the rest of the process. This calculation holds all other timings fixed. It does not predict another machine or another load level.

| Mode | Step 1 (s) | Steps 2–7 (s) | Step 8 (s) | Outside DiT (s) | Wall minus steps 2–7 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tokens-quad-0-234567` | 5.31 | 4.76 | 4.15 | 9.06 | 18.52 |
| `tokens-detail-quad-0-234567` | 4.71 | 5.66 | 4.87 | 6.95 | 16.53 |
| `tokens-blend-quad-0-234567` | 5.33 | 5.21 | 5.39 | 7.09 | 17.83 |

Even removing all six middle step durations would leave 16.53–18.52 s on these runs. None of the compressed images matched the reference. Keep the original full-grid path for normal generation.

### Reproduction

Run from the checkout with the prepared fixtures, model weights, NumPy and Pillow. Keep validation off for process timings. The benchmark handles one image per process.

```bash
set -e
make -j4 build/bench_dit_throughput build/metal_test_dit_tokens
MTL_DEBUG_LAYER=1 ./build/metal_test_dit_tokens
out=$(mktemp -d build/dit-compensation.XXXXXX)
bin=./build/bench_dit_throughput
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial)
run_one() {
    /usr/bin/time -p "$bin" "${args[@]}" --ref-dir "$fixture" --dit-experiment "$2" \
        --out-png "$out/$1.png" --json-out "$out/$1.json" > "$out/$1.log" 2>&1
}
fixture=build/tokyo-1824
for mode in qkv-fused tokens-detail-id-4-456 cache-r4-5 tokens-hold-quad-4-5 \
            tokens-quad-4-5 tokens-{detail,half,blend}-quad-4-5 \
            tokens-quad-0-{46,234567} tokens-{detail,blend}-quad-0-{46,234567} \
            tokens-pair-4-5 tokens-{detail,blend}-pair-4-5; do
    run_one "t-$mode" "$mode"
done
cmp "$out/t-qkv-fused.png" "$out/t-tokens-detail-id-4-456.png"
cmp "$out/t-cache-r4-5.png" "$out/t-tokens-hold-quad-4-5.png"
run_one t-ab-a qkv-fused
run_one t-ab-b tokens-blend-quad-4-5
run_one t-ba-b tokens-blend-quad-4-5
run_one t-ba-a qkv-fused
python3 tools/analyze_dit_cache.py "$out/t-qkv-fused.png" "$out"/t-*.log --json-out "$out/tokyo.json"
fixture=build/kyoto-fox-wagasa-semi-realistic
for mode in qkv-fused tokens-quad-4-5 tokens-{detail,blend}-quad-4-5 cache-r4-5; do
    run_one "k-$mode" "$mode"
done
python3 tools/analyze_dit_cache.py "$out/k-qkv-fused.png" "$out"/k-*.log --json-out "$out/kyoto.json"
```

## Experiment 18 · VAE output convolution

The last 3×3 decoder convolution maps 144 NHWC channels to RGBA at full output resolution. Its four output channels do not qualify for the blocked convolution in experiment 7. The general kernel computes eight pixels per group and stages both operands for each tap and eight-channel slice.

With `--metal-latency-trial`, `vae_head32` assigns a SIMD group to 32 horizontally adjacent pixels. Each tap loads the original four weight rows into threadgroup memory and pads the other four rows with zero. Four 8×8 products reuse these weights. Interior groups load BF16 pixels directly with a stride of 144. The left and right borders use a zero-padded gather. Whole taps outside the top or bottom are skipped. Tap order, eight-channel accumulation order, FP32 accumulation, bias and BF16 output rounding follow the control. The checkpoint format and output buffers stay unchanged.

The trial requires a compatible Metal pipeline with 32 lanes, a bias and width divisible by 32. Other widths, missing bias, unavailable pipelines and ordinary generation retain the general path. The Metal test compares the two paths on identical random inputs, including a single-row 32-pixel image, a 96-pixel row with interior groups, full-width rows at 1,824 pixels and the 48-pixel fallback.

### Live output replay

A separate local replay used the actual normalized feature map left after VAE decode and the original head weights. It checked every BF16 output after every invocation against the live output and verified each final PNG. Each operator time includes dispatch and synchronization. The benchmark excludes the initial pair and alternates the order of the next six pairs. The saved column takes the median of paired differences.

| Input | Values per call | General median (ms) | Trial median (ms) | Saved (ms) | Trial wins | Unequal values |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokyo 1824×1216 | 8,871,936 | 84.815 | 5.336 | 79.217 | 6/6 | 0 |
| Apple 768×768 | 2,359,296 | 28.453 | 2.116 | 26.266 | 6/6 | 0 |

### Full generation

Two M5 Max pairs used 1824×1216 Tokyo, eight steps, W8A8, BF16 attention, all five MPS upsampling stages, native VAE mid attention, wide down, no warm-up and no profiler. A is the source-library build before the change (`c5aa55b`), B includes the new kernel. Both use `--metal-latency-trial`. Each sample launches a fresh process and uses `/usr/bin/time -p` through PNG output and exit.

| Order | A wall (s) | B wall (s) | A VAE (s) | B VAE (s) | A DiT (s) | B DiT (s) | A setup (s) | B setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 39.520 | 37.040 | 3.3310 | 3.2224 | 33.8028 | 30.4460 | 1.2718 | 1.9054 |
| BA | 36.020 | 38.830 | 3.2334 | 3.2346 | 30.5964 | 31.3451 | 1.6435 | 3.5336 |
| Mean | 37.770 | 37.935 | 3.2822 | 3.2285 | 32.1996 | 30.8956 | 1.4577 | 2.7195 |

The new kernel reduced VAE time by 108.57 ms in AB and increased it by 1.13 ms in BA. The mean VAE saving was 53.72 ms. The full process took 2.48 s less in AB and 2.81 s more in BA. Variation in DiT and setup times exceeded the decoder saving. These two pairs do not establish a repeatable reduction in process time, so the change stays opt-in.

All four Tokyo PNGs matched the original W8A8 reference. Kyoto matched its own reference, and the precompiled Metal library reproduced the 768×768 apple control with Metal API validation enabled. This experiment does not enable any DiT approximation.

### Reproduction

Run in a checkout with the M5 Max inputs and use a separate build of the parent revision for A. Keep both executables in place. The example expects `BASELINE` to point to that executable.

```bash
set -e
make -j4 all build/qwen_image_native_metallib
MTL_DEBUG_LAYER=1 make test-metal
out=$(mktemp -d build/vae-head.XXXXXX)
trial=./build/qwen_image_native
for label in ab-a ab-b ba-b ba-a; do
    bin=$trial
    if [[ "$label" == *-a ]]; then bin="${BASELINE:?Set BASELINE to the parent executable}"; fi
    /usr/bin/time -p "$bin" --mode generate --ref-dir build/tokyo-1824 --steps 8 \
        --width 1824 --height 1216 --metal-latency-trial --out-png "$out/$label.png" \
        --json-out "$out/$label.json" > "$out/$label.log" 2>&1
    cmp "$out/ab-a.png" "$out/$label.png"
done
shasum -a 256 "$out"/*.png
```

## Experiment 19 · Fused DiT generation

Can the exact kernels from experiments 11 and 12 improve both ends of the eight-step schedule in the generation executable? The additional `--dit-fused` option requires the M5 Max latency trial and both 128-thread Metal pipelines. It changes neither the checkpoint nor the sampler. The ordinary W8A8 and benchmark controls retain their original settings.

* Load each matching pair of 64-channel gate and up panels into adjacent rows of the final shared buffer. The paired kernel consumes the new layout for text and image rows. Weight scales remain in checkpoint order.
* Use grouped 64×128 QKV with RMSNorm and RoPE for both the text prefix and the image. Experiment 12 fused only the image path. Keep the intermediate BF16 rounding and preserve the prefix of each image K/V head.
* The final text block can stop once it has populated the last K/V cache. No later text block reads its residual. Every image step still processes all 32 blocks at full resolution with token-major BF16 attention.

### Fresh processes

A uses `--metal-latency-trial` on the merged experiment 18 generation path. B adds `--dit-fused`. Both use the same executable with embedded shader source, Tokyo at 1824×1216, the original eight-step schedule, wide down, five MPS upsampling stages and native VAE mid attention. The M5 Max runs share the OS file cache. Each starts a new process with no warm-up, profiler or validation layer. All values are seconds. Wall time includes launch through PNG output and process exit. The first step includes prefix fill.

| Order | A wall | B wall | A DiT | B DiT | A step 1 | B step 1 | A step 8 | B step 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 21.97 | 26.43 | 18.2039 | 22.0968 | 2.1998 | 2.3112 | 2.4169 | 2.9986 |
| BA | 35.42 | 32.14 | 31.2036 | 27.7846 | 3.9462 | 3.4625 | 3.7282 | 3.4072 |
| BA | 34.86 | 33.50 | 30.3451 | 29.2982 | 3.6432 | 3.9072 | 4.2950 | 3.4499 |
| AB | 33.47 | 31.01 | 29.0227 | 26.9953 | 4.3951 | 3.5593 | 3.5161 | 3.1542 |
| Mean | 31.43 | 30.77 | 27.1938 | 26.5437 | 3.5461 | 3.3100 | 3.4890 | 3.2525 |

All eight PNGs matched the Tokyo control byte for byte. B won three pairs for wall and DiT time, two for the first step and three for the last step. Mean wall time fell by 0.66 s (2.10%) and DiT time by 0.65 s (2.39%). The A timings ranged from 21.97 to 35.42 s, much more than the mean difference. The fastest process used A. These four pairs do not establish a stable end-to-end gain. Both paths peaked at 10.354 GiB of sampled Metal allocations.

### Matched inputs

A separate local diagnostic loaded both weight layouts and gave each version the same latent and text embeddings. It alternated order, excluded an initial warm-up pair, reset the prefix cache before every first-step pass and advanced Euler only with the original velocity. The interval includes dispatch and synchronization and excludes output checks, Euler and image decoding. The first and last steps each used four pairs. Steps 2–7 each used one pair to check the remaining trajectory.

| Step | A mean (ms) | B mean (ms) | Mean saved (ms) | B wins |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3788.569 | 3568.159 | 220.409 | 4/4 |
| 8 | 3681.236 | 3363.503 | 317.733 | 4/4 |

All 28 timed passes matched the FP32 velocity at every one of the 554,496 positions per step. The two initial warm-up passes also matched. All 16,252,928 BF16 values across the 32 K/V caches and the final PNG matched the control. This in-process comparison excludes loading both sets of weights.

To isolate the early return, a separate prefix replay used the fused kernels throughout. Each invocation rebuilt the entire 62-token prefix cache. After a warm-up pair, eight alternating pairs gave median times of 40.284 ms with the final text block completed and 39.489 ms when it stopped after QKV. The median paired saving was 0.744 ms (8/8 wins). Every cache element matched. The one-time prefix saving is small relative to the cost of 256 image blocks.

### Remaining cost

Two separate `--profile-dit ops` runs measured the second step. In B, the 32 fused QKV dispatches had a median of 12.693 ms. A used 32 QKV dispatches at 13.286 ms and 64 separate RoPE dispatches at 0.410 ms. Paired gate/up had a median of 24.186 ms against 28.710 ms. The unchanged attention operation took 36.804 ms in B and 37.370 ms in A. The profiler synchronizes after each operation. These medians describe this session and should not be summed as process timings.

At B's observed mean of 4.2263 s outside DiT, a 10 s budget leaves 5.7737 s for the whole denoiser, or 22.55 ms per image block including its share of other work. That requires about 4.60× the measured DiT throughput. Even the profiled attention median alone exceeded that per-block budget.

### Reproduction

Run from a checkout with the checkpoints and prepared inputs. The JSON array `dit_step_ms` gives the individual Metal generation steps in sampler order. Keep profiled and validation runs out of the timing sample.

```bash
set -e
make -j4 all build/qwen_image_native_metallib build/bench_dit_throughput build/metal_test_dit_tokens
MTL_DEBUG_LAYER=1 make test-metal
MTL_DEBUG_LAYER=1 ./build/metal_test_dit_tokens
out=$(mktemp -d build/dit-fused.XXXXXX)
args=(--mode generate --width 1824 --height 1216 --ref-dir build/tokyo-1824 --steps 8 --metal-latency-trial)
for tag in ab1-a ab1-b ba2-b ba2-a ba3-b ba3-a ab4-a ab4-b; do
    extra=()
    if [[ "$tag" == *-b ]]; then extra=(--dit-fused); fi
    /usr/bin/time -p ./build/qwen_image_native "${args[@]}" "${extra[@]}" \
        --json-out "$out/$tag.json" --out-png "$out/$tag.png" > "$out/$tag.log" 2>&1
    cmp "$out/ab1-a.png" "$out/$tag.png"
    grep -E '^real |Native DiT 8 steps' "$out/$tag.log"
done
shasum -a 256 "$out"/*.png
```

The Metal inference test covers 1, 62, 157, 512 and 577 rows, nonzero prefix offsets and the final partial tile group. It compares all post-RoPE Q/K, V and SwiGLU values against the original kernels. Under Metal API Validation, the source build reproduced Kyoto at 1824×1216 with 157 prefix tokens, and the precompiled build reproduced the 768×768 apple reference. The throughput target's `qkv-fused` mode also reproduced the Tokyo control after sharing the kernels.

## Experiment 20 · Gate/up in cooperative tensors

Experiment 19 writes 64×128 INT32 dot products to 32 KiB of threadgroup memory before reading each pair of gate and up channels. Can the same lane read both accumulators directly? The paired weight panels place corresponding channels 64 columns apart. On this M5 Max, the 64×128 tile with four SIMD groups and the 128×128 tile with eight groups mapped these columns to the same lane, 16 slots apart. With eight groups on 64×128 the offset was eight. The benchmark uses the tensor coordinates to check the pairing. This layout is device and compiler dependent.

The `i8-registers` mode keeps the grouped traversal and the original activation-first rescaling, SwiGLU and BF16 rounding. It probes single-channel and four-channel stores with a 128-column product. Two other cases run separate 64-column products using matching cooperative tensor coordinates. All use the existing 64+64 weight panels. The control and its repeat use `gate_paired_grouped`. Only the control advances the model.

### Matched operator replays

Both runs used 1824×1216 Tokyo, W8A8, BF16 attention and the latency trial. In step two each of the 32 image blocks replayed all ten cases four times, with warm-up in block zero, rotation and reversal of order as in experiment 13. The replay poisons the output and compares all 106,463,232 BF16 elements, including the partial final tile. Times include dispatch and synchronization and exclude checks. The percentages are median per-block savings against the mean of the two control medians. The last column counts blocks faster than both controls in each run.

| Kernel | Rows × columns | SIMD groups | Channels per store loop | Saving 1 | Saving 2 | Wins vs both / 32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `greg64` | 64×128 | 4 | 1 | −12.18% | −17.89% | 3, 0 |
| `greg64v4` | 64×128 | 4 | 4 | 3.94% | 2.24% | 17, 12 |
| `greg64x8` | 64×128 | 8 | 4 | −1.07% | −0.12% | 12, 9 |
| `greg128` | 128×128 | 8 | 1 | −13.81% | −19.92% | 4, 2 |
| `greg128v4` | 128×128 | 8 | 4 | 2.36% | 3.05% | 11, 17 |
| `greg128x4` | 128×128 | 4 | 4 | −41.40% | −45.21% | 0, 0 |
| `gdual64` | 2 × 64×64 | 4 | 4 | −9.21% | −10.69% | 5, 3 |
| `gdual128` | 2 × 128×64 | 4 | 4 | −18.09% | −21.95% | 1, 0 |

All 2,560 timed Tokyo samples passed the comparison. A third sweep on Kyoto passed under Metal API Validation. The Tokyo controls had median absolute gaps of 7.10% and 8.46%, larger than the best median saving. The two four-channel cases with gains in both sweeps went on to full-step testing.

### Matched steps

`i8-reg-steps` compares the two candidates with `qkv-fused` on identical latents. As in experiment 12, the first and last variants warm once, then each step runs twice per variant in rotating and reverse order. Only the reference velocity advances Euler. The times sum the two-pass means over all eight steps. These intervals exclude the prefix fill, Euler and everything outside DiT. All 96 timed FP32 velocities matched at every one of 554,496 positions and both Tokyo PNGs matched the original.

| Run | Reference (s) | 64 rows (s) | Saving | Faster steps | 128 rows (s) | Saving | Faster steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29.2447 | 29.1467 | 0.33% | 4/8 | 29.4440 | −0.68% | 4/8 |
| 2 | 28.1629 | 27.7558 | 1.45% | 6/8 | 27.7887 | 1.33% | 3/8 |

### Fresh processes

A separate local build of the generator tested the 64-row kernel on the actual sampler trajectory. With `--metal-latency-trial --dit-fused` the same executable used `gate_paired_grouped` for A and `greg64v4` for B. A test-only launcher checked the selected kernel for all 256 image gate/up calls. Both used the fused prefix path. Each row below pairs two fresh Tokyo processes at 1824×1216 and eight steps, with no warm-up, profiling or validation layer. The OS file cache was shared. Wall time includes startup through PNG output and process exit.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A setup (s) | B setup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 37.930 | 40.920 | 30.5223 | 32.2538 | 2.3403 | 4.0593 |
| BA | 44.460 | 42.180 | 33.8842 | 33.6196 | 4.6062 | 3.7986 |
| Mean | 41.195 | 41.550 | 32.2032 | 32.9367 | 3.4733 | 3.9290 |

B lost 2.99 s running second and won 2.28 s running first. Its mean wall time was 0.355 s longer (0.86%), with 0.733 s more in DiT. All four wall times increased in execution order. Setup and VAE times also varied substantially. Two pairs give no reliable evidence of a speedup. Compare the variants within this session only. All four Tokyo PNGs matched the reference byte for byte. Two more B runs under Metal API Validation matched Kyoto at 1824×1216 and the apple at 768×768. Keep the register variants in the benchmark. The regular source and precompiled generation binaries stayed byte-identical to the builds from experiment 19.

### Reproduction

The replay modes below require `bench_dit_throughput`. Direct selection of either register kernel is disabled. The whole-process times of these instrumented runs include replay work.

```bash
set -e
make -j4 build/bench_dit_throughput
out=$(mktemp -d build/dit-registers.XXXXXX)
for tag in i8-registers-1 i8-registers-2 i8-reg-steps-1 i8-reg-steps-2; do
    ./build/bench_dit_throughput --mode generate --ref-dir build/tokyo-1824 \
        --width 1824 --height 1216 --steps 8 --metal-latency-trial \
        --dit-experiment "${tag%-*}" --json-out "$out/$tag.json" \
        --out-png "$out/$tag.png" > "$out/$tag.log" 2>&1
done
python3 tools/analyze_sdpa.py "$out"/*.log
```

## Experiment 21 · Spatial attention mass

The second-step profile in experiment 19 measured 36.804 ms for dense attention per image block. Can we discard spatial K/V tiles while preserving most of the attention probability? The `sdpa-mass` diagnostic reads the actual BF16 Q and K after RoPE. It leaves the normal dense attention and all subsequent computations intact. It measures how concentrated the scores are. It does not measure sparse attention latency or image quality.

The 114×76 grid has 150 tiles of up to 8×8 image tokens, including partial edges. For every step, block and head the probe samples one query tile. With zero-based step, block and head indices, its index is `((step * 32 + block) * 37 + head * 53) % 150`. Every head visits all 150 spatial tiles across the 256 step/block pairs. Each prompt contributes 8,192 sampled groups containing 473,112 valid queries in total.

The GPU computes a log-sum-exp of the scaled dot products over each key tile and groups of at most 64 prefix keys. The host normalizes each query independently and averages tile weights over the valid queries in the group. All prefix keys stay. Taking image tiles in descending weight order gives the minimum count for a **shared mask at a mean retained-mass threshold**, assuming perfect knowledge of the dense scores. Each group has one vote, even on an edge. A threshold on the mean does not guarantee the same retained weight for every query or constrain the error in V.

For each of 256 step/block pairs, an independent CPU calculation assigned keys from their absolute positions and recomputed one complete query in double precision. The largest absolute log-mass deviations were 0.00000454 or less on Tokyo and 0.00000567 or less on Kyoto. Both Metal API Validation runs matched the original PNGs. Tokyo had 62 text tokens and Kyoto had 157.

| Mean retained mass | Tokyo mean tiles | Kyoto mean tiles | Tokyo median | Kyoto median | Groups needing all 150, Tokyo / Kyoto |
| --- | ---: | ---: | ---: | ---: | ---: |
| 99% | 73.11 | 71.99 | 79 | 77 | 0 / 0 |
| 99.9% | 104.92 | 104.70 | 127 | 126 | 64 / 48 |
| 99.99% | 124.48 | 124.81 | 145 | 144 | 1,611 / 1,454 |
| 99.9999% | 143.73 | 143.99 | 150 | 150 | 5,602 / 5,621 |

With a fixed budget of 75 image tiles, even the best selection retained only 95.96% on Tokyo and 96.29% on Kyoto on average. Keeping the surrounding 3×3 neighborhood plus text retained 72.03% and 72.59%. Each prompt had 34 of 1,024 block/head combinations where the local rule met 99% at all eight sampled steps, with 29 in common. None reached 99.9% across all eight steps.

At 99.99%, step 1 in block 12 required about 149 tiles on both prompts, while step 8 in block 23 required about 73. For the exploratory subset of blocks 21–25 at steps 6–8, the means were 80.29 and 80.15. Applying perfect selection only to that subset would remove about 2.7% of the sampled image tile visits over a whole generation. Actual speed depends on edge sizes, selection costs, mask representation and kernel throughput. Keep full attention for reference output.

### Reproduction

The diagnostic includes extra score computation, CPU checks and synchronization. Exclude its process time from latency comparisons.

```bash
set -e
make -j4 build/bench_dit_throughput
out=$(mktemp -d build/dit-mass.XXXXXX)
for scene in tokyo kyoto; do
    input=build/tokyo-1824
    if [[ "$scene" == kyoto ]]; then input=build/kyoto-fox-wagasa-semi-realistic; fi
    MTL_DEBUG_LAYER=1 ./build/bench_dit_throughput --mode generate --ref-dir "$input" \
        --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-experiment sdpa-mass \
        --json-out "$out/$scene.json" --out-png "$out/$scene.png" > "$out/$scene.log" 2>&1
done
python3 tools/analyze_dit_mass.py "$out/tokyo.log" "$out/kyoto.log" --json-out "$out/mass.json"
```

## Experiment 22 · Temporal attention reuse

Experiment 21 found limited spatial locality at high retained attention mass. Does a block whose attention output changed little on one step still change little on the next? Experiment 15 reused the velocity or a span of residuals. Here the sampler evaluates the network at all eight sigmas. A hit omits only the image QKV projection, RoPE, dense attention and quantization of that attention output. All 256 image output projections, current gates, residual additions and MLPs still run. This approximation is restricted to `bench_dit_throughput`.

### Decision and storage

Let `Y[s,b]` be the input to the attention output projection in step `s`, block `b`, after the usual ConvRot and row quantization. For scoring, multiply each INT8 code by its FP32 row scale. The relative change is

```text
drift[s,b] = ||Y[s,b] - Y[s-1,b]||₂ / ||Y[s,b]||₂
```

For a target at step 5, save all 32 blocks in step 3, compare and replace in step 4, then sort by the step 4 scores. On a hit feed the saved step 4 codes and scales directly to the step 5 output projection. Block indices break ties. There is no lookahead or per-block CPU wait. The GPU computes squared sums per row. After the ordinary step synchronization the CPU reduces the sums and chooses the mask. The 32 sets of codes, scales and reductions occupy 1.061 GiB at 8,664 × 4,096. The cache is released after the last step.

Modes follow `temporal-{low,high}-COUNT-STEPS`. The count can be 4, 8, 16 or 32. Each selected step needs two immediately preceding full steps. For example, `temporal-low-4-47` uses fresh pairs 2–3 and 5–6. The second pair sees the trajectory affected by the first hit. `high` tests the opposite ranking at equal cost.

### Predicting the next step

`temporal-probe` retains full attention throughout. For each of 224 adjacent block comparisons per prompt the GPU measured all 35,487,744 values. The diagnostic independently recomputed one row in double precision on the CPU and checked that the stored codes and scale matched. The larger absolute squared-sum error divided by the current row's squared norm stayed below 1.21e-7. Both Metal API Validation runs reproduced the reference PNGs byte for byte.

The table counts how many of the predicted 16 lowest-drift blocks were actually among the 16 lowest at the indicated step on the unmodified trajectory.

| Prompt | Step 3 | 4 | 5 | 6 | 7 | 8 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokyo | 14 | 16 | 15 | 16 | 15 | 14 | 90/96 |
| Kyoto | 15 | 16 | 15 | 16 | 14 | 14 | 90/96 |

With eight predictions per step each prompt gave 41/48. With four each gave 18/24. The ranking forecasts local change. It cannot bound the final pixel error.

### Live generation

The Tokyo and Kyoto runs used 1824×1216, eight Euler updates, W8A8, BF16 attention, seed 42, 62 and 157 prefix tokens respectively. The control uses `qkv-fused` with the paired gate/up path. The table compares the final PNG against the corresponding full reference using the metrics from experiment 15. All reuse modes changed the PNG.

| Prompt | Mode | Fresh QKV + SDPA | RGB PSNR (dB) | Luma SSIM | RGB MAE | Alpha PSNR (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tokyo | `temporal-low-16-5` | 240 | 33.07 | 0.9846 | 1.719 | 74.48 |
| Tokyo | `temporal-low-8-5` | 248 | 33.25 | 0.9850 | 1.648 | 74.64 |
| Tokyo | `temporal-high-8-5` | 248 | 31.71 | 0.9785 | 2.150 | 74.01 |
| Tokyo | `temporal-high-16-5` | 240 | 29.41 | 0.9665 | 2.896 | 72.80 |
| Tokyo | `temporal-low-32-5` | 224 | 32.53 | 0.9829 | 1.851 | 74.12 |
| Tokyo | `temporal-low-4-47` | 248 | 32.84 | 0.9812 | 1.980 | 72.83 |
| Kyoto | `temporal-low-16-5` | 240 | 37.94 | 0.9907 | 1.043 | 72.59 |
| Kyoto | `temporal-high-16-5` | 240 | 35.65 | 0.9820 | 1.652 | 69.70 |

At equal counts the low-drift group gave the closer result in each comparison. Tokyo's low 16 at step 5 were blocks 0–5 and 22–31. The high 16 were blocks 6–21. Reusing all 32 gave higher SSIM than reusing just the high 16. Local errors interact as the hidden states propagate. A smaller hit count alone does not ensure better fidelity.

### Process and step timing

A used `qkv-fused` and B used `temporal-low-16-5`. Each ran in a fresh process on the same M5 Max with `--metal-latency-trial` and no validation, profiling or warm-up. The order was AB, four other Tokyo candidates, then BA. Wall time covers launch through PNG write and exit. Step times include Euler. The sum for steps 3–5 includes the capture and reduction kernels. CPU ranking after step 4 is in the DiT total. The two B PNGs were byte-identical to each other.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A step 5 (s) | B step 5 (s) | A steps 3–5 (s) | B steps 3–5 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 53.47 | 45.38 | 41.6481 | 36.1700 | 4.9487 | 2.8810 | 15.4621 | 13.4866 |
| BA | 37.08 | 37.90 | 31.2311 | 32.3725 | 3.9200 | 3.0212 | 11.8390 | 11.0863 |

B saved 8.09 s in AB and lost 0.82 s in BA. The average wall saving was 3.635 s, of which 2.271 s fell outside the three affected step timers. The direction of the full-process result is unstable.

A separate local replay started from the same Tokyo latent just before step 3. Each pass copied this latent, evaluated steps 3–5 with their Euler updates and discarded the resulting latent. Four pairs ran in AB, BA, BA, AB order. Each B pass allocated a fresh cache, computed its own ranking, reused the selected outputs and released the cache. The timers include allocation, GPU completion, ranking, coverage checks and release. They exclude the initial latent copy and the independent velocity comparison.

| Mean across four passes | A (s) | B (s) | A − B (s) |
| --- | ---: | ---: | ---: |
| Step 3 | 4.0029 | 4.1058 | −0.1029 |
| Step 4 | 4.0760 | 4.0693 | 0.0068 |
| Step 5 | 3.9824 | 2.9252 | 1.0572 |
| Steps 3–5 | 12.0614 | 11.1003 | 0.9611 |

The three-step interval saved 0.5925, 1.3172, 1.0397 and 0.8952 s across the four pairs, or 7.97% on average. Each step's 554,496 FP32 velocities repeated exactly within a variant. Steps 3 and 4 matched across variants. Step 5 had a relative velocity error of 0.061085. The ordinary eight-step control continued from the unmodified latent and reproduced Tokyo. The replay measures a local saving at a fidelity cost. Keep the approximation out of the regular CLI.

### Reproduction

Use a checkout with the two prepared fixtures. Python requires NumPy and Pillow. The analyzer reconstructs the masks from earlier scores, checks coverage and confirms the digest of each probe and control. Exclude validation and diagnostic runs from timing.

```bash
set -e
make -j4 build/bench_dit_throughput
out=$(mktemp -d build/dit-temporal.XXXXXX)
run_temporal() {
    local tag=$1 mode=$2 input=build/tokyo-1824
    if [[ "$tag" == k-* ]]; then input=build/kyoto-fox-wagasa-semi-realistic; fi
    local cmd=(./build/bench_dit_throughput --mode generate --ref-dir "$input"
               --width 1824 --height 1216 --steps 8 --metal-latency-trial
               --dit-experiment "$mode" --json-out "$out/$tag.json" --out-png "$out/$tag.png")
    if [[ "$tag" == *probe || "$tag" == *debug* ]]; then
        MTL_DEBUG_LAYER=1 "${cmd[@]}" > "$out/$tag.log" 2>&1
    else
        /usr/bin/time -p "${cmd[@]}" > "$out/$tag.log" 2>&1
    fi
}
run_temporal t-probe temporal-probe
run_temporal k-probe temporal-probe
run_temporal t-ab-a qkv-fused
run_temporal t-ab-b temporal-low-16-5
run_temporal t-low8 temporal-low-8-5
run_temporal t-high8 temporal-high-8-5
run_temporal t-high16 temporal-high-16-5
run_temporal t-all temporal-low-32-5
run_temporal t-ba-b temporal-low-16-5
run_temporal t-ba-a qkv-fused
run_temporal k-debug-low16 temporal-low-16-5
run_temporal k-debug-high16 temporal-high-16-5
run_temporal t-debug-two temporal-low-4-47
for scene in t k; do
    python3 tools/analyze_dit_cache.py "$out/$scene-probe.png" "$out"/"$scene"-*.log \
        --json-out "$out/$scene.json"
done
```

## Experiment 23 · Spatial updates for cached attention

Experiment 22 reused complete attention results from the preceding step. Can a few fresh queries predict the change at the remaining positions? The `query` modes in `bench_dit_throughput` keep the full QKV projection, RoPE, text prefix and all 8,664 image keys and values. Only the number of queries passed to dense attention changes. The output projection and MLP still process every token in every block.

### What changes

`query-METHOD-DIVISOR-STEPS` takes one-based, increasing step numbers. Each target needs a dense step immediately before it. In `query-half-2-5`, step 4 writes the 32 dense token-major BF16 attention outputs directly to the cache. Step 5 gathers post-RoPE queries separately for each head, runs MPSGraph scaled dot-product attention and reconstructs a full grid before the usual ConvRot and row quantization.

| Divisor | Fresh queries per head per block | Pattern | Neighbors for an omitted query |
| ---: | ---: | --- | --- |
| 2 | 4,332 | Checkerboard | Left, right, above and below |
| 4 | 2,166 | One corner of each 2×2 cell | Bilinear interpolation on the coarser grid |

The sampling phase varies with head and block. At the edges a missing neighbor reflects to the opposite side of the query. A sampled location always takes its new BF16 result. For an omitted location, use its own previous value plus a fraction of the average change at the neighboring sampled locations within the same head. `hold` uses zero, `half` uses 0.5 and `delta` uses 1. Neighbor differences and their average use FP32. Round once to BF16 before quantization.

Per head, one sampled step reduces the total number of query rows across all 256 blocks from 2,217,984 to 2,079,360 or 2,010,048. These reductions of 6.25% and 9.375% apply only to the attention score and value products. The cache plus the two compact scratch buffers occupy 2.181 GiB and 2.148 GiB respectively. The diagnostic also allocates one full reference output.

### Verifying the approximation

`metal_test_dit_query` enumerates the grid on the CPU, checks every gathered vector and verifies all 35,487,744 values after reconstruction in each of the six layout and gain combinations. Its synthetic inputs are exactly representable in BF16. Metal API Validation passed.

The `check` mode runs both the sampled and dense paths. Only the latter advances the sampler. On Tokyo step 5 the CPU verified the packed Q vectors, the scatter of the sampled outputs and one interpolated channel per omitted row, head and block, including the image boundaries. The diagnostic PNGs matched the control byte for byte.

The shorter MPSGraph calls can produce different BF16 values even for the same Q and K/V. The first two error columns below compare all recomputed output elements to the corresponding dense elements. The next two use the rotating channel sample on omitted rows. All relative errors are L2 norms over the indicated population divided by the corresponding reference norm. The last column counts blocks in which the full update lowered the sampled error.

| Divisor | Recomputed values changed | Recomputed relative error | Hold relative error | Full update relative error | Blocks improved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16,600,758 / 567,803,904 (2.92%) | 0.0490% | 31.66% | 30.11% | 20/32 |
| 4 | 8,301,401 / 283,901,952 (2.92%) | 0.0491% | 31.69% | 32.41% | 14/32 |

A single least-squares gain fitted to the sampled changes was 0.6143 for divisor 2 and 0.4582 for divisor 4, before rounding. The fitted gain is the dot product of the true changes and interpolated changes divided by the sum of squared interpolated changes. These fits describe the dense trajectory only. The live runs used fixed gains without a reference. With divisor 2, the full update increased local error in block 0 and blocks 9–19. With divisor 4 it increased error in block 0, blocks 7–22 and block 28.

### Final PNGs

All images used 1824×1216, eight Euler updates, seed 42, W8A8 and BF16 attention on the M5 Max. The control is `qkv-fused` with paired gate/up and the latency trial. Tokyo uses 62 prefix tokens and Kyoto uses 157. Each row below advances the sampler with the sampled outputs. The later blocks and steps see the changed trajectory. Scores use the metrics from experiment 15.

| Prompt | Mode | Query rows | RGB PSNR (dB) | Luma SSIM | RGB MAE | Alpha PSNR (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tokyo | `query-hold-2-5` | 2,079,360 | 33.59 | 0.9853 | 1.637 | 74.69 |
| Tokyo | `query-half-2-5` | 2,079,360 | 33.66 | 0.9845 | 1.629 | 74.68 |
| Tokyo | `query-delta-2-5` | 2,079,360 | 31.67 | 0.9755 | 2.320 | 74.20 |
| Tokyo | `query-hold-4-5` | 2,010,048 | 32.86 | 0.9838 | 1.821 | 74.33 |
| Tokyo | `query-half-4-5` | 2,010,048 | 31.85 | 0.9803 | 2.095 | 74.14 |
| Tokyo | `query-delta-4-5` | 2,010,048 | 30.65 | 0.9705 | 2.705 | 73.40 |
| Tokyo | `query-half-2-46` | 1,940,736 | 30.14 | 0.9641 | 2.917 | 73.83 |
| Kyoto | `query-hold-2-5` | 2,079,360 | 38.18 | 0.9910 | 1.024 | 72.61 |
| Kyoto | `query-half-2-5` | 2,079,360 | 37.86 | 0.9910 | 1.047 | 72.13 |
| Kyoto | `query-delta-2-5` | 2,079,360 | 35.90 | 0.9854 | 1.410 | 71.33 |

With half of the queries refreshed at step 5, half gain improved RGB MAE slightly on Tokyo but lowered SSIM. On Kyoto it increased RGB MAE with essentially unchanged SSIM. Full gain reduced SSIM in both scenes. Repeating the half-gain approximation at steps 4 and 6 on Tokyo reduced SSIM to 0.9641. A lower local reconstruction error on the dense trajectory did not consistently translate to higher image fidelity.

### Timing

A is the dense control. B is `query-half-2-5`. AB and BA bracketed the other five single-step Tokyo variants. Each generation used a fresh process with the same executable and shared OS file cache. Wall time includes startup through PNG output and exit. Validation, warm-up, replay and profiling were off. Repeated outputs matched within each mode.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A steps 4–5 (s) | B steps 4–5 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 44.70 | 51.42 | 36.7448 | 43.0139 | 9.1430 | 9.4455 |
| BA | 38.20 | 48.67 | 30.5214 | 39.1193 | 7.5145 | 9.6554 |

The process average increased by 8.595 s. Of that difference, 7.373 s fell outside the step 4 and 5 timers. Two noisy pairs do not isolate the cost of the algorithm.

A separate local harness repeated steps 4 and 5 on copies of the same Tokyo latent. A and B were the same configurations as above. C used `query-half-4-5`. The four orders balance mean position across variants. Each B and C pass allocated fresh buffers, captured the dense result, ran the sampled step and released the buffers. The timers include both Euler updates and synchronization. They exclude latent copying and independent velocity comparison. Only the ordinary full run advanced the final image.

| Order | A steps 4–5 (s) | B steps 4–5 (s) | C steps 4–5 (s) |
| --- | ---: | ---: | ---: |
| ABC | 10.9592 | 7.8018 | 7.4104 |
| CBA | 9.0492 | 7.6975 | 6.6413 |
| BCA | 8.7875 | 10.0259 | 7.9081 |
| ACB | 9.0458 | 8.3776 | 6.4892 |
| Mean | 9.4604 | 8.4757 | 7.1122 |

B won three of four intervals, saving 0.9847 s on average (10.41%). C won all four and saved 2.3482 s on average (24.82%). Step 5 alone took 4.6701, 3.9526 and 2.7012 s on average. Dense step 4 also varied, averaging 4.7903, 4.5231 and 4.4111 s. Treat these as within-session observations. C had one standalone Tokyo run at 48.64 s and no separate paired process study.

All 554,496 step 4 velocity elements matched in every pass. Each variant reproduced its own step 5 velocity. Relative to A, the step 5 velocity errors were 5.57% for B and 6.96% for C. The harness reproduced the reference PNG after discarding the trial latents. No live sampling policy reproduced the reference, so retain full attention in the regular CLI.

### Reproduction

From a checkout with the prepared Tokyo and Kyoto fixtures, use a Python environment with NumPy and Pillow. Keep API Validation and check runs separate from timing. The arguments below include the live controls, with the main comparison repeated in reverse order after the other Tokyo candidates.

```bash
set -e
make -j4 build/bench_dit_throughput build/metal_test_dit_query
MTL_DEBUG_LAYER=1 ./build/metal_test_dit_query
out=$(mktemp -d build/dit-query.XXXXXX)
run_query() {
    local tag=$1 mode=$2 input=build/tokyo-1824
    if [[ "$tag" == k-* ]]; then input=build/kyoto-fox-wagasa-semi-realistic; fi
    local args=(./build/bench_dit_throughput --mode generate --ref-dir "$input"
                --width 1824 --height 1216 --steps 8 --metal-latency-trial
                --dit-experiment "$mode" --json-out "$out/$tag.json" --out-png "$out/$tag.png")
    if [[ "$tag" == *debug* ]]; then
        MTL_DEBUG_LAYER=1 "${args[@]}" > "$out/$tag.log" 2>&1
    else
        /usr/bin/time -p "${args[@]}" > "$out/$tag.log" 2>&1
    fi
}
run_query t-ab-a qkv-fused
run_query t-ab-b query-half-2-5
run_query t-hold2 query-hold-2-5
run_query t-delta2 query-delta-2-5
run_query t-hold4 query-hold-4-5
run_query t-half4 query-half-4-5
run_query t-delta4 query-delta-4-5
run_query t-ba-b query-half-2-5
run_query t-ba-a qkv-fused
run_query t-debug-check2 query-check-2-5
run_query t-debug-check4 query-check-4-5
run_query t-debug-multi query-half-2-46
run_query k-debug-control qkv-fused
for method in hold half delta; do
    run_query "k-debug-$method" "query-$method-2-5"
done
python3 tools/analyze_dit_cache.py "$out/t-ab-a.png" "$out"/t-*.log --json-out "$out/tokyo.json"
python3 tools/analyze_dit_cache.py "$out/k-debug-control.png" "$out"/k-*.log --json-out "$out/kyoto.json"
```

## Experiment 24 · Skipping contiguous DiT blocks

Does a stable change across a range of blocks predict where it is safe to reuse work? Experiment 15 always left the same number of fresh blocks on each side. Here the position can move, including all the way to the last block. The scope is the image stream in `bench_dit_throughput`. The text prefix, final AdaLN and projection, eight Euler updates and VAE still run. Each skipped block avoids its QKV, attention, output projection and MLP together.

### Prediction and storage

At boundary `i`, let `x[s,i]` be the BF16 image state before block `i` on step `s`. Boundary 32 follows the last block. The residual of a width-`w` span is `R[s,i] = x[s,i+w] - x[s,i]`. On a hit, add the **previous** step's residual to the **current** input in FP32 and round once to BF16. Subsequent blocks see this approximation.

For step 5, sample steps 3 and 4 at all 33 boundaries. For each of 8,664 rows `r`, take channel `512*j + (73*r + 37*j) % 512` for `j = 0..7`. Use the same 69,312 locations at every boundary. Score each candidate by the L2 norm of `R[4,i] - R[3,i]` divided by the L2 norm of `x[4,i+w]`. The score uses samples only. The residual applied on step 5 uses all 35,487,744 elements.

| Policy | Choice |
| --- | --- |
| `low`, `high` | Smallest or largest score. Ties prefer the lower index. |
| `relative` | Smallest score after replacing the denominator with the norm of `R[4,i]`. |
| `inner` | Smallest score among spans leaving at least one block fresh at both ends. |
| `center` | Centered span, keeping the same capture and ranking work for comparison. |
| `tail` | Fixed suffix. Save only the two endpoints at the preceding step. |

`skip-POLICY-WIDTH-STEPS` accepts widths 4, 8, 16 or 24 and strictly increasing one-based steps. Ranked modes and the center control need two fresh steps before each hit. The tail needs one. For width 16, ranked selection holds 33 full BF16 states plus two sets of samples (2,242.41 MiB in total). Width 24 needs only 18 full states and the samples. A fixed tail of any supported length uses 135.375 MiB. These are buffer sizes, excluding allocator overhead.

### Does the score transfer?

The M5 Max runs used W8A8, BF16 attention, 1824×1216, seed 42 and the original eight steps. Tokyo and Kyoto have 62 and 157 prefix tokens respectively. `skip-probe-16` ran every block under Metal API Validation, checked the sampled values on the CPU and reproduced both reference PNGs byte for byte. For each of the 14 adjacent-step comparisons, both normalizations preferred blocks 16–31. The mean Spearman correlation between successive rankings of the 17 spans was 0.976 on Tokyo and 0.980 on Kyoto (six transitions each).

The third column below predicts error using only steps 3–4. The fourth uses the dense probe at steps 4–5 to estimate the actual local error before the BF16 rounding at the span output. It never enters generation. SSIM comes from separate live generations that carried the approximation through the remaining steps.

| Scene | Block range | Predicted error | Local error | Final SSIM |
| --- | --- | ---: | ---: | ---: |
| Tokyo | 16–31 | 11.35% | 8.68% | 0.9835 |
| Tokyo | 7–22 | 18.99% | 13.84% | 0.9839 |
| Tokyo | 8–23 | 19.44% | 14.73% | 0.9817 |
| Tokyo | 14–29 | 34.29% | 25.57% | 0.9825 |
| Kyoto | 16–31 | 12.83% | 9.53% | 0.9911 |
| Kyoto | 7–22 | 18.84% | 14.74% | 0.9892 |

The rankings transfer between steps better than they predict final PNG similarity. On Tokyo, blocks 7–22 led to slightly higher SSIM than 16–31 despite a larger local error. On Kyoto the suffix was closer by both measures. Neither prompt shows a benefit from full dynamic ranking over a fixed suffix of the same width at step 5.

### Live PNGs

The control uses `qkv-fused` with paired gate/up. The table reports actual image block calls across eight steps. SSIM uses non-overlapping 8×8 luma tiles. RGB MAE is in 8-bit channel units. Equivalent PNGs share one row. The relative and low policies agreed on Tokyo at width 16. A fixed tail reproduced the low policy on both prompts at that width. The centered run also reproduced `cache-r8-5` from experiment 15 on Tokyo.

| Scene | Mode | Blocks | RGB PSNR (dB) | Luma SSIM | RGB MAE | Alpha PSNR (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tokyo | `skip-low-8-5` | 248 | 33.15 | 0.9854 | 1.712 | 74.61 |
| Tokyo | `skip-low-16-5` | 240 | 32.79 | 0.9835 | 1.848 | 74.26 |
| Tokyo | `skip-high-16-5` | 240 | 32.50 | 0.9825 | 1.832 | 74.42 |
| Tokyo | `skip-inner-16-5` | 240 | 32.99 | 0.9839 | 1.751 | 74.27 |
| Tokyo | `skip-center-16-5` | 240 | 32.03 | 0.9817 | 1.917 | 73.92 |
| Tokyo | `skip-low-24-5` | 232 | 32.58 | 0.9827 | 1.892 | 74.08 |
| Tokyo | `skip-tail-24-8` | 232 | 27.80 | 0.8805 | 4.608 | 39.63 |
| Tokyo | `skip-tail-16-46` | 224 | 28.67 | 0.9611 | 3.244 | 71.18 |
| Tokyo | `skip-tail-24-2468` | 160 | 18.94 | 0.7194 | 13.187 | 39.40 |
| Kyoto | `skip-low-16-5` | 240 | 38.21 | 0.9911 | 1.037 | 72.63 |
| Kyoto | `skip-inner-16-5` | 240 | 37.49 | 0.9892 | 1.108 | 71.58 |
| Kyoto | `skip-tail-24-8` | 232 | 30.19 | 0.8839 | 3.939 | 37.17 |

Every live skip changed pixels. With blocks 16–31 reused at step 5, at least one RGB channel changed by more than eight levels at 7.12% of Tokyo pixels and 2.32% of Kyoto pixels. This is a descriptive threshold. Moving the 24-block suffix from step 5 to step 8 on Tokyo reduced SSIM from 0.9827 to 0.8805. The late skip also affected alpha on both scenes. Reusing 16 blocks twice at steps 4 and 6 reduced Tokyo SSIM to 0.9611. The final step is a poor place to reuse a large residual on these inputs.

### Timing on Tokyo

A is `qkv-fused` and B is `skip-low-16-5`. Each pair used the same executable, a fresh process per image and the shared OS file cache. Wall time includes startup through PNG output and exit. Validation, warm-up and profiling were off. The two orders bracketed the other five ranked or centered runs. Individual step timers include GPU synchronization. CPU ranking and verification after the step timer count toward DiT and wall time.

| Order | A wall (s) | B wall (s) | A DiT (s) | B DiT (s) | A step 5 (s) | B step 5 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 27.75 | 36.31 | 23.4220 | 30.8729 | 2.8849 | 1.9982 |
| BA | 43.07 | 36.31 | 37.9181 | 30.5011 | 5.5278 | 2.0667 |
| Mean | 35.41 | 36.31 | 30.6701 | 30.6870 | 4.2063 | 2.0325 |

B saved time on step 5 in both pairs. It lost 8.56 s on the first complete PNG and won 6.76 s on the second. The mean process time increased by 0.90 s. The VAE alone averaged 3.14 s for A and 3.99 s for B. These pairs show substantial variation outside the changed work.

A separate local diagnostic added C, `skip-tail-16-5`. Each replay began with a copy of the same step 3 latent and a warm text prefix. Steps 3–5 include allocation, capture, ranking where applicable, Euler, synchronization, coverage checks and releasing the experimental buffers. The timer excludes input restoration, cross-run velocity comparisons and PNG generation. The four orders balance the mean position of each variant.

| Order | A steps 3–5 (s) | B steps 3–5 (s) | C steps 3–5 (s) |
| --- | ---: | ---: | ---: |
| ABC | 14.1843 | 12.6409 | 11.5230 |
| CBA | 14.2097 | 12.6749 | 14.3858 |
| BCA | 14.7094 | 12.7096 | 11.4987 |
| ACB | 13.6178 | 11.0858 | 10.9592 |
| Mean | 14.1803 | 12.2778 | 12.0917 |

B won all four three-step intervals and saved 13.42% on average. C won three and saved 14.73%. The 0.19 s difference between B and C is small compared with the spread. Step 5 alone averaged 5.273, 2.343 and 2.307 s respectively. All 554,496 velocity values matched across all passes on steps 3 and 4. B and C also matched each other on step 5, with 6.66% relative L2 error against A. Discarding the trial latents and resuming dense generation reproduced the control PNG.

### Maximum skip schedule

The most aggressive supported schedule, `skip-tail-24-2468`, executes 160 of 256 blocks. The two surrounding dense processes took 40.77 and 43.92 s. The trial took 27.17 s (35.84% below their mean), with DiT at 20.4166 s versus 35.573 s. SSIM fell to 0.7194. A single bracketed run describes the tradeoff on this input only.

With 6.77 s outside DiT on average in these controls, reaching 10 s would require cutting DiT by 90.93% at that same overhead. Even if all DiT time scaled linearly with block count and caching were free, removing 37.5% would project to 29.01 s. The estimate is sensitive to load and assumes equal block costs across steps. The measured trial was faster than this simple projection.

The benchmark checks per-step QKV order and paired gate/up counts. The independent analyzer reconstructs the selected spans and their source steps from the logs. `metal_test_dit_skip` checks the sampling layout, independent winners for all five ranking and control policies, the complete BF16 tail update and rejection of a stale source. Release binaries with embedded source and precompiled Metal were byte-identical to the previous build. Keep the production path unchanged.

### Reproduction

From a checkout with the prepared Tokyo and Kyoto fixtures, use a Python environment with NumPy and Pillow. Run with Metal API Validation disabled except where explicitly enabled. The timed groups run in fresh processes. The diagnostic probes also provide the hash-checked references.

```bash
set -e
make -j4 build/bench_dit_throughput build/metal_test_dit_skip
MTL_DEBUG_LAYER=1 ./build/metal_test_dit_skip
out=$(mktemp -d build/dit-skip.XXXXXX)
run_skip() {
    local tag=$1 mode=$2 input=build/tokyo-1824
    if [[ "$tag" == k-* ]]; then input=build/kyoto-fox-wagasa-semi-realistic; fi
    local args=(./build/bench_dit_throughput --mode generate --ref-dir "$input"
                --width 1824 --height 1216 --steps 8 --metal-latency-trial
                --dit-experiment "$mode" --json-out "$out/$tag.json" --out-png "$out/$tag.png")
    if [[ "$tag" == *debug* || "$mode" == skip-probe-* ]]; then
        MTL_DEBUG_LAYER=1 "${args[@]}" > "$out/$tag.log" 2>&1
    else
        /usr/bin/time -p "${args[@]}" > "$out/$tag.log" 2>&1
    fi
}
run_skip t-probe skip-probe-16
run_skip k-probe skip-probe-16
run_skip t-ab-a qkv-fused
run_skip t-ab-b skip-low-16-5
run_skip t-high skip-high-16-5
run_skip t-center skip-center-16-5
run_skip t-relative skip-relative-16-5
run_skip t-low8 skip-low-8-5
run_skip t-low24 skip-low-24-5
run_skip t-ba-b skip-low-16-5
run_skip t-ba-a qkv-fused
run_skip t-tail skip-tail-16-5
run_skip t-center-old cache-r8-5
run_skip t-inner skip-inner-16-5
run_skip t-final skip-tail-24-8
run_skip k-debug-low skip-low-16-5
run_skip k-debug-tail skip-tail-16-5
run_skip k-debug-inner skip-inner-16-5
run_skip k-debug-final skip-tail-24-8
run_skip t-debug-multi skip-tail-16-46
run_skip t-limit-a1 qkv-fused
run_skip t-limit-b skip-tail-24-2468
run_skip t-limit-a2 qkv-fused
cmp "$out/t-ab-b.png" "$out/t-tail.png"
cmp "$out/t-ab-b.png" "$out/t-relative.png"
cmp "$out/t-center.png" "$out/t-center-old.png"
cmp "$out/k-debug-low.png" "$out/k-debug-tail.png"
python3 tools/analyze_dit_cache.py "$out/t-probe.png" "$out"/t-*.log --json-out "$out/tokyo.json"
python3 tools/analyze_dit_cache.py "$out/k-probe.png" "$out"/k-*.log --json-out "$out/kyoto.json"
```

## Experiment 25 · H256 input quantization

The latency trial from experiment 7 already normalizes, rotates and quantizes an entire row in one dispatch. This experiment tests how the SIMD lanes share channels and where to put the rotation between the paired gate projection and MLP down. The control is `qkv-fused` from experiment 12. All modes use the same W8A8 weights, BF16 attention, seed 42, 1824×1216 and eight Euler updates on the M5 Max. Only the throughput benchmark includes the new kernels.

### Reassigning channels

Each half SIMD group owns a 256-channel segment. Each of its 16 lanes still processes 16 values. Each H4 stage combines sets of four channels. The last stage needs a different addition order to match the reference on this device.

| Version | Ownership within the segment | H4 stages 1 through 4 |
| --- | --- | --- |
| Control | Every sixteenth element | Shuffle, shuffle, local, local |
| `h256-v4` | Four groups of four adjacent elements, 64 apart | Local, shuffle, shuffle, local |
| `h256-v16` | Sixteen adjacent elements | Local, local, shuffle, shuffle |

Both trials read BF16 inputs in groups of four for attention output and MLP down, and write four adjacent INT8 codes per store. Before QKV and gate/up, AdaLN retains the original input loads and reduction order, then reads the normalized values in the new layout. All versions compute one FP32 scale per row with the original floor of 1e-12.

`h256-sweep` replays four quantizers per image block at step 2 on actual model inputs. Each invocation checks all 8,664 scales and either 35,487,744 or 106,463,232 codes against the ordinary result. An untimed initial pass warms each stage. Four timed passes rotate and reverse the order, with two copies of the control. Each interval includes dispatch and synchronization. Filling the destination with sentinel values and comparing bytes occur outside the timer.

Within each block take the median of the four samples per case. The reference is the mean of the two control medians. Each percentage is the median of the 32 paired percentage savings. The last column compares the two controls using the median absolute percentage gap relative to their mean. For the sum, add the four stage medians within each block before computing the comparison.

| Sweep | Quantizer | Reference (ms) | V4 saved | V16 saved | Control gap |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Pre-QKV AdaLN | 0.6706 | -4.13% | -0.43% | 10.77% |
| 1 | Attention output | 0.6469 | +6.93% | -0.41% | 16.80% |
| 1 | Pre-gate AdaLN | 0.6727 | -5.82% | +1.51% | 14.48% |
| 1 | MLP down input | 1.2029 | -3.01% | -5.31% | 15.54% |
| 1 | Sum | 3.3844 | -4.77% | -2.14% | 14.48% |
| 2 | Pre-QKV AdaLN | 0.5390 | +3.11% | +2.50% | 6.33% |
| 2 | Attention output | 0.4274 | -0.86% | +1.29% | 6.00% |
| 2 | Pre-gate AdaLN | 0.4317 | -0.33% | +2.35% | 5.21% |
| 2 | MLP down input | 1.5615 | +0.64% | -1.72% | 5.34% |
| 2 | Sum | 2.9897 | -0.47% | -0.21% | 3.97% |

The variants each won 12 of 32 blocks on the four-stage sum in the first sweep and 16 in the second. Their median differences were smaller than the control gaps. The sum of isolated timings includes four synchronization points, so it cannot directly predict the saving inside a batched block.

### Combining projection and rotation

Experiment 3's direct fusion used a different order for applying the activation and weight scales. `h256-gate` instead consumes four adjacent pairs of 64-channel gate and up panels. Each 32- or 64-row group completes a 256-channel segment. It applies the activation scale first, then the weight scale, and rounds SwiGLU to BF16 in registers before the V4 transform. A second kernel reduces the 48 partial maxima for each token to one row scale and writes INT8 codes.

The control runs the paired projection followed by the standard H256 kernel. Before timing, replay checks all 106,463,232 intermediate BF16 values, the INT8 codes and all row scales of each candidate at all 32 blocks of step 2. The timed fused path disables intermediate BF16 capture and continues to check codes and scales after each measurement. Only the ordinary result advances generation.

| Gate through quantization | Median (ms) | Paired saving | Faster blocks |
| --- | ---: | ---: | ---: |
| Control | 33.7340 | — | — |
| hgate32 | 39.9119 | -18.36% | 0/32 |
| hgate64 | 38.9223 | -15.24% | 0/32 |

Fusion removed a 203.06 MiB BF16 handoff but introduced 406.125 MiB of FP32 rotations and 1.59 MiB of maxima. These are intermediate sizes per full image block, excluding diagnostic buffers. The larger handoff and changed matmul scheduling are both potential costs. The two controls differed by a median 0.75%. Keep the separate dispatches.

### Matched replay and complete PNGs

`h256-steps` uses a cached text prefix. It runs the control and V16 once before measurement at step 1. Each step then measures all three variants twice in opposing orders on the same latent. The table sums the eight two-pass averages, excluding Euler and decoding. Every comparison covers all 554,496 velocity values. The control drives the sampler.

| Replay | Control (s) | V4 (s) | V4 saved | V16 (s) | V16 saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 37.6905 | 37.2858 | +1.07% | 35.3543 | +6.20% |
| 2 | 35.7379 | 36.7316 | -2.78% | 35.9936 | -0.72% |

In separate fresh processes A used `qkv-fused`, B used `h256-v4`, and C used `h256-v16`. The same executable ran in both orders with a shared OS file cache and no warm-up, profiling or validation. Wall time includes startup through PNG output and exit.

| Order | A wall (s) | B wall (s) | C wall (s) | A DiT (s) | B DiT (s) | C DiT (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ABC | 34.66 | 39.61 | 39.12 | 30.2321 | 34.5352 | 33.9579 |
| CBA | 37.43 | 37.10 | 39.34 | 32.2122 | 31.7503 | 33.9276 |
| Mean | 36.045 | 38.355 | 39.230 | 31.2221 | 33.1427 | 33.9428 |

The control itself ranged from 34.66 to 37.43 s. Mean VAE time also moved from 3.31 s in A to 3.84 s in B and 3.85 s in C despite identical VAE code. B won one order, C won neither. Their mean process times increased by 2.310 and 3.185 s respectively. V16 saved 6.20% in the first matched replay and lost 0.72% in the second. V4 went from a 1.07% saving to a 2.78% loss. These two rounds do not establish a consistent speedup. All timed Tokyo PNGs and both live Kyoto variants under Metal API Validation reproduced the corresponding reference bytes. The two prompts have 62 and 157 text tokens. There is no basis for changing the generation defaults.

### How much time does quantization account for?

A separate local diagnostic replayed every image block of Tokyo step 2 with the same input restored before each measurement. The ordinary path shares scratch between projections. Two additional controls wrote to four separate buffers. This allowed a fourth case to feed those exact codes and scales to their projections while omitting the four quantizer calls. All projections, attention and gate operations still ran. Each replay compared the BF16 attention output, SwiGLU and block residual, covering 177,438,720 values per pass. Only ordinary blocks advanced generation.

Four rotated passes per case gave block medians of 104.871 ms with shared scratch, 103.848 ms with separate buffers and 101.970 ms with the four quantizers omitted. Relative to the average of the two separate-buffer controls in each block, bypass was 1.14% faster at the median and won 25 of 32 blocks. The controls differed by 1.74% at the median. Precomputing activations for the exact same input is useful only as a diagnostic. The timing excludes capture, changes memory reuse and measures a single step.

At the fresh control mean of 36.045 s, work outside DiT accounted for 4.823 s. Holding that constant would leave 5.177 s for DiT to reach 10 s, requiring an 83.42% reduction. The measured cost of these quantizers is far too small to close that gap on its own.

### Reproduction

Use Bash with the two prepared fixtures. The analysis script verifies PNG hashes, rejects malformed timing or coverage data, and keeps instrumented totals out of the process comparison. The first sweep and first matched replay used the vector kernels before the gate experiment was added. The remaining runs used the final benchmark build. The commands repeat both passes on one build.

```bash
set -e
make -j4 build/bench_dit_throughput build/metal_test_dit_hadamard
MTL_DEBUG_LAYER=1 ./build/metal_test_dit_hadamard
out=$(mktemp -d build/dit-h256.XXXXXX)
run_h256() {
    local tag=$1 mode=$2 input=build/tokyo-1824
    if [[ "$tag" == k-* ]]; then input=build/kyoto-fox-wagasa-semi-realistic; fi
    local args=(./build/bench_dit_throughput --mode generate --ref-dir "$input"
                --width 1824 --height 1216 --steps 8 --metal-latency-trial
                --dit-experiment "$mode" --json-out "$out/$tag.json" --out-png "$out/$tag.png")
    if [[ "$tag" == *debug* ]]; then
        MTL_DEBUG_LAYER=1 "${args[@]}" > "$out/$tag.log" 2>&1
    else
        /usr/bin/time -p "${args[@]}" > "$out/$tag.log" 2>&1
    fi
}
run_h256 t-sweep h256-sweep
run_h256 t-steps h256-steps
run_h256 t-gate h256-gate
run_h256 t-abc-a qkv-fused
run_h256 t-abc-b h256-v4
run_h256 t-abc-c h256-v16
run_h256 t-cba-c h256-v16
run_h256 t-cba-b h256-v4
run_h256 t-cba-a qkv-fused
run_h256 t-sweep2 h256-sweep
run_h256 k-debug-v4 h256-v4
run_h256 k-debug-v16 h256-v16
run_h256 t-steps2 h256-steps
python3 tools/analyze_dit_hadamard.py "$out"/*.log --json-out "$out/results.json"
```

## Experiment 26 · Pipelining QKV and attention

Experiment 12 changed the batch layout inside one MPSGraph SDPA call. This experiment splits the 32 heads into independent calls. Can attention for one group start while later INT8 QKV projections are still running? The target remains one 1824×1216 PNG from a fresh process, M5 Max, eight steps, seed 42, W8A8 and full BF16 attention.

### Execution and checks

Each group owns Q, K, V and a head-major SDPA output in separate Metal buffers. The grouped 64×128 QKV template still uses a 4,096-channel gap between Q, K and V weights. Bind the first weight and scale of the current group and copy the corresponding cached text prefix. One final kernel reads adjacent pairs of heads directly from their group, applies H256 and computes one scale across all 4,096 channels per token. Projection and attention still use every valid query and key.

| Schedule | Command queues | When SDPA for group i can start |
| --- | --- | --- |
| Single | One | Encoded immediately after projection i on the same queue |
| Barrier | Two | After the last projection |
| Early | Two | After projection i |

The two-queue paths use the same signals, waits, buffers and graph shapes. Only the event value awaited by each SDPA changes. A return event orders the final quantizer and prevents reusing inputs or group buffers prematurely. This permits overlap. Only the timings can show whether it reduces latency.

### Graph shape and precision

On this device the graph shape affected BF16 rounding. With 8,664 queries, a synthetic sweep compared the first head against a 32-head call using the same Q, K and V. At both 8,726 and 8,821 keys, 8, 16, 17 and 18 heads changed results. The tested 19, 20 and 32 heads matched. This is an observation for those inputs and this runtime. It does not identify the algorithm inside MPSGraph.

* `2` uses two calls with 16 heads each. `4` uses four calls with 8 heads each.
* `19` uses two calls with 16 real and three zero heads each. The extra heads occupy the tails of the SDPA buffers. No projection computes those six heads and no quantizer reads them. Attention processes 18.75% more heads.
* `metal_test_dit_overlap` compares schedules at 65, 513 and 8,664 queries, including non-aligned tail tiles and both real prefix lengths. Deliberately changed prefix, Q, V and output values test the comparison itself. All 12 configurations passed Metal API Validation.

At Tokyo step 2 all cases reproduced the original Q, K and V, including the prefix. Each unpadded split changed **36,354,513 of 1,135,607,808** BF16 attention elements, **9,811,891** subsequent INT8 codes and **263,225 of 277,248** FP32 scale bit patterns across 32 blocks. Both schedules on two queues matched their own serial split, including those outputs. All padded cases matched the unsplit result. The sweep advances the original trajectory only.

### Matched block timings

Each interval starts with the prefix copy and ends after the attention output quantizer. It includes encoding and synchronization. Both controls run the ordinary fused QKV followed by token-major SDPA. The head-major control keeps one graph call and changes how the output is consumed. Before timing each variant in the first block, run it once. Rotate and reverse four measured passes per block. Input restoration, poisoning the destinations and comparing every output are outside the interval.

Take each case's median in a block, average the two control medians for the reference, then take the median of the 32 paired percentage savings. Positive values mean less time. The last two columns compare only Early to Barrier for the same split. Each sweep is a separate process.

| Through quantization | ms 1 | ms 2 | Saved 1 | Saved 2 | vs Barrier 1 | vs Barrier 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 56.187 | 64.434 | — | — | — | — |
| One head-major graph | 57.132 | 65.904 | -1.05% | -1.20% | — | — |
| 2 × 16 Single | 61.031 | 70.452 | -9.55% | -8.08% | — | — |
| 2 × 16 Barrier | 62.257 | 70.185 | -10.64% | -7.23% | — | — |
| 2 × 16 Early | 62.837 | 72.810 | -11.98% | -9.36% | +0.11% | -0.97% |
| 4 × 8 Single | 62.101 | 70.597 | -9.78% | -7.19% | — | — |
| 4 × 8 Barrier | 61.973 | 72.207 | -10.68% | -9.20% | — | — |
| 4 × 8 Early | 63.893 | 73.142 | -13.39% | -11.93% | -2.19% | -3.18% |
| 2 × (16 + 3) Single | 64.104 | 75.609 | -15.28% | -15.49% | — | — |
| 2 × (16 + 3) Barrier | 66.207 | 75.682 | -16.42% | -15.40% | — | — |
| 2 × (16 + 3) Early | 64.908 | 75.205 | -14.66% | -13.87% | +1.60% | +0.44% |

The median absolute gaps between the two controls were 2.22% and 2.61% of their means. Padded Early beat Barrier in 19 and 16 blocks, with paired savings of 1.60% and 0.44%. It beat the unsplit reference in 0 and 3 blocks. Starting earlier did not recover the cost of splitting.

A separate local diagnostic used Metal encoder timestamps on each projection and a one-thread marker on each side of every graph call. In each of 32 blocks at step 2, two passes compared the same group sizes and waits. For the padded split, the interval between the first graph's markers intersected the second projection in 60/64 Early samples and 0/64 Barrier samples. The median intersection was 36.24% of the Early span from first projection start to last marker end. The elapsed span from first projection start to last projection end grew to 2.38× the paired Barrier span at the median. These intervals include waits and scheduling. The markers bound possible concurrency without measuring simultaneous arithmetic. The comparison tables exclude this build.

### Matched eight-step replay

`overlap-steps` repeats the padded schedules and the control on the same latent twice per step in opposing orders after warming both graph shapes. Compare all 554,496 FP32 velocity elements on every pass. Only the control drives the Euler update. Sum the eight per-step means without prefix preparation, Euler updates or decoding.

| Schedule | Eight steps (s) | Saved | Faster steps |
| --- | ---: | ---: | ---: |
| Control | 33.8755 | — | — |
| Padded barrier | 37.8446 | -11.72% | 0/8 |
| Padded early | 36.6402 | -8.16% | 1/8 |

### Fresh processes and output

A uses `qkv-fused`, B uses `overlap-early19`, C uses `overlap-early2` and D uses `overlap-early4`. Each trial starts a new process with a shared OS file cache. Time includes initialization, the model, decoding, PNG writing and exit. No warm-up, profiling or Metal validation in these timings. Large variation in the first two controls prompted two more adjacent comparisons of A and B in ABBA order. The first column gives the execution order. All samples appear under their variant letter.

| Order | A wall | B wall | C wall | D wall | A DiT | B DiT | C DiT | D DiT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ABCD | 33.41 | 38.56 | 41.33 | 37.17 | 28.7444 | 33.0231 | 32.8537 | 32.3037 |
| DCBA | 51.03 | 52.35 | 42.17 | 40.66 | 45.5439 | 44.1473 | 36.1391 | 34.9172 |
| AB | 20.97 | 25.49 | — | — | 17.2461 | 21.7575 | — | — |
| BA | 25.92 | 25.06 | — | — | 21.6891 | 21.3422 | — | — |

All times are seconds. The control took 17.62 s longer in DCBA than in ABCD. VAE time in B also changed from 3.36 to 6.25 s without a VAE code change. C and D both lost to A in ABCD and beat it in DCBA, while producing the same modified PNG on Tokyo. Their two-run wall means do not establish a repeatable gain.

The ABBA set began about 282 seconds after the preceding Kyoto process. Its first run used the same control binary and input as before. We did not record a continuous GPU frequency or temperature trace, so the reason for the change in absolute time is unknown. The additional ABBA comparison averaged 23.445 s for A and 25.275 s for B. Across all four pairs the means were 32.8325 s and 35.3650 s. B was faster in 1 of the four pairs. In matched step replay, B took 8.16% longer than A. The padded path matched both Tokyo and Kyoto reference PNGs. Each unpadded split produced the same bytes as the other split within each scene.

| Output vs original | Same bytes | RGB PSNR (dB) | Luma SSIM | RGB MAE | Alpha PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tokyo B | Yes | — | 1.0000 | 0 | — |
| Tokyo C | No | 25.70 | 0.9478 | 3.680 | 71.84 |
| Tokyo D | No | 25.70 | 0.9478 | 3.680 | 71.84 |
| Kyoto B | Yes | — | 1.0000 | 0 | — |
| Kyoto C | No | 32.50 | 0.9700 | 1.553 | 69.59 |
| Kyoto D | No | 32.50 | 0.9700 | 1.553 | 69.59 |

Keep the existing full-head schedule. The fastest control took 20.97 s, including 17.2461 s of DiT. Holding the remaining 3.724 s fixed would leave 6.276 s for DiT, a 63.61% reduction. In a simple model that only overlaps two stages without changing their individual rates, even halving the entire DiT time would leave 12.35 s per image. This overstates the savings because only part of each image block can overlap. This estimate applies only to the stated scheduling model. The graph split offered no repeatable path to that saving. The regular generation executables retain 32 heads. The source-compiled Tokyo and precompiled Kyoto runs with the fused trial reproduced the original reference bytes under Metal API Validation.

### Reproduction

Run in Bash with the two prepared fixtures, NumPy and Pillow. The first sweep used the build before the mode lookup and shared AdaLN call were simplified. The remaining runs used the clean build. Repeat both sweeps with the current binary. The analyzer checks output hashes for controls, padded paths and replays. The separate timestamp diagnostic used an instrumented local build. The commands below reproduce the schedule and image comparisons. For the unpadded paths the analyzer reports RGB PSNR, mean absolute error, 8×8 luminance SSIM and separate alpha PSNR. It excludes validation and instrumented runs from process comparisons.

```bash
set -e
make -j4 build/bench_dit_throughput build/metal_test_dit_overlap
MTL_DEBUG_LAYER=1 ./build/metal_test_dit_overlap
out=$(mktemp -d build/dit-overlap.XXXXXX)
run_overlap() {
    local tag=$1 mode=$2 input=build/tokyo-1824
    if [[ "$tag" == k-* ]]; then input=build/kyoto-fox-wagasa-semi-realistic; fi
    local args=(./build/bench_dit_throughput --mode generate --ref-dir "$input"
                --width 1824 --height 1216 --steps 8 --metal-latency-trial
                --dit-experiment "$mode" --json-out "$out/$tag.json" --out-png "$out/$tag.png")
    if [[ "$tag" == *debug* ]]; then
        MTL_DEBUG_LAYER=1 "${args[@]}" > "$out/$tag.log" 2>&1
    else
        env -u MTL_DEBUG_LAYER /usr/bin/time -p "${args[@]}" > "$out/$tag.log" 2>&1
    fi
}
run_overlap t-sweep overlap-sweep
run_overlap t-abcd-a qkv-fused
run_overlap t-abcd-b overlap-early19
run_overlap t-abcd-c overlap-early2
run_overlap t-abcd-d overlap-early4
run_overlap t-dcba-d overlap-early4
run_overlap t-dcba-c overlap-early2
run_overlap t-dcba-b overlap-early19
run_overlap t-dcba-a qkv-fused
run_overlap t-sweep2 overlap-sweep
run_overlap t-steps overlap-steps
run_overlap k-debug-padded overlap-early19
run_overlap k-debug-two overlap-early2
run_overlap k-debug-four overlap-early4
run_overlap t-ab-a qkv-fused
run_overlap t-ab-b overlap-early19
run_overlap t-ba-b overlap-early19
run_overlap t-ba-a qkv-fused
python3 tools/analyze_dit_overlap.py build/latency-10s/control1.png "$out"/t-*.log --json-out "$out/tokyo.json"
python3 tools/analyze_dit_overlap.py build/kyoto-fox-wagasa-semi-realistic.png "$out"/k-*.log --json-out "$out/kyoto.json"
```

## Experiment 27 · Sustained DiT performance

Experiment 26 recorded 20.97–51.03 s for the same Tokyo control. This experiment asks how GPU frequency tracks that variation, and whether changing the submitting thread's quality of service (QoS) consistently reduces latency. All timed runs used the same M5 Max, macOS 26.7.3, the Tokyo seed-42 fixture, 1824×1216, eight complete steps, W8A8, BF16 attention and native VAE bottleneck attention. Every PNG matched the [reference hash](#metal-image-generation-experiments). Each row includes all launches in its group, with the OS file cache shared. There was no warm-up, Metal API Validation or operator profiling in these samples.

### Two bursts with the previous control

Q is the original `qkv-fused` binary from experiment 26 (SHA-256 prefix `5d0885542e06f8d3`). Each image ran in a fresh process. Wall time is `/usr/bin/time -p` through PNG writing and process exit. The table reports arithmetic means, including the first image. MHz is weighted by GPU active time. Power and temperature are time-weighted. GPU columns cover the DiT interval only.

| Five launches | Wall (s) | Setup (s) | DiT (s) | VAE (s) | GPU MHz | GPU W | GPU °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 45.608 | 3.295 | 37.376 | 3.901 | 681.68 | 13.91 | 64.62 |
| After 90 s | 40.140 | 1.682 | 34.279 | 3.581 | 740.30 | 16.15 | 65.02 |

Wall time ranged from 36.65 to 53.97 s. Setup alone took 10.47 s on the first launch. Even with unchanged code, adjacent images within a burst differed by up to 6.44 s when excluding the first launch of each burst. The 90 s pause cost 9 s per image over ten launches, taking the average including gaps to 51.89 s. System-wide GPU activity averaged 76.4% in the first eight seconds of the pause and 2.7% in the last eight. After the pause the first image took 40.81 s. The fourth was fastest. There is no matched uninterrupted series to estimate a cooling benefit.

Across the ten Q runs, the Pearson correlation between mean GPU MHz and DiT seconds was −0.54. Two runs in the second burst took 39.11 and 31.46 s at 765 and 779 MHz, respectively. Their mean GPU temperatures were 65.51 and 65.69 °C. These measurements cannot isolate scheduling, other clients or thermal limits. There was no telemetry for the historical 20.97 s run.

### Interleaved QoS trials

Both arms use the same instrumented benchmark executable (`ecc8b076fa13e779`), full 32-head graph, fused QKV and paired gate/up. N (`qkv-normal`) leaves the main thread at its observed user-interactive class. U (`qkv-user`) requests user-initiated QoS before Metal initialization. Neither changes the system power policy. Effective classes were 33 and 25 at launch and at all 128 step endpoints. All 144 readings of the system thermal state were fair. Low Power Mode stayed off at these checkpoints and all macmon samples reported AC power. Each pair consists of adjacent launches. The second series exchanges the two settings at every position.

| Order | N wall (s) | U wall (s) | U − N setup (s) | N DiT (s) | U DiT (s) | U wall wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NUUNUNNU | 42.4225 | 43.4400 | 1.8862 | 34.9750 | 34.2071 | 3/4 |
| UNNUNUUN | 50.4600 | 50.0950 | -0.9180 | 39.3802 | 39.5581 | 2/4 |
| Both | 46.4412 | 46.7675 | 0.4841 | 37.1776 | 36.8826 | 5/8 |

The last U in the first series spent 13.54 s in setup and took 60.63 s overall. It remains in the means. U won five of eight wall comparisons but only three DiT comparisons. The mean U minus N difference was +0.326 s for wall time, +0.484 s for setup and −0.295 s for DiT. The median paired wall difference was −0.785 s. The two series disagreed on the sign of both the wall and DiT means. In the first two pairs U ran at 89 and 57 MHz higher mean GPU frequency during DiT. With the launch-to-launch variation seen in Q, these results do not establish a sustained benefit. Keep the existing thread QoS. Neither benchmark mode changes normal generation.

The 32 gate/up panel uploads took 0.139–2.257 s, with a median share of 14.61% of setup across the 26 launches. They are part of DiT loading even though the benchmark reports their sum after the last step. The slowest setup still included 11.28 s outside those uploads.

### Timing checks and the 10 s budget

The runner reads line-buffered stage markers via a pseudo-terminal. It records selected `macmon 0.12.2` fields continuously at a requested 250 ms interval. The analyzer treats a reading as the mean over the preceding interval, clips both edge bins, flags intervals above 375 ms and rejects gaps of at least 500 ms. It estimates Q step boundaries by subtracting individual durations from the DiT completion time. N and U use native uptime timestamps immediately around each synchronized step. Across 5,178 readings, 21 intervals exceeded 375 ms. The longest was 453.6 ms. The DiT log marker followed the last native endpoint by at most 15.8 ms. Moving each full DiT window by ±250 ms changed its weighted mean by at most 5.25 MHz. These are device-wide estimates. A busy-cycle estimate sums MHz × active fraction × seconds, in millions of cycles. It includes concurrent work.

In a separate diagnostic build we enabled the existing batch profiler on every step. The two Tokyo outputs matched the reference. Within steps, N recorded 3.732 s between 191 batches (8.67% of the summed step times) and U recorded 2.364 s between 191 batches (5.51% of the summed step times). The sums of first-to-last GPU timestamps within batches were 38.775 and 40.176 s. These spans may include internal waits and other clients' work. Removing only the observed inter-batch gaps would leave most of the DiT time intact. These diagnostics are excluded from the launch comparisons.

In those same diagnostics, setup took 10.376 and 3.706 s. Loading the text encoder alone accounted for 6.442 and 1.711 s, with process-level increases in `getrusage(RUSAGE_SELF).ru_majflt` of 462,347 and 11 during that stage. The checkpoints use file-backed mappings. These counters cannot establish the cause of the variation, the number of physical reads, or an effect of QoS. Test bounded read-ahead for the text encoder separately and continue to measure end-to-end time. Faster loading alone cannot close the DiT gap.

The fastest timed launch took 34.90 s, with 30.3634 s in DiT. Holding the other 4.5366 s fixed would leave 5.4634 s for DiT, an 82.0% reduction. Even the faster 20.97 s observation in experiment 26 needed a 63.61% reduction at its own non-DiT cost. Keep the paired timing and output checks for future kernel trials.

### Reproduction

Use Python 3.11 or newer, `macmon` on PATH and the prepared Tokyo fixture. Each output directory must be new. Use the previous compiled executable with `--bin-dir` for Q if reproducing the exact original code. The updated binary also accepts Q. The analyzer checks the plan, binary consistency, stage times, input hashes recorded by the runner, per-step QoS for N/U, QKV coverage, and each PNG. Keep results from other hardware or launch classes separate.

```bash
set -e
make -j4 build/bench_dit_throughput
python3 -B tools/test_dit_sustained.py
out=$(mktemp -d build/dit-sustained.XXXXXX)
python3 -B tools/bench_dit_sustained.py "$out/burst" --order QQQQQ --blocks 2 --pause 90
python3 -B tools/bench_dit_sustained.py "$out/qos" --order NUUNUNNU
python3 -B tools/bench_dit_sustained.py "$out/reverse" --order UNNUNUUN
for series in burst qos reverse; do
    python3 -B tools/analyze_dit_sustained.py "$out/$series" --json-out "$out/$series.json"
done
```

The regular benchmark rejects profiling during a timed launch. To reproduce the batch diagnostic separately, use the following temporary copy. The local diagnostic also logged the three existing setup intervals and process resource counters. The batch spans use Metal timestamps and do not need those additional counters.

```bash
probe=$(mktemp -d build/dit-batches.XXXXXX)
cp -R Makefile src tools "$probe/"
sed -e '/warmup || profile_vae || dit_profile/s/MetalDiTProfile::Off/MetalDiTProfile::Batches/' \
    -e 's/bool profile_step = .*/bool profile_step = dit_profile == MetalDiTProfile::Batches;/' \
    src/main.hip > "$probe/src/main.hip"
make -C "$probe" build/bench_dit_throughput
for mode in qkv-normal qkv-user; do
    "$probe/build/bench_dit_throughput" --mode generate --ref-dir build/tokyo-1824 \
        --width 1824 --height 1216 --steps 8 --metal-latency-trial --profile-dit batches \
        --dit-experiment "$mode" --out-png "$probe/$mode.png" --json-out "$probe/$mode.json" \
        > "$probe/$mode.log"
    grep -F '[DiT profile]' "$probe/$mode.log"
    cmp "$probe/$mode.png" "$out/qos/01-01-N.png"
done
```

## Experiment 28 · Text encoder read-ahead

Experiment 27 saw text encoder (TE) loading vary by several seconds. Does reading ahead by one layer reduce *time to PNG*, and is there a benefit to changing the order of the copies? The benchmark keeps the Tokyo seed-42 inputs, M5 Max W8A8 with BF16 attention, `--metal-latency-trial --dit-fused`, the original 1824×1216 grid and eight steps. Timing runs use a fresh process without warm-up, profiling or Metal API Validation.

### Isolating TE load

L copies layers in numerical order. S copies them in order of their first projection in the checkpoint (0, 1, 10, 11, …), writing each to its original layer slot. R and T add `F_RDADVISE` to L and S respectively. The first request precedes the embedding copy. Each subsequent layer is requested just before copying the previous one. Only adjacent byte ranges of the seven INT8 projection weights in a layer are coalesced. A full pass issues 828 requests of 8 MiB each across 36 layers (6,624 MiB requested). The embedding, scales, vision weights and language model head receive no hints.

All arms use `mincore` before copying to sample one page near the midpoint of each 4 MiB interval, 149 in the embedding and 1,656 in the projections. A uses numerical order and requests an 8 MiB chunk only if at least one of its two sampled pages is absent. The samples are a snapshot and can miss evictions or holes. With `--fresh-te` the runner creates a distinct temporary APFS clone of the TE file before starting each process and checks for zero resident samples. The clones share storage. This isolates one file mapping without flushing system caches or establishing a cold SSD. Shared runs reopen the original checkpoint. DiT and VAE always use their original paths.

TE load includes file mapping, planning, sampling, advisory calls, uploads, allocation and unmapping. This interval lies within the existing setup timer. Encoding is separate. The short trials end after saving the 62×4,096 FP32 text features. All 48 tensors had SHA-256 prefix `34b985fcb40ec12a`. Each table entry is a median of four loads in seconds. The first screen balances positions and immediate predecessors within the four rows `LRTS RSLT STRL TLSR`. The second uses `LAAL ALLA`.

| Screen and initial residency | L normal | R ahead | S file order | T both | A adaptive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared, all 1,805 samples | 0.5682 | 0.6346 | 0.5719 | 0.5473 | — |
| Clone, 0 of 1,805 resident | 3.6669 | 1.2488 | 3.5513 | 1.2476 | — |
| Shared, 438 on first L, then 1,805 | 0.6470 | — | — | — | 0.5768 |
| Clone, 0 of 1,805 resident | 3.6555 | — | — | — | 1.3781 |

With zero sampled pages resident, R reduced median load time by 2.418 s (65.9%). T was within 2 ms of R. The first clone L took 6.163 s and remains in the data. L and R both recorded a median of 462,347 major faults in this screen despite the timing difference. These counters cannot measure physical reads. With a shared checkpoint R spent a median of 16.2 ms inside advisory calls and loaded more slowly than L. A skipped all requests on its four shared trials with all samples resident and issued all 828 on each clone. The first shared L in that screen took 3.101 s. Differences between L and A when every sample was resident reflect variation even with zero requests in both arms.

### Full generation

The four-arm screen and R series used executable `cb71a8a1e9b99aa3`. The A screen and three A series used `6d53a8827865f582`, which prepares the same chunk boundaries during sampling for all arms and checks the actual schedule length. Compare each treatment with L in the same series and binary. All 20 Tokyo PNGs matched the [reference bytes](#metal-image-generation-experiments). Wall time includes process exit (`/usr/bin/time -p`). PNG time ends at receipt of the CLI's save confirmation. TE load is already included in setup. Each row shows the median of adjacent paired differences in seconds, treatment minus L, regardless of launch order. Negative is faster.

| Mapping and order | Δ TE load | Δ setup | Δ DiT | Δ PNG | Δ wall | TE wins | Wall wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clone, LRRLRLLR | -2.1555 | -2.0909 | -0.3206 | -0.8207 | -0.8450 | 3/4 | 2/4 |
| Clone, LAAL | -2.3815 | -2.5111 | -1.7325 | -4.4959 | -4.5100 | 2/2 | 2/2 |
| Shared, ALLA | +0.1340 | +0.0762 | -2.1444 | -2.0735 | -2.0950 | 1/2 | 2/2 |
| Clone, ALLA | -2.5968 | -2.6142 | -0.3943 | -3.0863 | -3.0750 | 2/2 | 2/2 |
| Both A clone series | -2.5547 | -2.6142 | -0.3943 | -3.0863 | -3.0750 | 4/4 | 4/4 |

R won three of four load comparisons. In the last pair R needed 4.701 s to load, 0.953 s longer than L, but still finished the process 2.20 s sooner. The 72.68 s L, including 62.802 s in DiT, remains in the second pair. Its active-time-weighted GPU frequency averaged 443.5 MHz during DiT, compared with 1,477.2 MHz for the first L.

With zero resident samples, A issued the same 828 requests as R. In the two A clone series, loading saved 2.244–2.604 s in all four pairs. Wall savings were 1.38, 7.64, 2.96 and 3.19 s. The second included a 4.346 s shorter DiT. The last two pairs had less than 5 MHz difference in mean DiT frequency within each pair. These measurements support prefetching when none of the sampled pages are resident. They do not isolate a benefit of A over R on a fresh mapping.

All four shared launches had 1,805 resident samples and issued zero requests. A still finished 2.095 s sooner by the median paired difference. Its DiT was 2.144 s shorter and TE load 0.134 s longer. This is an indication of the variation between launches. Across all 20 runs, DiT varied by a factor of 3.82, while the device-wide estimate of active cycles during DiT varied by a factor of 1.11 (23.57–26.07 billion). For the next kernel comparison, record active cycles alongside wall time and interleave matched inputs. Other GPU clients can affect both metrics.

We collected 1,484 system-wide macmon samples at a requested 500 ms interval. One gap exceeded 750 ms. The largest gap was 752.5 ms. All samples indicated AC power. In separate Metal API Validation runs, an adaptive Kyoto generation matched the reference PNG and the Tokyo tensor matched with partial residency. Reading projection samples from even-numbered layers of a clone before launch produced 828 resident samples and 414 advisory calls.

The fastest of these 20 processes took 22.17 s (22.134 s to the PNG marker), including 17.75 s in DiT and 1.352 s in TE load. Keeping all non-DiT work at 4.42 s leaves 5.58 s for DiT, requiring a 68.6% reduction. Even the shortest DiT interval alone took 16.4481 s. Keep read-ahead in the benchmark. The two release executables and the existing DiT throughput benchmark rebuilt byte-for-byte identically to the merged baseline.

### Reproduction

Use Python 3.11 or newer, `macmon` (measured with 0.12.2), the prepared Tokyo fixture and the standard model paths. For clones, keep the results on the same APFS volume as the TE checkpoint. Use a new output directory for each series. The current executable supports all five arms. Recheck the sampled residency on each machine.

```bash
set -e
make -j4 build/bench_te_load
python3 -B tools/test_te_load.py
python3 -B tools/test_dit_sustained.py
out=$(mktemp -d build/te-load.XXXXXX)
python3 -B tools/bench_te_load.py "$out/screen"
python3 -B tools/bench_te_load.py "$out/fresh-screen" --fresh-te
python3 -B tools/bench_dit_sustained.py "$out/fresh" --order LRRLRLLR --interval 500 --fresh-te
python3 -B tools/bench_te_load.py "$out/adaptive-screen" --adaptive
python3 -B tools/bench_te_load.py "$out/adaptive-fresh-screen" --adaptive --fresh-te
python3 -B tools/bench_dit_sustained.py "$out/adaptive-fresh" --order LAAL --interval 500 --fresh-te
python3 -B tools/bench_dit_sustained.py "$out/adaptive-shared" --order ALLA --interval 500
python3 -B tools/bench_dit_sustained.py "$out/adaptive-fresh-reverse" --order ALLA --interval 500 --fresh-te
for series in screen fresh-screen adaptive-screen adaptive-fresh-screen; do
    python3 -B tools/bench_te_load.py "$out/$series" --analyze
done
for series in fresh adaptive-fresh adaptive-shared adaptive-fresh-reverse; do
    python3 -B tools/analyze_dit_sustained.py "$out/$series" --json-out "$out/$series.json"
done
```

## Experiment 29 · DiT pipeline threadgroup sizes

Can Metal compile faster INT8 projection kernels when it knows the threadgroup size? The fused M5 Max path already dispatches exactly 128 threads per group for image QKV, attention output, paired gate/up and wide down. We changed the pipeline descriptors for just those four functions. All variants use the generation shader source, original work grids, weights, arithmetic and buffer layouts. The text encoder, prefix, full 32-head BF16 SDPA, quantization and VAE use their normal pipelines.

The control uses the existing pipelines. The four candidates set `threadGroupSizeIsMultipleOfThreadExecutionWidth` (SIMD), `maxTotalThreadsPerThreadgroup` to 128 (cap), `requiredThreadsPerThreadgroup` to 128×1×1 (fixed), or all three together. The M5 Max on macOS 26.7.3 reported SIMD width 32 throughout. Its maximum changed from 1,024 to 128 for cap and all. The required shape changed from 0×0×0 to 128×1×1 for fixed and all. Static threadgroup memory stayed at 16 KiB for attention output and 32 KiB for each of the other three kernels. These readbacks check the settings. They cannot establish how many groups were resident on a GPU core.

### Rotated block replays

Each Tokyo run samples four of the 32 blocks at each step. The first sweep uses zero-based block indices congruent to the step index modulo eight. The second adds four modulo eight, giving 64 distinct input and block combinations. At each point an ordinary block establishes the reference. Replay restores the incoming BF16 residual, fills the other output buffers with a sentinel, and runs each candidate and two copies of the control four times in rotating and reversed order. All 1,536 replays matched Q, K, V including the prefix, attention output, SwiGLU and the outgoing residual byte for byte. Both PNGs matched the [Tokyo reference](#metal-image-generation-experiments).

The profiler synchronizes each operation. It measures GPU spans, while block wall time includes host dispatch and waits. Replay timing excludes restoration and verification. For each block take the median of four passes per setting and compare to the mean of the two control medians. The projection total sums the four GPU spans within each pass before taking the median. Entries show the first and second sweep medians across blocks. Positive savings mean faster. Control gap is the median absolute difference between the two controls relative to their mean.

| Stage | Control (ms) | Gap | SIMD | Cap | Fixed | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV | 13.588 / 12.651 | 4.68% / 5.91% | -0.71% / +0.02% | +0.90% / -0.91% | +0.39% / +0.60% | +0.12% / -1.42% |
| Attention output | 4.159 / 4.211 | 1.52% / 2.38% | +0.11% / -0.28% | +0.75% / -0.20% | +0.30% / -0.03% | +0.18% / -0.06% |
| Gate/up | 21.437 / 22.054 | 0.85% / 1.19% | +0.34% / -0.14% | +0.28% / -0.13% | +0.06% / +0.09% | -0.29% / +0.39% |
| MLP down | 11.735 / 12.099 | 0.98% / 1.11% | +0.17% / +0.57% | +0.43% / +0.40% | -0.17% / +0.21% | -0.52% / +0.62% |
| Four projections | 51.349 / 51.395 | 2.18% / 2.06% | -0.63% / -0.28% | +0.37% / -0.04% | +0.16% / +0.90% | -0.47% / +0.41% |
| SDPA | 32.649 / 34.046 | 2.28% / 2.17% | +0.42% / +0.17% | -0.34% / +0.03% | +0.19% / +1.31% | +0.06% / +0.60% |
| Block wall | 88.375 / 90.473 | 1.90% / 2.50% | -0.38% / -0.31% | -0.11% / +1.00% | +0.47% / +0.94% | -0.75% / +0.45% |

Cap led the first sweep on the projection total, so we kept it for the shifted sweep and both subsequent comparisons. It beat both controls on 14 of 32 blocks in the first sweep and 11 in the second. Its 0.37% median saving became a 0.04% slowdown. The duplicate controls differed more than any of the four projection totals changed. Even the unmodified attention operation varied across trials.

### Matched steps and independent launches

The matched comparison runs the entire image forward pass twice per arm per step in DCCD order on odd-numbered steps and CDDC on even-numbered steps. D uses the default pipelines, C caps all four at 128. Two extra passes at step one warm the pipelines and populate the text cache. Each pass starts with the same latent for that step and checks all 554,496 FP32 velocity elements. Only the control advances Euler. The table sums the two-pass means over eight steps. It excludes warm-up, prefix fill, Euler, checking and decoding. All 64 timed velocities and four warm-up velocities matched.

| Replay | D (s) | C (s) | C saving | C step wins | D Gcycles | C Gcycles | C cycle wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 26.3851 | 26.5154 | -0.49% | 4/8 | 25.200 | 25.241 | 3/8 |
| After | 28.2136 | 27.4587 | +2.68% | 7/8 | 24.017 | 23.863 | 5/8 |

We ran these comparisons immediately before and after the eight independent launches. C changed from 0.49% slower to 2.68% faster. Its estimated active cycles changed by +0.16% and −0.64%, respectively. In the second comparison the first step alone accounted for 0.384 s of the 0.755 s difference. The sweeps used the initial benchmark build. Both matched comparisons and the fresh launches used one clean rebuild after adding a duplicate-option check and removing an unused include and a redundant copy outside the step timer. Shader code, block replays and timing boundaries were unchanged.

Each of the eight processes started without warm-up, profiling or validation. The executable, Tokyo seed-42 inputs, 1824×1216 dimensions, eight steps, W8A8 and `--metal-latency-trial --dit-fused` were fixed. The OS file cache was shared. The cap arm creates its additional pipelines in setup. PNG time ends at the CLI save marker. Wall time (`/usr/bin/time -p`) includes process exit. GPU MHz is weighted by device active time over DiT. Cycle estimates integrate frequency times active fraction over the measured intervals using system-wide `macmon 0.12.2` readings at a requested 500 ms interval. They include other GPU clients.

| Run | Setup (s) | DiT (s) | GPU MHz | Gcycles | VAE (s) | PNG (s) | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-01-D | 1.318 | 26.9893 | 927.6 | 25.030 | 3.014 | 31.662 | 31.69 |
| 01-02-C | 1.101 | 29.1376 | 852.8 | 24.839 | 3.443 | 34.019 | 34.05 |
| 01-03-C | 1.414 | 27.1911 | 923.8 | 24.463 | 2.972 | 31.952 | 31.98 |
| 01-04-D | 0.966 | 26.4806 | 902.9 | 23.613 | 2.964 | 31.022 | 31.08 |
| 01-05-C | 1.409 | 27.8597 | 871.0 | 24.144 | 3.240 | 32.952 | 32.98 |
| 01-06-D | 1.016 | 29.4710 | 829.6 | 24.393 | 3.849 | 34.688 | 34.72 |
| 01-07-D | 1.363 | 31.6474 | 765.5 | 24.028 | 3.009 | 36.362 | 36.39 |
| 01-08-C | 1.012 | 28.4805 | 881.3 | 25.026 | 3.242 | 33.042 | 33.07 |

C won two of four comparisons for wall, PNG, DiT and active cycles. Average time to PNG was 33.434 s for D and 32.991 s for C. Time through exit averaged 33.47 s for D and 33.02 s for C. The four wall differences (C minus D) were +2.36, +0.90, −1.74 and −3.32 s. In the last pair C ran at 116 MHz higher mean GPU frequency during DiT and consumed an estimated 998 million more active cycles. Across all four pairs C averaged 0.480 s less DiT time but 352 million more active cycles. Timing variation prevents attributing the mean saving to the cap.

### Remaining cost

How much work would remain if a kernel took no time? A separate local build of `1e78d13` used the same fused flags and shader source. On the first sweep's 32 samples, run the block normally to fill its buffers, then replay the identical incoming residual. Omit only the dispatches for selected outputs already in those buffers. For each sample, alternate all seven combinations of QKV, SDPA and paired gate/up with two full controls, four times each. Compare the same six BF16 buffers after every pass. All 1,152 comparisons and the Tokyo PNG matched. This diagnostic is separate from the pipeline benchmark and requires identical inputs.

We timed each whole block through completion without per-operator waits, excluding restoration and comparisons. Using the same per-block medians and duplicate control average as in the sweeps, the median full block took 86.469 ms. The median control gap was 2.21%. With SDPA omitted it was 52.933 ms. Omitting SDPA and gate/up together left 31.479 ms. Omitting all three left 19.707 ms (17.254–22.891 ms), still including quantization, the attention output projection, MLP down and residuals. No single omission or pair reached the per-block budget below. Two of the 32 medians exceeded it even with all three omitted. Real steps have different inputs and the GPU operating point can change between runs. These measurements do not predict a generation time or establish that any cross-step reuse is exact.

The fastest fresh process (D) took 31.08 s, with 26.4806 s in DiT. Holding other work at 4.5994 s leaves 5.4006 s for DiT, a 79.6% reduction. Dividing that time by 256 gives 21.10 ms per image block, including a share of the other DiT work. Ending at the PNG marker (31.022 s) instead leaves 5.458 s for DiT, or 21.32 ms per block. Keep the original pipelines. Both generation binaries and the existing throughput and TE benchmarks rebuilt byte-identically to the merged baseline. Separate Metal API Validation runs of cap and all on Kyoto matched the reference PNG.

### Reproduction

Use the M5 Max, the macOS 26 SDK or newer, Python 3.11 or newer, macmon and the prepared Tokyo fixture from the top of this page. Keep probe timings separate from generation. The diagnostic JSON includes all replays in its DiT timer. The standalone analysis checks the effective pipeline states, dispatch counts, sample order, timing constraints and PNG hash. The local matched comparisons also recorded macmon during the timestamped passes.

```bash
set -e
make -j4 build/bench_dit_pipeline
python3 -B tools/test_dit_pipeline.py
out=$(mktemp -d build/dit-pipeline.XXXXXX)
pipeline_probe() {
    local name=$1 mode=$2
    env -u MTL_DEBUG_LAYER ./build/bench_dit_pipeline --mode generate --ref-dir build/tokyo-1824 \
        --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused \
        --pipeline-experiment "$mode" --json-out "$out/$name.json" --out-png "$out/$name.png" \
        > "$out/$name.log" 2>&1
    python3 -B tools/analyze_dit_pipeline.py "$out/$name.log" --json-out "$out/$name-summary.json"
}
pipeline_probe sweep sweep
pipeline_probe shift sweep-shift
pipeline_probe before steps-cap
python3 -B tools/bench_dit_sustained.py "$out/fresh" --order DCCDCDDC --interval 500
python3 -B tools/analyze_dit_sustained.py "$out/fresh" --json-out "$out/fresh-summary.json"
pipeline_probe after steps-cap
```

## Experiment 30 · Head-major attention and INT8 projection stores

Experiments [12](#experiment-12--attention-layouts-and-qkv-fusion) and [13](#experiment-13--int8-projection-stores) tested these two changes separately. Do the savings add up when the attention output feeds the specialized INT8 projection directly? This experiment combines the existing kernels in `bench_dit_throughput`. It changes no shader source. All four paths use the same W8A8 weights, all 8,664 image rows, 32 BF16 heads, grouped fused image QKV, paired gate/up weights, wide down, the latency trial, native VAE mid attention and all five MPS upsampling stages.

| Arm | `--dit-experiment` | SDPA output and H256 input | INT8 projection stores |
| --- | --- | --- | --- |
| Q | `qkv-fused` | Token-major, 1 × 32 heads | Original |
| H | `attn-combo` | Head-major, 4 × 8 heads | Original |
| V | `i8-tuned` | Token-major, 1 × 32 heads | Four adjacent channels per thread |
| J | `joint-layout` | Head-major, 4 × 8 heads | Four adjacent channels per thread |

H and J use one MPSGraph call for all heads. H256 reads adjacent heads and emits token-major INT8 codes with one FP32 scale per token. V and J specialize the attention output, gate/up and MLP down stores. QKV and the text prefix are common to all arms. Q uses the throughput benchmark's prefix path, which still executes the last prefix block in full. The generation executable's `--dit-fused` path has a different prefix implementation. Compare arms within this binary.

### Matched eight-step comparisons

The M5 Max ran the Tokyo seed-42 fixture at 1824×1216 on macOS 26.7.3. Each step repeats the four complete image forward passes in both orders on the same latent. The first four orders are QHJV, HVQJ, VJHQ and JQVH. Each is followed by its reverse. Steps 5–8 repeat the schedule. The second trajectory rotates every order by two positions. Across trajectories each arm occupies each of the four positions exactly once per step. Two extra passes per trajectory warm Q and J after prefix preparation. All 128 measured passes and four warm-ups matched the 554,496 FP32 velocity values for their step. Only Q advances Euler.

Times include encoding and GPU completion. They exclude prefix preparation, warm-up, validation, Euler updates, decoding and PNG writing. Average the two passes per arm per step, then sum over steps. The combined row uses all four observations per step. The interaction is J − H − V + Q. A negative value means the combination saved more than the two separate changes predict. Wins count the steps where J beat Q.

| Replay | Q (s) | H (s) | V (s) | J (s) | J − Q | Interaction | J wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 28.7012 | 28.1092 | 28.1133 | 27.5685 | -1.1326 | 0.0471 | 7/8 |
| Shifted | 27.2846 | 27.1515 | 25.8558 | 26.1959 | -1.0887 | 0.4732 | 7/8 |
| Pooled | 27.9929 | 27.6304 | 26.9845 | 26.8822 | -1.1107 | 0.2601 | 8/8 |

Compared with Q, H saved 1.30%, V saved 3.60% and J saved 3.97% in the pooled replays. J saved 0.2601 s less than the sum of the two individual savings. It beat Q in seven steps in each trajectory and in all eight after pooling. Compared with V, J was 0.5448 s faster before the independent launches but 0.3401 s slower after them. Only three pooled steps favored J over V. The data support an improvement over Q. They do not show a consistent additional saving from head-major SDPA once four-channel stores are enabled.

The cycle estimates use system-wide `macmon 0.12.2` samples requested every 500 ms. Multiply frequency by active fraction and time inside each interval, clipping both ends against the native monotonic clock. Other GPU clients contribute to these estimates. The table uses billions of active GPU cycles.

| Replay | Q (Gcycles) | H (Gcycles) | V (Gcycles) | J (Gcycles) | J − Q | Interaction | J wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 24.7266 | 24.6054 | 24.3807 | 24.1974 | -0.5292 | -0.0621 | 8/8 |
| Shifted | 24.8025 | 24.5508 | 23.6510 | 23.5918 | -1.2107 | 0.1926 | 7/8 |
| Pooled | 24.7646 | 24.5781 | 24.0159 | 23.8946 | -0.8700 | 0.0652 | 8/8 |

Q / J averaged 862.4 / 878.1 MHz before the first series of launches and 910.1 / 905.5 MHz afterward, weighted by active time. Shifting the intervals by ±250 ms gave J cycle savings from +1.57% to +5.52% across the two trajectories, including the unshifted estimates. The four traces had 1,926 readings in total. The longest gap was 592.5 ms.

### Independent launches

The first eight fresh processes (A) ran between the two matched comparisons in QJJQJQQJ order. The first Q spent 6.9322 s in setup, compared with 0.8699 s for the next J. This gap prompted a second series (B) in JQQJQJJQ order after the shifted comparison. All 16 processes ran with the same executable, shared OS file cache and no warm-up, profiling, API validation or explicit cache manipulation. Series B started 218.7 s after the shifted trace ended. Both series include every launch. PNG time ends at the save marker. Wall time includes exit, measured with `/usr/bin/time -p`. GPU MHz is weighted by active time during DiT.

| Run | Setup (s) | DiT (s) | GPU MHz | Gcycles | VAE (s) | PNG (s) | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A01-Q | 6.932 | 24.0275 | 1015.2 | 24.277 | 2.738 | 34.611 | 34.63 |
| A02-J | 0.870 | 22.9447 | 1039.6 | 23.637 | 2.731 | 27.401 | 27.43 |
| A03-J | 0.946 | 24.3147 | 958.4 | 23.143 | 2.658 | 28.323 | 28.35 |
| A04-Q | 0.914 | 26.1775 | 921.2 | 23.919 | 2.925 | 30.432 | 30.47 |
| A05-J | 1.090 | 26.0945 | 930.6 | 24.080 | 3.003 | 30.652 | 30.69 |
| A06-Q | 1.268 | 27.2314 | 938.2 | 25.486 | 3.158 | 32.002 | 32.03 |
| A07-Q | 0.984 | 27.1528 | 935.5 | 25.309 | 2.942 | 31.400 | 31.43 |
| A08-J | 0.843 | 23.9811 | 980.6 | 23.369 | 2.724 | 27.839 | 27.87 |
| B01-J | 0.895 | 16.4675 | 1466.8 | 23.962 | 2.337 | 20.056 | 20.08 |
| B02-Q | 0.957 | 18.6224 | 1313.6 | 24.303 | 2.356 | 22.307 | 22.33 |
| B03-Q | 1.416 | 21.5804 | 1161.2 | 24.777 | 2.445 | 25.933 | 25.97 |
| B04-J | 1.504 | 19.7507 | 1204.2 | 23.535 | 2.703 | 24.495 | 24.53 |
| B05-Q | 1.447 | 23.0635 | 1087.1 | 24.745 | 2.708 | 27.755 | 27.80 |
| B06-J | 1.565 | 28.6695 | 858.2 | 24.558 | 3.499 | 34.226 | 34.26 |
| B07-J | 0.959 | 27.8425 | 839.6 | 23.171 | 3.052 | 32.273 | 32.30 |
| B08-Q | 0.890 | 26.8472 | 877.8 | 23.447 | 3.031 | 31.142 | 31.17 |

| Series | Q PNG (s) | J PNG (s) | Q DiT (s) | J DiT (s) | J PNG wins | J DiT wins | J cycle wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 32.111 | 28.554 | 26.147 | 24.334 | 4/4 | 4/4 | 4/4 |
| B | 26.784 | 27.763 | 22.528 | 23.183 | 2/4 | 2/4 | 4/4 |
| Pooled | 29.448 | 28.158 | 24.338 | 23.758 | 6/8 | 6/8 | 8/8 |

Across both series Q averaged 29.479 s through exit and J averaged 28.189 s. The mean J minus Q differences were -0.767 s in setup, -0.580 s in DiT and -1.290 s through PNG. The median paired PNG difference was -1.773 s. Omitting each pair in turn gave mean PNG differences from -2.398 to -0.444 s.

Average estimated DiT cycles fell from 24.533 to 23.682 billion (3.47%). The series gave different estimates. J minus Q averaged -3.557 s through PNG in A and +0.978 s in B. In B's third pair GPU frequency during DiT averaged 1,087 MHz on Q and 858 MHz on J. J used slightly fewer estimated active cycles but needed 5.606 s longer in DiT and 6.47 s longer through PNG. The variability in frequency and setup makes the pooled process difference an unreliable estimate of the kernel change alone.

### Segment checks

A separate local build wrapped the existing block code in the same throughput benchmark. It sampled four blocks per step, visiting each layer once. Both segments started from the original BF16 residual for that segment. The first ran SDPA, H256 quantization and the attention output projection through its gated residual. QKV was already available. The second ran AdaLN, both quantizations, gate/up, SwiGLU and MLP down through the next residual. Only V changes the MLP. Each segment includes dispatch and one final wait, with no added synchronization between operators. Restoration and checks are outside the timer.

Each setting ran four times per sample, alternating the rotated order and its reverse. Two copies of Q provide a control gap. The control is the mean of their per-block medians. Savings use paired differences before taking the median over the 32 blocks. Wins require beating both controls. All 1,024 timed replays matched the BF16 attention or SwiGLU output, the INT8 projection inputs, FP32 scale bits and updated residual. Head-major comparisons used a byte permutation of the reference.

| Segment | Arm | Control (ms) | Gap | Saved (ms) | Saving | P25 / P75 | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Attention | H | 49.814 | 1.96% | +0.615 | +1.33% | -1.37% / +3.59% | 14/32 |
| Attention | V | 49.814 | 1.96% | +0.156 | +0.40% | -2.61% / +2.97% | 13/32 |
| Attention | J | 49.814 | 1.96% | +0.773 | +1.56% | -0.14% / +3.80% | 16/32 |
| MLP | V | 36.201 | 2.59% | +1.093 | +4.26% | -0.01% / +6.73% | 23/32 |

J saved a median 1.56% in the attention segment, below the 1.96% gap between identical controls. The MLP segment showed a clearer effect. Four-channel stores saved a median 4.26% and beat both controls on 23 of 32 inputs. Compare each segment within its own run because the extra waits and different GPU frequencies prevent adding those medians to predict a complete image.

Keep `joint-layout` in the benchmark. The rebuilt release binaries, TE and pipeline benchmarks and shader sources matched the merged baseline byte for byte. All 19 Tokyo outputs and a separate Kyoto generation with Metal API Validation and 157 prefix tokens matched their reference PNGs. A focused follow-up can compare the MLP changes alone against the generation executable's fused prefix path.

The fastest launch (B01-J) reached the PNG marker in 20.056 s and exited in 20.08 s. DiT took 16.4675 s. With the other 3.589 s held fixed, the 10 s PNG goal leaves 6.411 s for DiT, requiring a further 61.1% reduction. That is 25.04 ms per image block including a share of the remaining DiT work.

### Reproduction

Use Bash on M5 Max with Python 3.11 or newer, macmon and the two prepared inputs. The commands below reproduce the matched trajectories, independent launches and Kyoto validation. Keep the step replay processes out of generation latency figures.

```bash
set -e
make -j4 build/bench_dit_throughput
python3 -B tools/test_dit_joint.py
out=$(mktemp -d build/dit-joint.XXXXXX)
python3 -B tools/bench_dit_joint.py "$out/before" --capture joint-steps
python3 -B tools/bench_dit_sustained.py "$out/fresh" --order QJJQJQQJ --interval 500
python3 -B tools/bench_dit_joint.py "$out/after" --capture joint-shift
python3 -B tools/bench_dit_sustained.py "$out/reverse" --order JQQJQJJQ --interval 500
python3 -B tools/bench_dit_joint.py "$out/before" "$out/after" --json-out "$out/matched.json"
for series in fresh reverse; do
    python3 -B tools/analyze_dit_sustained.py "$out/$series" --json-out "$out/$series.json"
done
MTL_DEBUG_LAYER=1 ./build/bench_dit_throughput --mode generate \
    --ref-dir build/kyoto-fox-wagasa-semi-realistic --width 1824 --height 1216 --steps 8 \
    --metal-latency-trial --dit-experiment joint-layout --out-png "$out/kyoto.png"
cmp "$out/kyoto.png" build/kyoto-fox-wagasa-semi-realistic.png
```

## Experiment 31 · Fused MLP projection stores

[Experiment 30](#experiment-30--head-major-attention-and-int8-projection-stores) found a larger change in the MLP than in attention. Which MLP projection accounts for it? The separate `bench_dit_stores` executable uses the generation path's `--metal-latency-trial --dit-fused` prefix. It checks that prefix preparation executes 32 QKV and 31 gate/up dispatches. The last prefix layer stops at K/V. The image path retains all 8,664 rows, original QKV, SDPA and attention output, BF16 activation boundaries, W8A8, the default quantizer and wide down. All arms prepare the same pipelines from the same source. No new Metal shader is needed.

| Launch | `--pipeline-experiment` | Gate/up | Down |
| --- | --- | --- | --- |
| O | `base` | Grouped paired | Generic wide |
| G | `gate4` | `guvec4` | Generic wide |
| W | `down4` | Grouped paired | `down_v4` |
| Y | `both4` | `guvec4` | `down_v4` |
| K | `down1` | Grouped paired | `tgwide` |

All three down kernels use 64 × 128 tiles, four SIMD groups and panels of eight token tiles. The two specialized kernels differ only in the number of adjacent output channels written per thread. Comparing `down4` to `down1` isolates that change. The comparison to the generic wide kernel also includes specialization of the gated residual operation and its scaling expression.

### Matched block replays

The M5 Max ran the Tokyo seed-42 fixture at 1824×1216 for eight steps on macOS 26.7.3. The two sweeps use the [experiment 29 schedule](#experiment-29--dit-pipeline-threadgroup-sizes), visiting each layer at two different steps. Each of the 64 samples has four rotated and reversed runs per setting, including a second copy of the base configuration. Each replay restores the input residual and fills the other output buffers with a sentinel. All 1,536 replays matched BF16 Q, K, V including the prefix, attention output, SwiGLU and the outgoing residual byte for byte.

The profiler synchronizes each operator to measure its GPU time. Block wall time also includes dispatch and waits. Per sample, compare the median of four passes against the mean of the two control medians. For the control gap, divide the absolute difference of the two medians by their mean for each sample, then report the median ratio. Each entry shows the first sweep followed by the shifted sweep. Positive savings favor the candidate. Wins require beating both controls.

| Metric | Arm | Control (ms) | Gap (%) | Saved (%) | Wins out of 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate/up | gate4 | 18.74 / 23.32 | 2.03 / 1.78 | +1.01 / +2.00 | 15 / 21 |
| Gate/up | both4 | 18.74 / 23.32 | 2.03 / 1.78 | +0.66 / +2.40 | 13 / 21 |
| Down | down1 | 10.13 / 12.75 | 1.75 / 1.65 | +2.06 / +2.80 | 21 / 24 |
| Down | down4 | 10.13 / 12.75 | 1.75 / 1.65 | +5.62 / +6.51 | 27 / 29 |
| Down | both4 | 10.13 / 12.75 | 1.75 / 1.65 | +5.72 / +6.68 | 26 / 27 |
| Four projections | down4 | 42.77 / 54.06 | 2.07 / 2.81 | +0.80 / +1.23 | 16 / 18 |
| Four projections | both4 | 42.77 / 54.06 | 2.07 / 2.81 | +1.98 / +2.57 | 19 / 17 |
| Block wall | gate4 | 75.80 / 96.48 | 2.46 / 2.66 | -0.06 / +0.35 | 9 / 11 |
| Block wall | down1 | 75.80 / 96.48 | 2.46 / 2.66 | +0.84 / +1.78 | 12 / 16 |
| Block wall | down4 | 75.80 / 96.48 | 2.46 / 2.66 | +1.12 / +1.75 | 14 / 12 |
| Block wall | both4 | 75.80 / 96.48 | 2.46 / 2.66 | +1.22 / +1.62 | 16 / 15 |

Isolating the store width, down4 saved a median 3.49% over down1 on the first sweep and 3.93% on the shifted sweep. It won 25 and 27 of 32 direct comparisons. The gate4 saving was below the control gap on the first sweep and just above it on the second. No setting saved more than the duplicate control gap in the median block wall time on either sweep.

### Matched DiT steps

Each candidate has its own paired trajectory. The benchmark runs the control and candidate in ABBA order on odd steps and BAAB on even steps. Two extra passes warm both arms and populate the text cache. All 192 measured passes and 12 warm-ups matched every one of the 554,496 FP32 velocity values for their step. Only the control advances Euler. Each time below totals the two-pass means over eight steps. It covers image forward dispatch through GPU completion, excluding warm-up, prefix fill, validation, Euler, VAE and writing the PNG.

| Candidate | Base (s) | Trial (s) | Saved (%) | Wins / 8 | Base MHz | Trial MHz | Cycle saving (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gate4 | 24.7948 | 24.8514 | -0.23 | 6 | 965.3 | 961.5 | +0.70 |
| down4 | 24.0505 | 23.8583 | +0.80 | 4 | 998.9 | 990.7 | +1.49 |
| both4 | 30.5536 | 30.6964 | -0.47 | 4 | 825.6 | 815.8 | +1.07 |
| down1 | 26.5400 | 25.6333 | +3.42 | 8 | 904.6 | 925.0 | +1.20 |
| down4 repeat | 25.1597 | 25.0073 | +0.61 | 5 | 957.9 | 963.3 | +0.04 |
| down1 repeat | 26.9953 | 26.6754 | +1.18 | 5 | 892.5 | 900.3 | +0.33 |

The two down4 trajectories saved +0.80% and +0.61%. They averaged 24.6051 s for the control and 24.4328 s for the candidate (+0.70% saved, 9/16 wins). The scalar down1 repeat was added after the first down1 run won all eight steps. It saved +1.18% on the repeat. The two scalar trajectories together saved +2.29% (13/16 wins). These are separate comparisons with their own controls. Both down1 runs had a frequency advantage, about 20 MHz and 8 MHz respectively. The direct width comparison in the block replays avoids comparing absolute times across processes.

GPU frequency is weighted by active time. Estimated active cycles integrate frequency times active fraction over each interval, clipping both endpoints against the native monotonic timestamps. They include other GPU clients. Across the six paired trajectories and fresh launches, `macmon 0.12.2` returned 2,521 system-wide readings at a requested 500 ms interval. The longest gap was 694.1 ms. Both down4 and down1 saved 0.76% in pooled estimated cycles to two decimal places. Moving the down4 measurement windows by ±250 ms gave savings of -0.44% to +1.69% across the two runs, including the original windows.

### Fresh launches

After the first sweep we chose W for full generation because its down saving exceeded the duplicate-control gap while the isolated gate change did not. We ran OWWOWOOW followed by WOOWOWWO as one series of 16 independent processes with a shared OS file cache. We repeated the down4 and down1 trajectories after this series. All 16 independent launches used the same executable and Tokyo inputs, no warm-up, no profiling, no Metal validation, native VAE mid attention and all five MPS upsampling stages. PNG time runs from process launch through the save marker. Wall time includes exit. Adjacent launches form pairs.

| Run | Setup (s) | DiT (s) | GPU MHz | Billion cycles | VAE (s) | PNG (s) | Exit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-O | 8.369 | 18.6800 | 1440.6 | 26.760 | 2.418 | 30.578 | 30.62 |
| 02-W | 1.215 | 22.2030 | 1208.0 | 26.712 | 2.389 | 26.236 | 26.28 |
| 03-W | 1.150 | 19.6406 | 1234.0 | 23.960 | 2.006 | 23.653 | 23.69 |
| 04-O | 1.047 | 21.2635 | 1214.0 | 25.671 | 2.821 | 25.527 | 25.55 |
| 05-W | 0.918 | 26.2302 | 1008.0 | 26.379 | 3.270 | 30.742 | 30.78 |
| 06-O | 1.006 | 27.9057 | 868.8 | 23.754 | 3.109 | 32.485 | 32.52 |
| 07-O | 1.317 | 27.0628 | 891.3 | 23.871 | 2.691 | 31.528 | 31.55 |
| 08-W | 0.885 | 24.6504 | 955.1 | 23.332 | 2.927 | 28.807 | 28.84 |
| 09-W | 1.004 | 26.6423 | 884.2 | 23.316 | 2.911 | 31.015 | 31.05 |
| 10-O | 1.276 | 26.6448 | 933.8 | 24.799 | 3.118 | 31.519 | 31.56 |
| 11-O | 1.510 | 28.6710 | 905.4 | 25.958 | 3.117 | 33.721 | 33.76 |
| 12-W | 1.503 | 29.3769 | 857.1 | 25.127 | 3.082 | 34.419 | 34.48 |
| 13-O | 1.851 | 30.8758 | 834.2 | 25.684 | 3.496 | 36.709 | 36.77 |
| 14-W | 1.628 | 29.9096 | 863.7 | 25.778 | 3.002 | 35.019 | 35.10 |
| 15-W | 1.300 | 25.7683 | 924.6 | 23.653 | 2.647 | 30.164 | 30.19 |
| 16-O | 0.865 | 23.1543 | 1031.4 | 23.762 | 2.581 | 26.898 | 26.92 |

W reached the save marker first in 6 of 8 pairs. O and W averaged 31.121 and 30.007 s to PNG, respectively. The mean paired saving was +1.114 s and the median was +1.717 s. W finished 2.670 s earlier on average in the first half and 0.442 s later in the second. Leaving out one pair at a time gave mean savings from +0.653 to +1.739 s.

There was a 30-minute gap between the shifted sweep and this series. Setup took 8.369 s on the first O and 1.215 s on the following W. In that pair W saved 4.342 s to PNG despite a 3.523 s longer DiT. The other seven pairs averaged +0.653 s saved to PNG. Across all launches DiT averaged 25.5322 s for O and 25.5527 s for W, with 25.032 and 24.782 billion estimated active cycles (+1.00% saved).

W saved time on the down operation in both sweeps, but the two halves of the fresh series disagreed. Setup alone averaged 0.955 s less on W. The full DiT averaged 0.020 s longer on W, while VAE averaged 0.140 s less with no VAE change. Do not attribute the 1.114 s mean PNG saving to the store change. Keep the store variants in the benchmark. The release binaries and shaders were byte-identical to the merged baseline. All 24 Tokyo PNGs and both Kyoto PNGs (down4 and both4 with 157 prefix tokens under Metal API Validation) matched their respective references.

In the two sweeps the down operation accounted for a median 13.28% and 13.34% of profiled control block time. All four projections together accounted for 56.01% and 55.35%, and SDPA for 39.33% and 37.30%. These are within-sample ratios under operator synchronization. The shifts in clock speed and added waits limit extrapolation to full generation.

The fastest launch (03-W) took 23.653 s through PNG and 23.69 s through exit. DiT took 19.6406 s. Holding the other 4.012 s fixed leaves 5.988 s for DiT to meet the 10 s goal, a further 69.5% reduction. The same image matrix work would have to run at 3.28 times its observed rate. Counting a multiply and add as two operations, the 256 blocks require 967.5 trillion INT8 projection operations and 317.1 trillion BF16 attention matrix operations. These logical counts exclude softmax, quantization and other operations.

### Reproduction

On M5 Max with the macOS 26 SDK, Bash, Python 3.11 or newer, macmon and the prepared Tokyo and Kyoto inputs, run the following from the repository root. Probe JSON totals include all replays. Compare only the matched intervals reported by the analyzer. The local replay measurements additionally recorded macmon over those intervals.

```bash
set -e
make -j4 build/bench_dit_stores
python3 -B -m unittest discover -s tools -p 'test_*.py'
out=$(mktemp -d build/dit-stores.XXXXXX)
store_probe() {
    local stem=$1 option=$2
    env -u MTL_DEBUG_LAYER ./build/bench_dit_stores --mode generate --ref-dir build/tokyo-1824 \
        --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused \
        --pipeline-experiment "$option" --json-out "$out/$stem.json" --out-png "$out/$stem.png" \
        > "$out/$stem.log" 2>&1
    python3 -B tools/analyze_dit_pipeline.py --stores "$out/$stem.log" --json-out "$out/$stem-summary.json"
}
store_probe first sweep
for arm in gate4 down4 both4 down1; do store_probe "$arm" "steps-$arm"; done
store_probe shifted sweep-shift
python3 -B tools/bench_dit_sustained.py "$out/fresh" --order OWWOWOOWWOOWOWWO --interval 500
store_probe after steps-down4
store_probe scalar-after steps-down1
python3 -B tools/analyze_dit_sustained.py "$out/fresh" --json-out "$out/fresh-summary.json"
for arm in down4 both4; do
    MTL_DEBUG_LAYER=1 ./build/bench_dit_stores --mode generate --ref-dir build/kyoto-fox-wagasa-semi-realistic \
        --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused \
        --pipeline-experiment "$arm" --out-png "$out/kyoto-$arm.png"
    cmp "$out/kyoto-$arm.png" build/kyoto-fox-wagasa-semi-realistic.png
done
```

## Experiment 32 · DiT weight row spacing

Can we speed up the two largest fused projections by changing the distance between weight rows? An exploratory INT8 product test suggested trying a 256-byte gap. The dedicated `bench_dit_stride` target measures that gap on the actual QKV and paired gate/up kernels, including dequantization, normalization, RoPE, SwiGLU and output writes. Attention output, wide down, SDPA and the quantizers stay unchanged.

| Launch | `--pipeline-experiment` | QKV | Gate/up | Extra weights across 32 layers |
| --- | --- | --- | --- | ---: |
| 0 | `base` | Original | Original | 0 |
| 1 | `view` | 4096-byte slice | 4096-byte slice | 0 |
| 2 | `qkvpad` | 4352-byte pitch | Original | 96 MiB |
| 3 | `gatepad` | Original | 4352-byte pitch | 192 MiB |
| 4 | `bothpad` | 4352-byte pitch | 4352-byte pitch | 288 MiB |

The original uses a dynamic slice. Each new view exposes exactly 4096 INT8 values per row. A padded view leaves 256 additional bytes filled with `0x35` outside the reduction. Weights go directly from mapped checkpoint rows into their final shared buffers. Gate/up still interleaves 64-row panels. A fresh launch loads only its selected layouts and uses them for the prefix as well. Every configuration prepares the same pipeline set. The benchmark checks pipeline identity, projection order and the 32 QKV and 31 gate/up prefix calls. With both projections padded, a single generation uses 288 padded QKV and 287 padded gate/up calls.

### Matched blocks

We used the Tokyo seed-42 fixture at 1824×1216, eight steps, on an Apple M5 Max running macOS 26.7.3. Each sweep covers the 32 layers once. The second pass shifts the sampled steps by four. Each sampled block starts from an ordinary reference, then replays four rotated and reversed rounds of all five settings plus a duplicate control. The 1,536 replays matched the reference BF16 Q, K, V including prefix, attention output, SwiGLU and final residual byte for byte.

Each cell shows the first and shifted sweep. The reference per block is the mean of the two control medians. Gap measures their absolute difference divided by that reference. Savings and gaps are medians across 32 blocks. Positive savings favor the trial. Wins require beating both controls. Operator timings synchronize the GPU, so block wall time includes those waits.

| Metric | Mode | Base (ms) | Gap (%) | Saved (%) | Wins / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| QKV | view | 13.74 / 13.25 | 4.98 / 6.49 | +3.99 / -1.86 | 12 / 5 |
| QKV | qkvpad | 13.74 / 13.25 | 4.98 / 6.49 | +0.18 / -4.09 | 11 / 5 |
| QKV | bothpad | 13.74 / 13.25 | 4.98 / 6.49 | -1.11 / -3.23 | 13 / 5 |
| Gate/up | view | 23.35 / 23.43 | 1.49 / 2.90 | +0.57 / +0.98 | 14 / 16 |
| Gate/up | gatepad | 23.35 / 23.43 | 1.49 / 2.90 | -1.09 / +0.34 | 8 / 10 |
| Gate/up | bothpad | 23.35 / 23.43 | 1.49 / 2.90 | -1.11 / -0.18 | 4 / 7 |
| Four projections | view | 54.63 / 54.15 | 2.52 / 3.46 | +0.50 / +0.09 | 13 / 7 |
| Four projections | qkvpad | 54.63 / 54.15 | 2.52 / 3.46 | +0.19 / +0.27 | 15 / 10 |
| Four projections | gatepad | 54.63 / 54.15 | 2.52 / 3.46 | +0.63 / +0.41 | 10 / 10 |
| Four projections | bothpad | 54.63 / 54.15 | 2.52 / 3.46 | -0.75 / -0.44 | 9 / 7 |
| Block wall | view | 101.39 / 103.96 | 2.90 / 4.08 | -0.01 / +2.13 | 10 / 15 |
| Block wall | qkvpad | 101.39 / 103.96 | 2.90 / 4.08 | +0.36 / +0.90 | 10 / 12 |
| Block wall | gatepad | 101.39 / 103.96 | 2.90 / 4.08 | -0.08 / +0.00 | 11 / 11 |
| Block wall | bothpad | 101.39 / 103.96 | 2.90 / 4.08 | +0.10 / -1.36 | 11 / 10 |

The direct comparison below holds the explicit logical extent fixed and changes only the physical row spacing. Wins compare the two medians within each sampled block.

| Bothpad vs view | Saved (%) | Wins / 32 |
| --- | ---: | ---: |
| QKV | -5.00 / -0.60 | 14 / 15 |
| Gate/up | -1.98 / -1.81 | 11 / 10 |
| Four projections | -0.89 / -1.36 | 13 / 12 |
| Block wall | +0.90 / -1.98 | 17 / 10 |

### Whole DiT steps

The paired trajectories share a dense text prefix within each process. Two warm-ups fill the cache and exercise both settings. Odd steps run in ABBA order and even steps run in BAAB order, with A the original. We average the two times per setting and total the eight means. The interval covers the full image forward pass through synchronization. All 64 measured passes and four warm-ups agreed on all 554,496 FP32 velocity elements for each step. Only the original advances Euler.

| Mode | Base (s) | Trial (s) | Saved (%) | Wins / 8 | Base MHz | Trial MHz | Cycle savings (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bothpad | 28.5153 | 28.7436 | -0.80 | 2 | 843.2 | 843.1 | -0.61 |
| view | 26.4203 | 26.8369 | -1.58 | 2 | 885.7 | 872.8 | +0.17 |

The two trajectories and 16 fresh launches produced 1,677 system-wide macmon samples at a requested 500 ms interval. The longest gap was 777.3 ms. We weight frequency by active time and estimate active cycles by integrating frequency times active fraction over each interval. This includes other GPU clients. For bothpad, shifting the measurement windows by ±250 ms gave a range of -1.11% to +0.08% in estimated cycle savings, including the original windows.

### Fresh launches

We chose the combined gap for the full cost check before starting the clean sweeps. The planned order was `04404004` followed by `40040440`, reversing each pair in the second half. A session interruption after five complete pairs left a matching PNG with no launch timestamps. We excluded it from timing and resumed from the beginning of pair six. The two independent traces cover `0440400440` and `040440`, respectively. No pair crosses the interruption. All processes share the OS file cache. All use the same benchmark binary, W8A8, fused DiT, native VAE mid attention and all five MPS upsampling stages. Warm-up, profiling and validation are off. PNG time covers process launch through the save marker. Wall time includes exit.

| Run | Setup (s) | DiT (s) | GPU MHz | Billion cycles | VAE (s) | PNG (s) | Exit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-0 | 0.953 | 26.1996 | 920.8 | 23.811 | 3.442 | 31.102 | 31.16 |
| 02-4 | 1.683 | 24.8541 | 965.2 | 23.839 | 2.847 | 29.862 | 29.89 |
| 03-4 | 0.878 | 26.9966 | 891.0 | 23.910 | 2.777 | 30.957 | 30.99 |
| 04-0 | 0.900 | 25.9549 | 924.4 | 23.828 | 2.903 | 30.166 | 30.20 |
| 05-4 | 1.296 | 26.2752 | 911.9 | 23.738 | 2.912 | 30.951 | 31.00 |
| 06-0 | 1.286 | 26.9496 | 904.2 | 24.031 | 3.300 | 32.018 | 32.07 |
| 07-0 | 1.740 | 28.3594 | 910.1 | 25.257 | 3.035 | 33.714 | 33.77 |
| 08-4 | 1.520 | 27.0534 | 916.5 | 24.262 | 3.113 | 32.226 | 32.27 |
| 09-4 | 1.496 | 26.8242 | 913.4 | 24.063 | 3.043 | 31.979 | 32.02 |
| 10-0 | 1.486 | 26.8721 | 888.0 | 23.655 | 3.135 | 32.808 | 33.04 |
| 11-0 | 1.185 | 28.1245 | 880.8 | 24.501 | 3.063 | 32.852 | 32.91 |
| 12-4 | 1.719 | 27.5255 | 915.4 | 24.353 | 3.047 | 32.884 | 32.94 |
| 13-0 | 1.446 | 26.3852 | 911.3 | 23.831 | 3.240 | 31.680 | 31.74 |
| 14-4 | 1.471 | 29.6591 | 873.0 | 25.745 | 2.999 | 34.643 | 34.68 |
| 15-4 | 1.335 | 28.1034 | 902.7 | 25.075 | 3.230 | 33.153 | 33.20 |
| 16-0 | 1.766 | 30.3139 | 840.2 | 25.348 | 3.548 | 36.239 | 36.29 |

Each pair consists of adjacent launches. Savings below are the original minus the padded process, so a negative value is a slowdown.

| Interval | Base | Bothpad | Mean saved | Median saved | Wins / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Setup (s) | 1.3452 | 1.4248 | -0.0796 | -0.0098 | 3 |
| DiT (s) | 27.3949 | 27.1614 | +0.2335 | +0.6367 | 6 |
| DiT billion cycles | 24.2826 | 24.3731 | -0.0905 | +0.0599 | 4 |
| VAE (s) | 3.2081 | 2.9960 | +0.2122 | +0.1833 | 7 |
| PNG (s) | 32.5725 | 32.0820 | +0.4905 | +0.9475 | 5 |
| Exit (s) | 32.6475 | 32.1238 | +0.5237 | +1.0450 | 5 |

Keep the original row layout. Padding saved 0.490 s on average through PNG (1.51%, five wins in eight pairs), with different results by launch order. It averaged 0.067 s slower when the original ran first and 1.048 s faster when the padded process ran first. The padded runs averaged 911.1 MHz during DiT versus 897.5 MHz for the original. The unchanged VAE also contributed 0.212 s of the observed difference. The paired DiT trajectory at almost identical frequencies took 0.80% longer with padding. Both sweeps had slower median QKV and gate/up times than the tight view. These results do not justify spending 288 MiB more on the weights.

The first four pairs saved +0.751 s on average through PNG. The last four saved +0.230 s. Omitting each pair in turn placed mean savings between +0.120 and +0.984 s. QKV and gate/up together accounted for a median 38.29% and 36.04% of profiled control block time in the two sweeps.

The fastest of the 16 launches (02-4) took 29.862 s through PNG, including 24.8541 s of DiT. Holding the other 5.008 s fixed leaves 4.992 s for DiT to hit 10 s. That requires a 79.9% cut in DiT time.

### Verification and reproduction

All 22 Tokyo outputs with complete records matched the reference PNG byte for byte, including two separate launches of the production source and metallib binaries. The padded Kyoto run with a 157-token prefix also matched under Metal API validation. The default Metal compiler IR matched the parent after normalizing input paths and the names of the two template-local threadgroup arrays. Only the benchmark instantiates the four new pipeline entry points.

Use the prepared Tokyo and Kyoto fixtures, macOS 26 SDK, Bash, Python 3.11 or newer and macmon. The diagnostic JSON totals include replay and verification. Use the fresh series for time to PNG. The commands below run the full planned order without interruption.

```bash
set -e
unset MTL_DEBUG_LAYER
make -j4 build/bench_dit_stride build/qwen_image_native build/qwen_image_native_metallib
python3 -B -m unittest discover -s tools -p 'test_*.py'
out=$(mktemp -d build/dit-stride.XXXXXX)
for mode in sweep sweep-shift steps-bothpad steps-view; do
    ./build/bench_dit_stride --mode generate --ref-dir build/tokyo-1824 \
        --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused \
        --pipeline-experiment "$mode" --json-out "$out/$mode.json" --out-png "$out/$mode.png" \
        > "$out/$mode.log" 2>&1
    python3 -B tools/analyze_dit_pipeline.py --stride "$out/$mode.log" --json-out "$out/$mode-summary.json"
done
python3 -B tools/bench_dit_sustained.py "$out/fresh" --order 0440400440040440 --interval 500
python3 -B tools/analyze_dit_sustained.py "$out/fresh" --json-out "$out/fresh-summary.json"
MTL_DEBUG_LAYER=1 make test-metal
MTL_DEBUG_LAYER=1 ./build/bench_dit_stride --mode generate --ref-dir build/kyoto-fox-wagasa-semi-realistic \
    --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused \
    --pipeline-experiment bothpad --out-png "$out/kyoto.png"
cmp "$out/kyoto.png" build/kyoto-fox-wagasa-semi-realistic.png
python3 -B tools/bench_dit_sustained.py "$out/production" --order FM --interval 500
python3 -B tools/analyze_dit_sustained.py "$out/production"
```

## Experiment 33 · SDPA key and value alignment

[Experiment 12](#experiment-12--attention-layouts-and-qkv-fusion) padded the queries. Can MPSGraph run full BF16 attention faster if each K/V head ends on a multiple of 32, 64 or 128 rows? On the Tokyo seed-42 fixture, each of the 32 heads has 8,664 image queries and 8,726 valid keys (62 text and 8,664 image). All heads keep width 128 and the original key order.

| Launch | `--pipeline-experiment` | Rows per K/V head | Masked rows | Extra K + V |
| --- | --- | ---: | ---: | ---: |
| 5 | `base` | 8,726 | No mask | 0 |
| 6 | `mask` | 8,726 | 0 | 0 |
| 7 | `keys32` | 8,736 | 10 | 160 KiB |
| 8 | `keys64` | 8,768 | 42 | 672 KiB |
| 9 | `keys128` | 8,832 | 106 | 1,696 KiB |

Only `bench_dit_keys` instantiates the aligned QKV kernels. The prefix copy and fused QKV write directly into each head at the selected physical stride. The image offset within a head is always the real prefix length. There is no K/V repack. Each masked graph reuses a BF16 input of shape `[1, 1, 1, physical_rows]` with zero on the valid keys and negative infinity on the tail. The all-zero arm isolates the mask path. The table excludes that additional two-byte-per-row broadcast mask. Graphs are cached separately. Prefix computation, query rows, normalization, RoPE, output transpose, quantization and the entire MLP remain unchanged.

### Matched blocks

On an Apple M5 Max running macOS 26.7.3, the fused 1824×1216 W8A8 trial used all eight steps. Two sweeps visited every layer once each, with the sample step shifted by four in the second sweep. A reference pass provided the expected tensors. The benchmark replayed each sampled block in four rotated and reversed rounds of all five cases plus a duplicate original. Each sweep observed 512 original SDPA encodes and 128 per candidate, including the 256 ordinary image blocks.

The replay filled K/V storage with the finite BF16 bit pattern `0x4141` before each timed block. All 1,536 replays preserved the guard regions and matched all valid K/V elements per head, including the prefix. Q, attention output, SwiGLU and the outgoing residual matched byte for byte. The profiler synchronizes individual operations. Block wall time includes dispatch and waits.

Each cell lists the first and shifted sweep. The control per block is the mean of the two original medians. The gap is their absolute difference divided by that mean. We report medians across 32 blocks. Positive savings favor the candidate. Wins require beating both controls.

| Metric | Mode | Base (ms) | Gap (%) | Saved (%) | Wins / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SDPA | mask | 26.63 / 36.87 | 1.81 / 1.60 | -0.47 / -0.63 | 5 / 9 |
| SDPA | keys32 | 26.63 / 36.87 | 1.81 / 1.60 | -0.20 / -0.52 | 11 / 7 |
| SDPA | keys64 | 26.63 / 36.87 | 1.81 / 1.60 | -0.89 / -0.88 | 7 / 6 |
| SDPA | keys128 | 26.63 / 36.87 | 1.81 / 1.60 | -1.07 / -1.76 | 6 / 6 |
| QKV | mask | 7.85 / 14.00 | 0.45 / 4.74 | -0.04 / -1.11 | 13 / 10 |
| QKV | keys32 | 7.85 / 14.00 | 0.45 / 4.74 | -0.22 / -3.47 | 9 / 9 |
| QKV | keys64 | 7.85 / 14.00 | 0.45 / 4.74 | +0.01 / +0.75 | 10 / 11 |
| QKV | keys128 | 7.85 / 14.00 | 0.45 / 4.74 | -0.03 / -2.63 | 10 / 8 |
| Block wall | mask | 70.76 / 97.34 | 1.23 / 1.91 | -0.35 / -0.41 | 4 / 11 |
| Block wall | keys32 | 70.76 / 97.34 | 1.23 / 1.91 | -0.54 / -1.56 | 11 / 6 |
| Block wall | keys64 | 70.76 / 97.34 | 1.23 / 1.91 | -0.60 / -0.38 | 8 / 6 |
| Block wall | keys128 | 70.76 / 97.34 | 1.23 / 1.91 | -1.05 / -1.81 | 3 / 7 |

Holding the mask path fixed, the following comparisons measure the effect of changing the physical length. Wins compare each candidate directly against the all-zero mask on the same sampled block.

| Against the zero mask | Saved (%) | Wins / 32 |
| --- | ---: | ---: |
| keys32 SDPA | +0.53 / +0.13 | 18 / 17 |
| keys32 Block wall | -0.04 / -0.82 | 16 / 14 |
| keys64 SDPA | +0.01 / -0.22 | 16 / 16 |
| keys64 Block wall | +0.31 / +0.25 | 18 / 17 |
| keys128 SDPA | -0.48 / -1.07 | 13 / 13 |
| keys128 Block wall | -0.51 / -0.48 | 13 / 14 |

### Whole DiT steps

We selected `keys32` in advance to test the shortest padded layout. We also measured `mask` to isolate the cost of supplying a mask. The initial mask run won seven steps with a frequency advantage, so we added one repeat and a separate set of fresh launches. Each process runs two warm-ups, filling the dense prefix cache on the first. It then runs both settings twice per step on the same latent. The order alternates between ABBA and BAAB, with A the original. The time below sums the two-pass means over eight steps, from the start of image forward through GPU completion. Only the original advances Euler. All 96 timed passes and six warm-ups agreed on every one of the 554,496 FP32 velocity elements at their respective steps.

| Mode | Base (s) | Trial (s) | Saved (%) | Wins / 8 | Base MHz | Trial MHz | Cycle savings (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| keys32 | 29.9449 | 29.5950 | +1.17 | 5 | 846.5 | 865.8 | -0.86 |
| mask | 29.5552 | 28.6028 | +3.22 | 7 | 815.1 | 841.5 | +0.22 |
| mask-repeat | 30.4067 | 29.6267 | +2.57 | 6 | 825.2 | 849.4 | -0.22 |

The three trajectories and sixteen timed fresh launches produced 1,921 system-wide macmon samples at a requested 500 ms interval. The longest gap was 583.6 ms. We weight frequency by active time and estimate active cycles by integrating frequency times active fraction over each interval. This includes other GPU clients. For keys32, shifting the measurement windows by ±250 ms gave a range of -1.57% to -0.12% in estimated cycle savings, including the original windows.

In 17 of the 18 step wins the trial also had a higher active GPU frequency. For keys32, the trial saved 3.60% of time in ABBA and cost 1.26% in BAAB. Each order covers four different steps, so the split cannot isolate an order effect. The mask trials saved time in both orders. Their estimated total GPU energy increased by 0.94% and 1.79%.

### Fresh launches

We discarded one complete eight-process series because process 3 had a 131 ms gap between elapsed time measured by the parent and the process timer. The analyzer requires a gap below 100 ms. All eight PNGs matched. We kept those records separate and repeated the full order with the same threshold.

In that repeat all eight PNG hashes and process timers passed, but GPU samples during the last DiT pass had a 1.832 s gap. We report the launch timings separately. The original averaged 27.453 s through PNG and keys32 averaged 26.915 s with 2/4 wins. The fastest was the first original at 19.431 s, with 16.185 s in DiT. This gives a more optimistic DiT budget of 6.754 s at fixed overhead. We excluded that series from the tables, paired results and GPU estimates. We did not interpolate missing samples.

After the mask follow-up, the same benchmark executable completed a new set of eight Tokyo processes with continuous telemetry in order `57757557`. Each setting ran first in two pairs. Each adjacent pair includes one original and one `keys32`. Processes shared the OS file cache. Each prepared its own graph. Profiling, warm-up and validation were off. All five VAE MPS upsampling stages and native VAE mid attention were enabled. PNG covers launch through the save marker. Exit includes teardown.

| Run | Setup (s) | DiT (s) | GPU MHz | Billion cycles | VAE (s) | PNG (s) | Exit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-5 | 0.862 | 28.5964 | 819.7 | 23.291 | 2.941 | 32.780 | 32.81 |
| 02-7 | 0.898 | 25.6992 | 919.9 | 23.510 | 2.894 | 29.889 | 29.92 |
| 03-7 | 0.901 | 25.8066 | 914.8 | 23.423 | 3.011 | 30.069 | 30.10 |
| 04-5 | 0.922 | 26.2252 | 900.4 | 23.469 | 3.068 | 30.648 | 30.68 |
| 05-7 | 1.074 | 27.7945 | 861.7 | 23.772 | 3.085 | 32.498 | 32.54 |
| 06-5 | 1.370 | 27.4013 | 869.0 | 23.634 | 3.081 | 32.257 | 32.29 |
| 07-5 | 0.863 | 29.1608 | 816.4 | 23.704 | 3.088 | 33.421 | 33.45 |
| 08-7 | 0.826 | 28.6956 | 831.1 | 23.720 | 3.128 | 32.942 | 32.97 |

Mask-only follow-up

| Run | Setup (s) | DiT (s) | GPU MHz | Billion cycles | VAE (s) | PNG (s) | Exit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-5 | 1.268 | 28.7043 | 835.9 | 23.875 | 3.285 | 33.639 | 33.68 |
| 02-6 | 1.021 | 29.7331 | 842.5 | 24.939 | 3.307 | 34.422 | 34.45 |
| 03-6 | 0.916 | 30.7903 | 817.3 | 25.081 | 2.997 | 35.033 | 35.06 |
| 04-5 | 0.833 | 25.9697 | 915.0 | 23.557 | 3.046 | 30.164 | 30.19 |
| 05-6 | 0.859 | 26.0392 | 919.3 | 23.856 | 2.989 | 30.212 | 30.24 |
| 06-5 | 1.020 | 28.5003 | 845.8 | 23.707 | 3.212 | 33.333 | 33.44 |
| 07-5 | 2.772 | 27.9377 | 854.5 | 23.643 | 3.170 | 34.442 | 34.47 |
| 08-6 | 0.835 | 25.3368 | 942.6 | 23.732 | 2.972 | 29.471 | 29.50 |

The mask follow-up ran in order `56656556`, changing only the mask path relative to its own original. We keep the two sets of four adjacent pairs separate. Each saving below is original minus trial.

| Interval | Base | Keys32 | Mean saved | Median saved | Wins / 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Setup (s) | 1.0041 | 0.9245 | +0.0795 | +0.0290 | 3 |
| DiT (s) | 27.8459 | 26.9990 | +0.8470 | +0.4419 | 3 |
| DiT billion cycles | 23.5246 | 23.6062 | -0.0816 | -0.0769 | 1 |
| VAE (s) | 3.0444 | 3.0294 | +0.0150 | +0.0216 | 2 |
| PNG (s) | 32.2766 | 31.3494 | +0.9272 | +0.5290 | 3 |
| Exit (s) | 32.3075 | 31.3825 | +0.9250 | +0.5300 | 3 |

The mask-only confirmation series used its own controls.

| Interval | Base | Mask | Mean saved | Median saved | Wins / 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Setup (s) | 1.4732 | 0.9077 | +0.5656 | +0.2043 | 3 |
| DiT (s) | 27.7780 | 27.9748 | -0.1969 | +0.7161 | 2 |
| DiT billion cycles | 23.6957 | 24.4019 | -0.7062 | -0.6062 | 0 |
| VAE (s) | 3.1783 | 3.0663 | +0.1120 | +0.1239 | 3 |
| PNG (s) | 32.8943 | 32.2845 | +0.6098 | +1.1689 | 2 |
| Exit (s) | 32.9450 | 32.3125 | +0.6325 | +1.2150 | 2 |

**Keep the original K/V layout and unmasked SDPA.** The 32-row alignment won three of four fresh PNG pairs and saved 0.927 s (2.87%) on average. In every win it also ran at a higher DiT frequency. Mean frequency rose from 851.4 to 881.8 MHz, while estimated active cycles rose 0.35%. The first pair contributed 2.892 s of the 3.709 s total savings. Both block sweeps put every padded SDPA median behind the original. Against the zero mask alone, keys32 saved just 0.53% and 0.13%, within the 1.81% and 1.60% gaps between duplicate controls.

The zero mask saved 0.610 s through PNG on average but won only two pairs. Setup alone fell by 0.566 s on average, including a 1.936 s drop in the last pair. Mean DiT time increased by 0.197 s. All four pairs used more estimated active cycles. Neither trial provides consistent evidence that SDPA did less work.

For keys32 the first two pairs saved +1.736 s on average through PNG. The last two saved +0.119 s. Omitting each pair in turn placed mean savings between +0.272 and +1.317 s. SDPA accounted for a median 38.38% and 37.74% of profiled control block time in the two sweeps.

The fastest of the sixteen benchmark launches with continuous telemetry (fresh-mask/01-08-6) took 29.471 s through PNG, including 25.3368 s of DiT. Holding the other 4.134 s fixed leaves 5.866 s for DiT to hit 10 s. That requires a 76.8% cut in DiT time. As a sensitivity check, assigning SDPA its mean share from the two profiled sweeps and setting its duration to zero would still leave 19.83 s. The four projections took about 56.67% on the same basis. Halving both SDPA and projection times would give 17.47 s. An equal reduction in both would need to reach about 81.1%. Treat these as rough scenarios because synchronization and operating frequency differ between the sweeps and independent launches.

### Verification and reproduction

All 23 Tokyo PNGs used for the main analysis matched the reference, including two additional production launches with runtime-compiled and precompiled shaders. Under Metal API validation both `keys32` and `keys128` also matched the Kyoto reference. Its 157 text tokens bring the logical key length to 8,821, so both modes use 8,832 physical rows. The default production Metal compiler IR matched the parent after normalizing source paths and the template-local name of the QKV threadgroup array.

Use the prepared fixtures, the macOS 26 SDK or newer, Bash, Python 3.11 or newer and macmon. The replay JSON totals include extra passes and checks. Use only independent launches for time to PNG. The commands below reproduce the retained comparisons. They omit the two series with invalid records.

```bash
set -e
unset MTL_DEBUG_LAYER
make -j4 build/bench_dit_keys build/qwen_image_native build/qwen_image_native_metallib
python3 -B -m unittest discover -s tools -p 'test_*.py'
out=$(mktemp -d build/dit-keys.XXXXXX)
for mode in sweep sweep-shift steps-keys32 steps-mask; do
    ./build/bench_dit_keys --mode generate --ref-dir build/tokyo-1824 \
        --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused \
        --pipeline-experiment "$mode" --json-out "$out/$mode.json" --out-png "$out/$mode.png" \
        > "$out/$mode.log" 2>&1
    python3 -B tools/analyze_dit_pipeline.py --keys "$out/$mode.log" --json-out "$out/$mode-summary.json"
done
MTL_DEBUG_LAYER=1 make test-metal
for mode in keys32 keys128; do
    MTL_DEBUG_LAYER=1 ./build/bench_dit_keys --mode generate --ref-dir build/kyoto-fox-wagasa-semi-realistic \
        --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused \
        --pipeline-experiment "$mode" --out-png "$out/kyoto-$mode.png"
    cmp "$out/kyoto-$mode.png" build/kyoto-fox-wagasa-semi-realistic.png
done
python3 -B tools/bench_dit_sustained.py "$out/production" --order FM --interval 500
python3 -B tools/analyze_dit_sustained.py "$out/production"
./build/bench_dit_keys --mode generate --ref-dir build/tokyo-1824 \
    --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused \
    --pipeline-experiment steps-mask --json-out "$out/repeat.json" --out-png "$out/repeat.png" \
    > "$out/repeat.log" 2>&1
python3 -B tools/analyze_dit_pipeline.py --keys "$out/repeat.log"
python3 -B tools/bench_dit_sustained.py "$out/fresh-mask" --order 56656556 --interval 500
python3 -B tools/analyze_dit_sustained.py "$out/fresh-mask"
python3 -B tools/bench_dit_sustained.py "$out/fresh" --order 57757557 --interval 500
python3 -B tools/analyze_dit_sustained.py "$out/fresh" --json-out "$out/fresh-summary.json"
```

## Experiment 34 · Head-major attention with fused projection stores

[Experiment 30](#experiment-30--head-major-attention-and-int8-projection-stores) used the throughput harness, which runs the entire last text block. [Experiment 31](#experiment-31--fused-mlp-projection-stores) measured MLP stores against the regular fused prefix. How much does the head-major layout add to the down projection change on that prefix? Does also changing the attention output and gate/up stores help?

The separate `bench_dit_combo` executable reuses the existing Metal shaders. On Apple M5 Max and macOS 26.7.3, every arm ran the Tokyo seed-42 W8A8 fixture at 1824×1216 with eight steps, the latency trial, grouped fused QKV, a wide down projection and paired gate/up. All arms use the original fused prefix with 32 QKV and 31 gate/up calls, stopping after K/V in its last layer. There is one BF16 MPSGraph SDPA call for all 32 heads per image block. All 8,664 queries and 8,726 keys remain. Both attention quantizers emit token-major INT8 and an FP32 scale per token.

| Case | `--pipeline-experiment` | SDPA output and H256 input | Specialized four-channel stores |
| --- | --- | --- | --- |
| a | `base` | Token-major, 1 × 32 heads | None |
| h | `heads` | Head-major, 4 × 8 heads | None |
| d | `down4` | Token-major, 1 × 32 heads | MLP down |
| c | `combined` | Head-major, 4 × 8 heads | MLP down |
| f | `full4` | Head-major, 4 × 8 heads | Attention output, gate/up and down |

The primary comparison is c against a. Comparing f with c holds the SDPA layout and down kernel fixed. The runtime checks the SDPA and H256 counts, the selected kernels and encoder order. The original and specialized kernels use the same weights. Each fresh process prepares the same set of pipelines and builds its selected graph.

### Matched blocks

Each sweep sampled all 32 layers, four at each step. The second sweep shifted each layer by four steps. At each sample the benchmark restored the input and ran four rotated and reversed rounds of five settings plus a duplicate control. All 1,536 replays matched the reference BF16 Q, K and V including the prefix, the attention output, SwiGLU and residual. The check accounts for the permutation of 128-channel heads without transposing the timed result.

Each entry lists the first and shifted sweeps. Each control is the mean of the two original four-pass medians on the same block. The gap is their absolute difference divided by that mean. A win requires beating both originals. We report medians over the 32 sampled blocks. Positive values are savings. Operator profiling synchronizes each dispatch, and block wall time includes those waits.

| Metric | Base ms | Gap % | h % | d % | c % | f % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Block wall | 103.560 / 107.827 | 1.99 / 1.93 | -0.28 / -0.34 | +0.84 / +0.85 | +0.87 / +1.42 | +2.55 / +3.35 |
| SDPA | 39.214 / 41.303 | 2.82 / 2.88 | -0.63 / +0.57 | -0.40 / +0.39 | -0.20 / +1.09 | +0.47 / +2.70 |
| H256 | 0.234 / 0.262 | 2.39 / 6.38 | +8.75 / +3.99 | +0.69 / +0.49 | +9.00 / +3.77 | +8.83 / +5.64 |
| Out | 4.983 / 5.234 | 2.04 / 2.81 | -0.76 / -0.95 | -0.11 / -0.52 | -0.36 / +0.40 | +11.14 / +10.84 |
| Gate/up | 25.834 / 27.215 | 0.83 / 1.37 | -0.24 / -0.29 | -0.35 / +0.15 | -0.18 / +0.06 | +2.01 / +1.64 |
| Down | 14.131 / 14.793 | 1.06 / 2.62 | -0.24 / -0.41 | +6.93 / +6.36 | +7.26 / +6.65 | +8.08 / +6.31 |
| QKV + out + gate/up + down | 60.241 / 62.064 | 1.62 / 2.69 | +0.11 / -0.03 | +1.00 / +1.56 | +0.91 / +1.52 | +3.28 / +3.23 |

The next table compares the two candidates directly with the intervening settings. The attention subtotal sums SDPA, H256 and the output projection per replay. The MLP subtotal sums gate/up and down. Wins compare the two four-pass medians directly.

| Trial / control | Metric | Saved (%) | Wins / 32 |
| --- | ---: | ---: | ---: |
| c / h | down | +7.68 / +6.90 | 30 / 28 |
| c / h | wall | +1.53 / +2.48 | 26 / 22 |
| c / d | sdpa | +1.10 / +0.25 | 20 / 17 |
| c / d | rotate | +7.93 / +5.17 | 26 / 21 |
| c / d | attention | +0.98 / +0.54 | 20 / 20 |
| c / d | wall | +0.09 / +0.38 | 16 / 20 |
| f / c | out | +11.15 / +10.73 | 32 / 32 |
| f / c | gate | +2.90 / +1.66 | 29 / 23 |
| f / c | attention | +1.13 / +1.24 | 20 / 22 |
| f / c | mlp | +2.01 / +1.29 | 29 / 22 |
| f / c | wall | +0.97 / +0.70 | 21 / 19 |

Adding head-major SDPA to down4 saved 0.09% and 0.38% in median block wall time, both within the duplicate-control gaps. Adding down4 to head-major SDPA saved 1.53% and 2.48%. For f against c the attention output projection won all 64 direct comparisons. Its 11.15% and 10.73% savings translated to 0.97% and 0.70% for a whole block.

### Matched DiT steps

The three-way trajectory warmed a, c and f once. At each step the same latent went through all three settings in three cyclic orders. Each arm occupied each position once at that step. The first step used acf, cfa and fac. The next used caf, fca and afc. The starting arm cycles and the direction alternates. Only a advanced Euler. All 72 timed forwards and three warm-ups agreed on all 554,496 FP32 velocity elements for their step. The timing covers the image forward pass through GPU completion. It excludes the prefix, warm-up, checks, Euler, VAE and PNG. Sum each arm's three-pass means over eight steps.

| Mode | Time (s) | GPU MHz | 10⁹ cycles | Time saved (%) | Wins / 8 | Cycle savings (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 35.3967 | 740.5 | 26.0629 | — | — | — |
| combined | 34.9719 | 733.6 | 25.5249 | +1.20 | 6 | +2.06 |
| full4 | 33.6060 | 742.9 | 24.9121 | +5.06 | 6 | +4.42 |

For f against c the trajectory saved 3.91% of elapsed time and 2.40% of estimated active cycles. Grouping by the position within each three-pass run gives the following time savings. The last column omits one entire step at a time from the aggregate.

| Trial / control | First (%) | Middle (%) | Last (%) | Leave one step out (%) |
| --- | ---: | ---: | ---: | ---: |
| c / a | +3.13 | +1.70 | -1.23 | +0.61 ~ +2.26 |
| f / a | +4.94 | +3.22 | +6.96 | +3.66 ~ +6.06 |
| f / c | +1.87 | +1.55 | +8.10 | +3.06 ~ +4.98 |

The trajectory and 18 timed processes supplied 2,179 system-wide macmon readings at a requested interval of 500 ms. The longest interval was 609.5 ms. We weight GPU frequency by active time and integrate frequency times active fraction over each window. Other GPU clients can contribute to these estimates. Moving all replay windows by ±250 ms gave a range of 4.35% to 4.54% in estimated cycle savings for f against a, including the unshifted estimate.

### Fresh processes

We ran all six orders of a, c and f, alternating each order with its reverse. One group is three consecutive fresh processes under one macmon trace. Each setting appears twice in each position. All processes shared the OS file cache, with no application warm-up, profiling or validation. The native VAE mid attention and all five MPS upsampling stages were enabled. PNG time runs from launch to the save marker. Exit includes teardown.

All 18 launches passed the timing and telemetry checks on the first attempt. Each cell below lists a, c and f in that fixed order.

| Order | PNG (s) | DiT (s) | GPU MHz | DiT (10⁹ cycles) |
| --- | ---: | ---: | ---: | ---: |
| acf | 52.145 / 45.618 / 37.202 | 36.310 / 39.024 / 31.877 | 695.6 / 768.3 / 774.6 | 25.196 / 29.921 / 24.494 |
| fca | 34.965 / 36.254 / 36.282 | 30.601 / 31.790 / 31.814 | 782.8 / 752.0 / 763.2 | 23.829 / 23.787 / 24.206 |
| cfa | 38.479 / 42.106 / 42.609 | 33.686 / 35.498 / 35.536 | 759.6 / 702.9 / 749.1 | 25.488 / 24.893 / 26.617 |
| afc | 42.768 / 37.975 / 35.319 | 36.623 / 31.817 / 30.142 | 742.6 / 741.3 / 805.2 | 27.175 / 23.422 / 23.713 |
| fac | 36.413 / 32.172 / 35.454 | 31.303 / 27.481 / 30.043 | 757.7 / 855.7 / 775.9 | 23.581 / 23.312 / 23.101 |
| caf | 32.805 / 32.391 / 32.020 | 28.367 / 28.187 / 27.783 | 839.3 / 831.6 / 839.4 | 23.700 / 23.272 / 23.189 |

Means across six launches per setting

| Mode | Setup (s) | DiT (s) | MHz | 10⁹ cycles | VAE (s) | PNG (s) | Exit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 2.621 | 32.8148 | 762.9 | 24.8284 | 3.590 | 39.5957 | 39.633 |
| combined | 1.599 | 32.2995 | 775.3 | 24.7677 | 3.449 | 37.7526 | 37.782 |
| full4 | 1.414 | 31.1992 | 784.5 | 24.2202 | 3.455 | 36.4811 | 36.520 |

Compare within each group. Each difference below is the control time or cycle count minus the candidate's. A positive difference favors the candidate.

| Trial / control | Metric | Mean saved | Median saved | Saved (%) | Wins / 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| c / a | PNG (s) | +1.8431 | +2.3274 | +4.65 | 4 |
| c / a | DiT (s) | +0.5152 | -0.5048 | +1.57 | 3 |
| c / a | DiT (10⁹ cycles) | +0.0608 | +0.3488 | +0.24 | 5 |
| f / a | PNG (s) | +3.1146 | +0.8721 | +7.87 | 4 |
| f / a | DiT (s) | +1.6156 | +0.9220 | +4.92 | 4 |
| f / a | DiT (10⁹ cycles) | +0.6082 | +0.4957 | +2.45 | 4 |
| f / c | PNG (s) | +1.2715 | +0.1716 | +3.37 | 3 |
| f / c | DiT (s) | +1.1003 | +0.1901 | +3.41 | 3 |
| f / c | DiT (10⁹ cycles) | +0.5475 | -0.1043 | +2.21 | 3 |

For the primary comparison, c saved 1.20% in matched time. It saved 1.843 s through PNG on average, but setup alone fell by 1.022 s. Its DiT time improved in only three of six independent groups. Estimated active cycles fell by just 0.24% in those launches.

**Keep full4 as the leading benchmark candidate.** It saved 5.06% in matched DiT time and 4.42% in estimated active cycles. All three positions favored f over a. The six independent comparisons also favored f on average, by 4.92% in DiT time and 2.45% in estimated cycles. Mean active GPU frequency rose from 762.9 to 784.5 MHz. All four PNG wins for f over a coincided with higher frequency. The extra stores in f beat c in five matched steps, but only three of the six fresh comparisons.

The 7.87% average saving through PNG is sensitive to setup and order. The first a spent 9.6825 s preparing the model and buffers, compared with 1.348 s on f in that group. The other five groups averaged 0.749 s saved through PNG and 1.052 s in DiT. Leaving out each group in turn gave 0.749–4.564 s saved through PNG. In the three groups where a ran before f the average saving was 7.726 s. When f ran before a it took 1.496 s longer on average. Keeping all six groups gives a median saving of 0.872 s. The observed mean of 3.115 s includes fluctuations outside the modified kernels.

Keep the generation defaults unchanged. To isolate the most repeatable projection improvement, compare the four-channel attention output and down stores on the original token-major graph with and without the gate/up change. This would test whether those savings carry over without changing the attention layout.

The fastest of the 18 launches was caf position 3 (full4) at 32.020 s through PNG, including 27.7828 s for DiT. At a fixed 4.237 s for everything else, reaching 10 s would require a DiT time of 5.763 s, or 4.82 times the throughput. SDPA and the four projections accounted for about 37.64% and 57.86% of block time, averaging the median control shares of both sweeps. Applying these shares to that launch and halving both costs would give about 18.75 s. This is an estimate because the operator profiles include extra waits and run at different frequencies.

### Verification and reproduction

All 23 Tokyo outputs matched the reference PNG, including both production shader-loading paths. On the Kyoto fixture with 157 prefix tokens, c and f under Metal API Validation matched the Kyoto PNG. A clean build produced the same production executables, Metal source and precompiled library as `3b73ca9`.

Use the prepared fixtures on M5 Max with the macOS 26 SDK, Bash, Python 3.11 or newer and macmon. Only the independent generations measure single-image latency.

```bash
set -e
unset MTL_DEBUG_LAYER
make -j4 build/bench_dit_combo build/qwen_image_native build/qwen_image_native_metallib
python3 -B -m unittest discover -s tools -p 'test_*.py'
out=$(mktemp -d build/dit-combo.XXXXXX)
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused)
for mode in full4 combined; do
    MTL_DEBUG_LAYER=1 ./build/bench_dit_combo "${args[@]}" --pipeline-experiment "$mode" \
        --ref-dir build/kyoto-fox-wagasa-semi-realistic --out-png "$out/kyoto-$mode.png"
    cmp "$out/kyoto-$mode.png" build/kyoto-fox-wagasa-semi-realistic.png
done
for mode in sweep sweep-shift; do
    ./build/bench_dit_combo "${args[@]}" --pipeline-experiment "$mode" --ref-dir build/tokyo-1824 \
        --out-png "$out/$mode.png" --json-out "$out/$mode.json" > "$out/$mode.log" 2>&1
    python3 -B tools/analyze_dit_pipeline.py --combo "$out/$mode.log" --json-out "$out/$mode-summary.json"
done
MTL_DEBUG_LAYER=1 make test-metal
python3 -B tools/bench_dit_combo.py "$out" --capture
for order in acf fca cfa afc fac caf FM; do
    python3 -B tools/bench_dit_sustained.py "$out/fresh/$order" --order "$order" --interval 500
    python3 -B tools/analyze_dit_sustained.py "$out/fresh/$order" --json-out "$out/fresh/$order/summary.json"
done
python3 -B tools/bench_dit_combo.py "$out" --json-out "$out/trial.json"
```

## Experiment 35 · Token-major attention with four-channel INT8 stores

[Experiment 34](#experiment-34--head-major-attention-with-fused-projection-stores) changed the attention layout alongside the projection kernels. Do the two residual stores improve performance on the original token-major graph? How much does changing gate/up add?

**Keep the original stores in generation.** The two residual changes saved 2.60% on the matched trajectory. Adding gate/up reduced that saving to 2.11%. Each candidate won three of six launch-to-PNG comparisons, and both took longer on average.

All five settings use the same M5 Max executable on macOS 26.7.3. They keep the Tokyo seed-42 fixture at 1824×1216, eight steps, W8A8, the latency trial and the fused prefix with 32 QKV and 31 gate/up calls. Every image block uses grouped QKV, one BF16 MPSGraph SDPA call for 32 heads, 8,664 queries, 8,726 keys and the original `rotate_out` quantizer. The candidates reuse [experiment 13](#experiment-13--int8-projection-stores) kernels. Each thread handles four adjacent output channels in the affected epilogue. Weight order, tile dimensions and the number of matrix products stay fixed.

| Case | `--pipeline-experiment` | Four-channel stores |
| --- | --- | --- |
| b | `token-base` | None, fused control |
| o | `token-out4` | Attention output (`out_v4`) |
| w | `token-down4` | Wide MLP down (`down_v4`) |
| r | `token-resid4` | Both residual projections |
| v | `token-stores4` | Both residuals and paired gate/up (`guvec4`) |

### Block replays

Two sweeps sampled all 32 blocks once each, four steps apart. For every sample we restored the residual before each replay, rotated through four orders with a duplicate control, and compared the BF16 Q, K, V, attention, SwiGLU and residual tensors byte for byte. All 1,536 replays matched. Each sweep recorded 1,024 token-major SDPA calls including the normal forwards, 1,024 `rotate_out` calls, 384 each for `out_v4` and `down_v4`, 128 for `guvec4` and zero head-major calls.

Each cell reports the first and shifted sweeps. For each block take the median of four trials per setting and average the two control medians. The table shows medians across blocks. Gap is the absolute difference between controls relative to their average. Positive percentages mean less time. Operator profiling adds synchronization.

| Metric | Base ms | Gap % | o % | w % | r % | v % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Block wall | 70.853 / 94.379 | 1.54 / 1.45 | +0.75 / -0.23 | +0.61 / +0.75 | +1.50 / +0.23 | +2.12 / +1.75 |
| SDPA | 26.780 / 37.138 | 1.61 / 2.44 | -0.10 / +0.43 | -0.74 / -0.35 | -0.01 / -0.66 | +0.15 / -1.07 |
| H256 | 0.208 / 0.251 | 1.18 / 9.02 | +0.08 / -0.47 | +0.21 / -0.74 | +0.10 / +1.68 | +0.38 / +1.51 |
| Out | 3.387 / 4.581 | 1.63 / 2.70 | +11.61 / +10.72 | -0.28 / -0.15 | +10.78 / +10.89 | +11.25 / +10.67 |
| Gate/up | 17.326 / 23.417 | 0.93 / 1.12 | -0.08 / -0.24 | -0.07 / -1.10 | -0.09 / -0.75 | +2.10 / +1.41 |
| Down | 9.706 / 12.739 | 0.82 / 1.00 | +0.40 / -0.46 | +6.99 / +6.41 | +6.38 / +5.81 | +6.71 / +5.96 |
| QKV + out + gate/up + down | 39.437 / 53.415 | 1.67 / 1.49 | +1.39 / +0.17 | +2.16 / +1.14 | +2.94 / +1.57 | +3.84 / +3.27 |

In both sweeps o beat both controls on the output kernel in all 32 blocks. The corresponding down kernel wins for w were 30 and 29. For total block time r beat both controls in 20 and 13 blocks, while v won in 22 and 20. The following comparisons hold the other store changes fixed. Wins here count direct comparisons within a block.

| Trial / control | Metric | Saved (%) | Wins / 32 |
| --- | ---: | ---: | ---: |
| r / o | down | +6.47 / +6.05 | 32 / 28 |
| r / o | wall | +1.22 / +0.84 | 20 / 18 |
| r / w | out | +11.08 / +11.49 | 32 / 31 |
| r / w | attention | +1.81 / +1.33 | 20 / 21 |
| r / w | wall | +0.45 / +0.44 | 19 / 20 |
| v / r | gate | +2.05 / +1.53 | 29 / 23 |
| v / r | mlp | +1.45 / +1.10 | 27 / 25 |
| v / r | wall | +0.80 / +0.41 | 22 / 18 |

### Matched DiT steps

We supplied the same latent and cached text prefix to b, r and v. After three warm-ups, we ran three cyclic orders per step and reversed direction on alternate steps. Every arm occupies every position once at each step. All 554,496 FP32 velocity elements matched on each comparison. Only b advanced Euler. Each total sums the eight per-step means of three timed forwards. The clock includes GPU completion and excludes warm-ups, output checks and Euler updates.

| Mode | Time (s) | GPU MHz | 10⁹ cycles | Time saved (%) | Wins / 8 | Cycle savings (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 27.8775 | 978.2 | 27.1375 | — | — | — |
| resid4 | 27.1519 | 959.7 | 25.9439 | +2.60 | 6 | +4.40 |
| stores4 | 27.2883 | 972.9 | 26.4104 | +2.11 | 4 | +2.68 |

Adding gate/up to r changed DiT time by +0.50% and estimated active cycles by +1.80%. It won 4/8 steps on time. Splitting by position and omitting each step in turn gives the following savings.

| Trial / control | First (%) | Middle (%) | Last (%) | Leave one step out (%) |
| --- | ---: | ---: | ---: | ---: |
| r / b | +1.01 | +5.01 | +1.82 | +1.95 ~ +3.43 |
| v / b | +3.94 | -4.07 | +6.36 | +0.40 ~ +2.97 |
| v / r | +2.96 | -9.55 | +4.62 | -1.74 ~ +0.79 |

The matched trajectory and 18 fresh comparison processes supplied 1,687 system-wide macmon readings at a requested 500 ms interval. The longest interval was 596.7 ms. GPU MHz is weighted by active time. The cycle estimates integrate frequency times active fraction and include any other GPU clients. The range for v relative to b with both endpoints shifted by up to 250 ms was +2.57% to +2.80% saved.

### Launch through PNG

We ran all six launch orders, each followed or preceded by its reverse. Each setting appeared twice in each position. Every image used a new process with shared OS file cache and no application warm-up, profiling or validation. All five MPS upsampling stages and the native VAE bottleneck attention were active. Timing starts before launch and ends at the PNG save marker. Exit includes teardown. Each cell lists b, r and v in that fixed order.

| Order | PNG (s) | DiT (s) | GPU MHz | DiT (10⁹ cycles) |
| --- | ---: | ---: | ---: | ---: |
| rvb | 31.011 / 39.072 / 35.270 | 26.234 / 27.551 / 27.792 | 914.6 / 864.4 / 895.6 | 23.882 / 23.549 / 24.740 |
| bvr | 29.787 / 27.001 / 28.255 | 25.732 / 22.930 / 24.204 | 913.7 / 1035.1 / 973.1 | 23.315 / 23.533 / 23.375 |
| vbr | 25.457 / 27.942 / 26.604 | 21.755 / 23.668 / 22.910 | 1096.1 / 1023.5 / 1020.1 | 23.622 / 24.062 / 23.241 |
| rbv | 27.521 / 25.271 / 26.661 | 23.610 / 21.349 / 22.869 | 1010.2 / 1122.2 / 1017.4 | 23.704 / 23.796 / 23.055 |
| brv | 24.858 / 26.194 / 26.155 | 21.076 / 22.440 / 22.348 | 1128.0 / 1037.9 / 1037.9 | 23.628 / 23.114 / 23.039 |
| vrb | 27.378 / 26.955 / 24.677 | 23.481 / 22.899 / 20.870 | 1004.7 / 1014.6 / 1116.0 | 23.360 / 23.022 / 23.127 |

Means over six launches per setting

| Mode | Setup (s) | DiT (s) | MHz | 10⁹ cycles | VAE (s) | PNG (s) | Exit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 1.010 | 23.6478 | 1011.2 | 23.5852 | 2.670 | 27.6685 | 27.700 |
| resid4 | 2.126 | 23.4727 | 1016.3 | 23.5128 | 2.766 | 28.7393 | 28.775 |
| stores4 | 1.402 | 23.4991 | 1010.0 | 23.4296 | 2.685 | 27.9373 | 27.967 |

Within each group, subtract the candidate from the control. The percentage divides the average difference by the control mean.

| Trial / control | Metric | Mean saved | Median saved | Saved (%) | Wins / 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| r / b | PNG (s) | -1.0708 | -0.4572 | -3.87 | 3 |
| r / b | DiT (s) | +0.1751 | -0.3671 | +0.74 | 3 |
| r / b | DiT (10⁹ cycles) | +0.0724 | +0.1200 | +0.31 | 3 |
| v / b | PNG (s) | -0.2688 | -0.1438 | -0.97 | 3 |
| v / b | DiT (s) | +0.1487 | -0.2074 | +0.63 | 3 |
| v / b | DiT (10⁹ cycles) | +0.1556 | +0.3070 | +0.66 | 4 |
| v / r | PNG (s) | +0.8020 | +0.6884 | +2.79 | 4 |
| v / r | DiT (s) | -0.0264 | -0.0748 | -0.11 | 3 |
| v / r | DiT (10⁹ cycles) | +0.0833 | +0.1163 | +0.35 | 4 |

The setup cost of the first group dominates the mean. In rvb, setup took 8.028 s for r, 3.889 s for v and 1.559 s for b. We kept every launch. Dropping just this group would turn the PNG losses into mean savings of 0.327 s for r and 0.529 s for v. Removing any other single group leaves both candidates slower on average. With all six groups, the median pair took 0.457 s longer for r and 0.144 s longer for v.

All three PNG wins for each candidate coincided with a higher active GPU frequency than b. The fresh DiT cycle estimates fell by 0.31% for r and 0.66% for v, well below the matched replay savings. Changing gate/up on top of the two residuals helped that kernel in both sweeps, yet the full DiT time increased by 0.50% in replay and 0.11% in fresh processes.

Keep r for kernel studies. A direct comparison of r and v against their head-major equivalents on the same latents would isolate the layout contribution. The control's mean launch time changed substantially between experiments 34 and 35, so comparing the two separate averages would confound the layout with run conditions.

### Distance to ten seconds

The fastest of 18 launches was vrb position 1 (v) at 24.677 s through PNG, including 20.870 s of DiT. Holding other work at 3.807 s leaves 6.193 s for DiT. That requires 3.37× the throughput and allows at most 24.19 ms per image block across 256 blocks.

On the control, the three affected projections together accounted for 42.84% of block time, averaging the two sweep medians. Even removing their entire cost from the fastest b launch would project to 15.83 s. Halving both SDPA and all four projections on the fastest overall run projects to 14.74 s using the control shares. Treat these as estimates since the profiles include extra waits and clock speeds vary.

Using the [experiment 8](#experiment-8--dit-throughput) counts of 967.5 trillion INT8 and 317.1 trillion BF16 operations, even giving the projections the *entire* DiT budget would require 156.2 TOPS. The best repeated-tile INT8 median in that study was 120.5 TOPS. The BF16 attention products alone would need 51.2 TFLOPS if given the same budget. Neither calculation includes softmax, activation functions or quantization. These are workload estimates. The earlier microbenchmark cannot establish a hardware ceiling.

### Verification and reproduction

All 23 Tokyo PNGs matched the reference, including both production shader-loading paths. A single launch of each took 27.621 s with shader source and 28.902 s with the compiled library. Both r and v matched the Kyoto reference with 157 prefix tokens under Metal API Validation. The clean production executables, Metal source and precompiled library matched `973c88f` byte for byte. All 40 offline tests and three Metal suites passed. The new modes are confined to `bench_dit_combo`. The unprefixed modes still run experiment 34.

Use Bash, Python 3.11 or newer, macmon, the macOS 26 SDK, and the prepared fixtures on M5 Max.

```bash
set -e
unset MTL_DEBUG_LAYER
make -j4 build/bench_dit_combo build/qwen_image_native build/qwen_image_native_metallib
python3 -B -m unittest discover -s tools -p 'test_*.py'
out=$(mktemp -d build/dit-combo.XXXXXX)
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused)
for mode in stores4 resid4; do
    MTL_DEBUG_LAYER=1 ./build/bench_dit_combo "${args[@]}" --pipeline-experiment "token-$mode" \
        --ref-dir build/kyoto-fox-wagasa-semi-realistic --out-png "$out/kyoto-$mode.png"
    cmp "$out/kyoto-$mode.png" build/kyoto-fox-wagasa-semi-realistic.png
done
for mode in sweep sweep-shift; do
    ./build/bench_dit_combo "${args[@]}" --pipeline-experiment "token-$mode" --ref-dir build/tokyo-1824 \
        --out-png "$out/$mode.png" --json-out "$out/$mode.json" > "$out/$mode.log" 2>&1
    python3 -B tools/analyze_dit_pipeline.py --combo "$out/$mode.log" --json-out "$out/$mode-summary.json"
done
MTL_DEBUG_LAYER=1 make test-metal
python3 -B tools/bench_dit_combo.py "$out" --tokens --capture
for order in rvb bvr vbr rbv brv vrb FM; do
    python3 -B tools/bench_dit_sustained.py "$out/fresh/$order" --order "$order" --interval 500
    python3 -B tools/analyze_dit_sustained.py "$out/fresh/$order" --json-out "$out/fresh/$order/summary.json"
done
python3 -B tools/bench_dit_combo.py "$out" --tokens --json-out "$out/trial.json"
```

## Experiment 36 · SDPA output order and head grouping

[Experiment 34](#experiment-34--head-major-attention-with-fused-projection-stores) used head-major output with 4 × 8 heads. [Experiment 35](#experiment-35--token-major-attention-with-four-channel-int8-stores) used token-major output with 1 × 32. Holding both residual projection stores fixed, how much comes from output order, and how much comes from grouping the heads?

**Keep token-major generation as the default.** With both residual stores fixed, head-major 1 × 32 averaged 0.932 s faster through PNG but took 1.37% longer in matched DiT replay. Head-major 4 × 8 lost all eight matched steps against token-major. The independent launches do not establish a repeatable kernel improvement.

The `bench_dit_combo` layout modes keep `out_v4` and `down_v4` active in every image block. All use the same W8A8 weights, grouped QKV and fused prefix with 32 QKV and 31 gate/up calls on M5 Max, macOS 26.7.3. We ran the Tokyo seed-42 fixture at 1824×1216 for eight steps with the latency trial enabled. One BF16 MPSGraph SDPA call processes all 32 heads, 8,664 queries and 8,726 keys per block. Reshaping to 4 × 8 uses a batch dimension of four in that same call.

| Case | `--pipeline-experiment` | Graph output | H256 input kernel | Gate/up |
| --- | --- | --- | --- | --- |
| t | `layout-base` | Token-major 1 × 32 | `rotate_out` | Paired |
| i | `layout-head1` | Head-major 1 × 32 | `rotate_heads` | Paired |
| j | `layout-head4` | Head-major 4 × 8 | `rotate_heads` | Paired |
| m | `layout-tokenall` | Token-major 1 × 32 | `rotate_out` | `guvec4` |
| n | `layout-headall` | Head-major 4 × 8 | `rotate_heads` | `guvec4` |

Comparing i with t removes the graph's output transpose and changes how H256 reads the result. Both paths emit token-major INT8 inputs for the same output projection. Comparing j with i changes only the head grouping. The executable caches a graph for each output order and shape. The m and n settings reproduce the three-store combinations from experiments 35 and 34 in one build.

### Block replays

Each sweep sampled all 32 blocks once, with a four-step offset between sweeps. We restored the same input before each replay and rotated five arms plus a duplicate t through four orders. All 1,536 replays matched the BF16 Q, K, V, attention, SwiGLU and residual tensors byte for byte after accounting for attention order. Each sweep recorded 640 token-major calls, 128 head-major 1 × 32 calls and 256 head-major 4 × 8 calls, including the normal forwards. Both residual kernels ran 1,024 times and `guvec4` ran 256 times.

Each cell lists the original and shifted sweeps. To measure the cost through quantization, add SDPA and H256 within each replay before taking the four-run median. The reference for a block is the average of the two t medians. Gap measures their absolute difference relative to this reference. Values below are medians across blocks. Positive savings favor the candidate.

| Metric | Base ms | Gap % | i % | j % | m % | n % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Block wall | 94.198 / 92.143 | 1.56 / 2.26 | -0.06 / +0.10 | +0.44 / +0.42 | +0.74 / +0.86 | -0.55 / +0.80 |
| SDPA | 35.731 / 34.597 | 1.80 / 1.52 | +0.48 / +1.62 | +1.13 / +1.15 | -0.14 / +0.48 | +0.07 / +2.56 |
| H256 | 0.241 / 0.240 | 5.84 / 3.78 | +5.32 / +6.67 | +7.35 / +7.14 | -0.60 / +0.79 | +5.90 / +4.52 |
| SDPA + H256 | 36.065 / 34.838 | 1.68 / 1.62 | +0.50 / +1.69 | +1.23 / +1.11 | -0.18 / +0.45 | +0.03 / +2.57 |
| Out | 4.047 / 3.932 | 3.01 / 3.44 | +0.56 / +1.01 | +0.32 / +1.16 | +0.90 / +0.79 | -0.62 / +0.36 |
| Gate/up | 23.235 / 22.781 | 1.65 / 2.73 | +0.20 / +0.79 | +0.13 / +0.41 | +2.51 / +1.42 | +1.52 / +1.57 |
| Down | 11.792 / 11.688 | 1.90 / 2.00 | +0.51 / +0.60 | +1.10 / +0.60 | +0.23 / -1.08 | -0.34 / -0.68 |
| QKV + out + gate/up + down | 52.373 / 51.168 | 1.91 / 2.41 | -1.29 / -0.07 | -0.44 / +0.34 | +1.93 / +0.41 | -1.23 / +0.80 |

The combined SDPA and H256 time for j fell by 1.23% and 1.11%, below the duplicate-control gaps of 1.68% and 1.62%. For i the savings were 0.50% and 1.69%. For i and j, the H256 kernel itself improved by 5.32–7.35% but took only about 0.26% of the control block. The following comparisons pair the two candidates directly at each block.

| Trial / control | Metric | Saved (%) | Wins / 32 |
| --- | ---: | ---: | ---: |
| j / i | SDPA + H256 | +0.01 / +0.97 | 16 / 19 |
| j / i | Block wall | +0.60 / +0.83 | 18 / 19 |
| n / m | SDPA + H256 | -0.46 / +0.72 | 15 / 19 |
| n / m | Block wall | -1.23 / -0.26 | 14 / 15 |
| n / j | Gate/up | +1.79 / +1.27 | 21 / 21 |
| n / j | Block wall | -1.18 / +0.98 | 12 / 18 |

### Matched trajectory

We ran t, i and j on identical latents with the same cached text prefix. Three warm-ups preceded 72 timed forwards. Each arm appeared in each position once per step. Direction alternated between steps. All 554,496 FP32 velocity values matched on each comparison. Only t advanced Euler. The trace recorded exactly 800 graph calls per layout, 2,400 calls each to the out and down kernels, and no four-channel gate/up dispatches. Each total sums eight per-step means of three timed forwards including GPU completion. The comparison and Euler update occur outside the timer.

| Mode | Time (s) | GPU MHz | 10⁹ cycles | Time saved (%) | Wins / 8 | Cycle savings (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 29.8621 | 833.4 | 24.8400 | — | — | — |
| head1 | 30.2718 | 828.9 | 24.9885 | -1.37 | 3 | -0.60 |
| head4 | 30.7676 | 826.4 | 25.3675 | -3.03 | 0 | -2.12 |

All eight steps took longer for j than for t. Grouping alone cost 1.64% of DiT time and 1.52% of estimated cycles versus i. Removing any one step leaves all three comparisons slower. The position columns split each set of three by execution order.

| Trial / control | First (%) | Middle (%) | Last (%) | Leave one step out (%) |
| --- | ---: | ---: | ---: | ---: |
| i / t | -2.55 | +5.08 | -6.89 | -2.01 ~ -0.33 |
| j / t | -2.67 | -1.36 | -5.17 | -3.41 ~ -2.37 |
| j / i | -0.12 | -6.78 | +1.61 | -2.32 ~ -0.97 |

The replay and 18 main launches supplied 1,789 system-wide macmon readings at a requested 500 ms period. The longest interval was 579.4 ms. We integrate frequency times active fraction over each window and weight frequency by active time. These estimates include other GPU clients. Moving both endpoints by ±250 ms kept the cycle penalty for j versus t between 1.92% and 2.31%.

### Launch through PNG

Every setting appears twice in each position across six orders arranged in reverse pairs. All launches share the OS file cache. Each process starts without application warm-up, operator profiling or validation and uses native VAE bottleneck attention and all five MPS upsampling stages. PNG timing runs from launch to the save marker. Exit includes teardown. Each cell lists t, i and j in that fixed order.

| Order | PNG (s) | DiT (s) | GPU MHz | DiT (10⁹ cycles) |
| --- | ---: | ---: | ---: | ---: |
| jti | 32.570 / 29.786 / 38.323 | 26.600 / 25.491 / 30.200 | 908.0 / 909.0 / 779.8 | 23.913 / 22.988 / 23.353 |
| itj | 27.142 / 27.256 / 27.095 | 23.198 / 23.366 / 23.335 | 1008.4 / 1001.8 / 999.5 | 23.238 / 23.277 / 23.187 |
| tij | 26.057 / 25.975 / 25.739 | 22.216 / 22.129 / 21.897 | 1065.2 / 1058.2 / 1073.5 | 23.453 / 23.216 / 23.300 |
| jit | 28.315 / 24.726 / 25.768 | 23.806 / 21.010 / 21.949 | 1006.9 / 1119.2 / 1071.0 | 23.663 / 23.275 / 23.332 |
| ijt | 30.605 / 26.159 / 29.867 | 26.424 / 22.376 / 25.586 | 944.1 / 1042.9 / 966.4 | 24.861 / 23.191 / 24.655 |
| tji | 32.523 / 37.717 / 32.288 | 27.299 / 32.136 / 27.457 | 912.1 / 858.2 / 915.2 | 24.890 / 27.450 / 25.124 |

Means across six launches per setting

| Mode | Setup (s) | DiT (s) | MHz | 10⁹ cycles | VAE (s) | PNG (s) | Exit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 1.232 | 24.9237 | 974.1 | 24.0031 | 2.935 | 29.5352 | 29.573 |
| head1 | 0.922 | 24.4179 | 998.2 | 23.8995 | 2.914 | 28.6033 | 28.633 |
| head4 | 1.540 | 25.0707 | 967.6 | 23.8252 | 2.773 | 29.8467 | 29.878 |

Within each group subtract the candidate value from the control. The percentage divides the average difference by the control mean.

| Trial / control | Metric | Mean saved | Median saved | Saved (%) | Wins / 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| i / t | PNG (s) | +0.9319 | +1.4327 | +3.16 | 4 |
| i / t | DiT (s) | +0.5058 | +0.5982 | +2.03 | 4 |
| i / t | DiT (10⁹ cycles) | +0.1036 | +0.3125 | +0.43 | 4 |
| j / t | PNG (s) | -0.3115 | +0.2762 | -1.05 | 5 |
| j / t | DiT (s) | -0.1469 | +0.0909 | -0.59 | 3 |
| j / t | DiT (10⁹ cycles) | +0.1779 | +0.1794 | +0.74 | 5 |
| j / i | PNG (s) | -1.2434 | -0.4405 | -4.35 | 3 |
| j / i | DiT (s) | -0.6527 | -0.4538 | -2.67 | 3 |
| j / i | DiT (10⁹ cycles) | +0.0743 | -0.0706 | +0.31 | 2 |

The primary comparison favored i in four groups. Omitting one group at a time leaves 0.229–2.157 s saved through PNG, while the DiT interval ranges from 0.202 s lost to 1.574 s saved. Of the mean 0.932 s through PNG, 0.311 s came from setup. Average active GPU frequency rose from 974.1 to 998.2 MHz and estimated DiT cycles fell by only 0.43%. Three of the four PNG wins came at higher frequency. In the matched trajectory, the same layout used 0.60% more cycles than t.

When i launched before t, it saved 2.640 s through PNG on average. When t launched before i, i took 0.776 s longer. Averaging each order with its reverse gave savings of 1.335, 1.835 and −0.374 s.

The 4 × 8 setting won five of six PNG comparisons with a median saving of 0.276 s. The loss of 5.75 s in the first group outweighed the other five gains. Its mean PNG time increased by 0.312 s. Keep the 1 × 32 head-major setting for further measurement. A useful control would interleave duplicate token-major launches with i using a precompiled library, then compare run-to-run noise with the apparent layout effect.

### Additional four-channel gate/up comparison

The two sweeps disagreed on the sign of the n versus m difference through H256. We followed up with two separate four-launch traces in opposite orders, using the same binary and telemetry checks. We paired adjacent launches within each trace. This tests the joint layout and grouping change with `guvec4` enabled.

| Order | m PNG (s) | n PNG (s) | Saved (s) | m DiT (s) | n DiT (s) | Saved (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mn | 30.268 | 34.420 | -4.153 | 25.757 | 27.034 | -1.277 |
| nm | 35.888 | 34.097 | +1.791 | 29.085 | 28.387 | +0.698 |
| nm | 33.866 | 39.066 | -5.200 | 26.382 | 29.247 | -2.865 |
| mn | 41.571 | 40.687 | +0.884 | 34.479 | 32.610 | +1.868 |

The head-major 4 × 8 path (n) won two of four pairs. It averaged 37.068 s through PNG compared with 35.398 s for m. Of the 1.669 s mean loss, setup accounted for 1.017 s. DiT took 1.36% longer even though estimated active cycles fell by 2.17%. Average active frequency was lower for n in all four pairs. The extra launches do not support changing the default layout.

We kept the raw files for the first mnnm trace and omitted its four timings from the comparison. On its first launch the VAE interval reconstructed from the output markers was 8.59 ms shorter than the internal timer. The existing lower tolerance is −5 ms. We repeated the whole four-launch trace with unchanged thresholds. All four excluded PNGs also matched. No primary comparison was excluded.

### Ten-second budget

The fastest of the 18 main launches was jit position 2 (i) at 24.726 s through PNG with 21.010 s of DiT. Across the 28 accepted fresh launches, including the additional pairs and two production checks, the best time was 24.726 s. Holding the other 3.716 s fixed, DiT would need to fall from 21.010 to 6.284 s. That requires 3.34× the throughput, allowing at most 24.55 ms per image block.

SDPA and its H256 quantizer accounted for 38.63% of t block time, averaging the two sweep medians. Even subtracting this whole share of DiT from the fastest t launch projects to 17.48 s. Halving SDPA and all four projections on the fastest main launch projects to 14.80 s. These estimates use synchronized block profiles collected at different frequencies.

### Verification and reproduction

All 31 Tokyo PNGs in the accepted set matched the reference, including production launches with Metal source (38.667 s) and the precompiled library (37.048 s). Both i and j matched the Kyoto reference with 157 prefix tokens under Metal API Validation. A clean build reproduced the two production executables, Metal source and library from `15206af` byte for byte. All 44 offline tests and three Metal suites passed. The updated analyzer reproduced both earlier triplet reports byte for byte.

Use Bash, Python 3.11 or newer, macmon, the macOS 26 SDK and both prepared fixtures on M5 Max. If the analyzer rejects a trace for a timing or telemetry fault, retain that directory and rerun that entire order in a new directory. The last command reports candidate minus control for the additional pairs, so negative times there indicate savings.

```bash
set -e
unset MTL_DEBUG_LAYER
make -j4 build/bench_dit_combo build/qwen_image_native build/qwen_image_native_metallib
python3 -B -m unittest discover -s tools -p 'test_*.py'
out=$(mktemp -d build/dit-combo.XXXXXX)
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused)
for mode in head1 head4; do
    MTL_DEBUG_LAYER=1 ./build/bench_dit_combo "${args[@]}" --pipeline-experiment "layout-$mode" \
        --ref-dir build/kyoto-fox-wagasa-semi-realistic --out-png "$out/kyoto-$mode.png"
    cmp "$out/kyoto-$mode.png" build/kyoto-fox-wagasa-semi-realistic.png
done
for mode in sweep sweep-shift; do
    ./build/bench_dit_combo "${args[@]}" --pipeline-experiment "layout-$mode" --ref-dir build/tokyo-1824 \
        --out-png "$out/$mode.png" --json-out "$out/$mode.json" > "$out/$mode.log" 2>&1
    python3 -B tools/analyze_dit_pipeline.py --combo "$out/$mode.log" --json-out "$out/$mode-summary.json"
done
MTL_DEBUG_LAYER=1 make test-metal
python3 -B tools/bench_dit_combo.py "$out" --layouts --capture
for order in jti itj tij jit ijt tji FM mnnm nmmn; do
    python3 -B tools/bench_dit_sustained.py "$out/fresh/$order" --order "$order" --interval 500
    python3 -B tools/analyze_dit_sustained.py "$out/fresh/$order" --json-out "$out/fresh/$order/summary.json"
done
python3 -B tools/bench_dit_combo.py "$out" --layouts --json-out "$out/trial.json"
PYTHONPATH=tools python3 -B - "$out/fresh" <<'PY'
from pathlib import Path
import sys
from analyze_dit_pipeline import paired_processes
from analyze_dit_sustained import analyze
from bench_dit_sustained import GRAPHS
runs = [r for order in ("mnnm", "nmmn") for r in analyze(Path(sys.argv[1]) / order)["runs"]]
print(paired_processes(runs, "m", GRAPHS))
PY
```

## Experiment 37 · Precompiled DiT layouts with duplicate controls

[Experiment 36](#experiment-36--sdpa-output-order-and-head-grouping) found a 0.932 s mean advantage for head-major 1 × 32 through PNG and a 1.37% loss in matched DiT. Does the apparent gain survive two identical controls and a precompiled Metal library?

**Keep token-major output and leave production unchanged.** Head-major with the precompiled library averaged 36.736 s through PNG versus 35.954 s for the two token-major controls. It also took 3.66% longer on the same DiT inputs. At fixed head-major layout, precompilation saved 276 ms on library and first pipeline creation but won only two of six PNG comparisons.

### What changed

The new benchmark target `bench_dit_combo_metallib` embeds a library built from the same Metal source as `bench_dit_combo`. It uses the production compiler flags and retains source fallback. The analyzer checks which library actually loaded and rejects fallback in the compiled runs. The initial timer covers library creation and the first pipeline. Other pipeline states and MPSGraph can still be built at runtime.

| Case | Binary | Layout | H256 |
| --- | --- | --- | --- |
| u, e | `bench_dit_combo_metallib` | `layout-base`, token-major | `rotate_out` |
| k | `bench_dit_combo_metallib` | `layout-head1`, head-major | `rotate_heads` |
| i | `bench_dit_combo` | `layout-head1`, head-major | `rotate_heads` |

We kept the M5 Max, macOS 26.7.3, Tokyo seed 42, 1824×1216, eight steps, W8A8 latency trial, grouped QKV, fused prefix, paired gate/up and four-channel residual stores (`out_v4`, `down_v4`) fixed. Each block used one BF16 MPSGraph SDPA call for all 32 heads, 8,664 queries and 8,726 keys. Only the output order and its H256 reader changed between u and k. Comparing i and k measures the effect of the library build at fixed head-major layout.

### Block replays

We repeated the two six-way sweeps from experiment 36 with the compiled library. The second sweep moves each of the 32 blocks by four denoising steps. All 1,536 replays reproduced the reference BF16 tensors exactly after accounting for the attention permutation.

Each cell shows the first and shifted sweeps. For each block we took the median of four rotations per arm, averaged the two token-major controls and computed the absolute gap between them. Percentages use the control average as denominator. The table gives medians across blocks for the k comparison. Positive savings favor k. Wins count blocks where k beat both controls.

| Metric | Control (ms) | Gap (%) | Saved (%) | Wins / 32 |
| --- | ---: | ---: | ---: | ---: |
| SDPA | 34.812 / 35.511 | 1.65 / 3.98 | +0.17 / +1.16 | 10 / 10 |
| H256 | 0.231 / 0.252 | 3.44 / 6.30 | +10.40 / +5.09 | 28 / 14 |
| SDPA + H256 | 35.031 / 35.776 | 1.68 / 3.90 | +0.26 / +1.15 | 11 / 10 |
| All projections | 51.348 / 53.160 | 2.39 / 3.04 | -0.83 / +0.35 | 10 / 10 |
| Block wall | 91.716 / 108.233 | 1.23 / 7.45 | -0.49 / +2.53 | 10 / 13 |

H256 alone improved in both sweeps, but accounted for about 0.25% of control block time. Through SDPA and H256 together the median savings were smaller than the duplicate gaps in both sweeps. The block wall time changed direction.

### Matched trajectory

The compiled `layout-controls` mode labels a second execution of the base graph as `repeat`. After three warm-ups, we rotated the three labels three times per step and reversed the rotation direction on alternating steps. All 75 forwards used the same input as the corresponding control at that step and agreed on all 554,496 FP32 velocity values. Only the base velocity advanced the trajectory. We counted 1,600 token-major and 800 head-major calls, 2,400 calls to each residual store and zero `guvec4` calls.

| Step | Base (s) | Repeat (s) | Head (s) | Saved (ms) | Gap (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.7729 | 3.8559 | 4.1915 | -377.03 | 82.96 |
| 2 | 4.0680 | 4.0298 | 4.5427 | -493.79 | 38.13 |
| 3 | 4.6497 | 4.6854 | 4.3787 | +288.81 | 35.71 |
| 4 | 4.0286 | 3.7211 | 4.6734 | -798.47 | 307.53 |
| 5 | 3.5462 | 3.6275 | 3.6875 | -100.64 | 81.31 |
| 6 | 3.7818 | 3.9127 | 3.7143 | +133.00 | 130.87 |
| 7 | 4.1080 | 4.1859 | 3.9108 | +236.12 | 77.92 |
| 8 | 3.9204 | 3.8483 | 3.9374 | -53.07 | 72.11 |

Summing the eight per-step means gives 31.8712 s for the duplicate average and 33.0362 s for head-major. Head-major took 3.66% longer overall with 3/8 wins against the average and 3/8 against both. The median paired saving was -76.85 ms per step and the median control gap was 79.62 ms. Estimated active cycles rose 6.00%. The increase changed to 6.15% and 5.94% when shifting the sampling windows by −250 ms and +250 ms.

Using the median of three passes per step instead gives a 4.92% increase in head-major time. Omitting each step in turn leaves an increase of 1.31–5.34%.

### Fresh processes

Each group runs two identical token-major commands (u, e), a compiled head-major launch (k) and a source head-major launch (i). Only the output paths differ between u and e. Each order has its reverse. Dropping i yields all six permutations of u, k and e. Adjacent i and k run first in their pair three times each. In the final four groups each label occupies each absolute position once. We report those groups separately as a sensitivity check.

PNG time starts at process launch and ends at the saved-file marker. Exit also includes cleanup. A single macmon trace per group samples the entire system every 500 ms. GPU cycles are estimates from active time and frequency.

PNG times, savings and the absolute gap between u and e are in seconds. Layout savings subtract k from the mean of u and e. Precompile savings subtract k from i. The last column gives the library and initial pipeline time in milliseconds.

| Order | u PNG | e PNG | k PNG | i PNG | Layout saved | Gap | Precompile saved | i / k (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uike | 42.197 | 37.932 | 41.797 | 38.372 | -1.733 | 4.264 | -3.425 | 769.988 / 2.102 |
| ekiu | 35.985 | 38.905 | 34.444 | 37.406 | +3.002 | 2.920 | +2.963 | 481.934 / 1.177 |
| kieu | 34.474 | 35.031 | 33.464 | 34.676 | +1.288 | 0.558 | +1.212 | 405.139 / 1.104 |
| ueik | 29.260 | 33.917 | 38.506 | 35.748 | -6.918 | 4.657 | -2.758 | 1.717 / 2.820 |
| euki | 34.399 | 32.803 | 34.884 | 34.599 | -1.284 | 1.597 | -0.285 | 3.863 / 1.429 |
| ikue | 39.373 | 37.172 | 37.318 | 32.031 | +0.955 | 2.201 | -5.287 | 7.358 / 3.092 |

Means over six launches per case. The library and first pipeline are timed before model load and buffer preparation (setup). Both contribute to PNG time.

| Case | Library + first pipeline (ms) | Setup (s) | DiT (s) | MHz | 10⁹ cycles | VAE (s) | PNG (s) | Exit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| u | 1.819 | 2.296 | 29.910 | 835.6 | 24.724 | 3.257 | 35.948 | 35.992 |
| e | 1.811 | 2.383 | 29.793 | 843.6 | 24.948 | 3.253 | 35.960 | 36.008 |
| k | 1.954 | 1.668 | 31.122 | 844.1 | 26.173 | 3.428 | 36.736 | 36.787 |
| i | 278.333 | 1.430 | 29.647 | 834.9 | 24.477 | 3.398 | 35.472 | 35.523 |

Each percentage divides the mean paired saving by the mean reference value. Wins use the reference average for layout and i for precompilation.

| Comparison | Metric | Mean saved | Median saved | Saved (%) | Wins / 6 |
| --- | --- | ---: | ---: | ---: | ---: |
| Layout | DiT (s) | -1.2703 | -0.4286 | -4.26 | 3 |
| Layout | DiT (10⁹ cycles) | -1.3369 | -0.8821 | -5.38 | 2 |
| Layout | PNG (s) | -0.7816 | -0.1646 | -2.17 | 3 |
| Precompile | Library + first pipeline (ms) | +276.3792 | +204.1505 | +99.30 | 5 |
| Precompile | Setup (s) | -0.2377 | -0.2543 | -16.62 | 3 |
| Precompile | DiT (s) | -1.4745 | -1.3824 | -4.97 | 2 |
| Precompile | PNG (s) | -1.2635 | -1.5219 | -3.56 | 2 |

The token-major controls averaged 35.954 s through PNG. Their median absolute difference within a group was 2.560 s. The head-major launch beat both controls in 2/6 groups and trailed both in 2/6. Its saving over the control average exceeded the absolute control gap in 2/6 groups. These counts describe observed variation. They do not establish a statistical confidence interval.

Omitting one group at a time gave a range of -1.538 to +0.446 s saved through PNG for the layout change and -2.109 to -0.459 s for precompilation. In the four position-balanced groups, layout savings averaged -1.490 s (2/4 wins) and precompilation savings averaged -1.780 s (1/4 wins).

When k ran before i, it saved 1.296 s through PNG on average compared with i. When i ran before k, k took 3.823 s longer. The library and initial pipeline timer fell from 278.333 to 1.954 ms. Model loading and buffer preparation took 0.238 s longer on average. Taken together the two timers saved only 38.7 ms.

The first three source launches took 405–770 ms to create the library and initial pipeline. The last three took 1.7–7.4 ms. We started new processes without flushing system caches. The mean saving on this timer depends on that mix. The 1.2635 s mean loss through PNG also includes a 1.4745 s increase in DiT time. These six pairs give no evidence of a consistent end-to-end benefit from precompiling the benchmark shaders.

### Ten-second budget

The fastest of the 24 launches was ueik position 1 (u) at 29.260 s through PNG. Holding the other 4.312 s fixed leaves 5.688 s for DiT, down from 24.948 s. That requires 4.39× the throughput, or about 22.22 ms per block across 256 blocks.

SDPA and H256 accounted for 38.16% of control block time, averaging the two sweep medians. Removing that entire share of DiT from the fastest token-major control (29.260 s) projects to 19.74 s through PNG. Halving SDPA and all four projections on the fastest of the 24 launches projects to 17.67 s. These are estimates using synchronized block timings at different GPU frequencies.

### Verification and reproduction

All 29 Tokyo PNGs in the accepted set matched the reference byte for byte, including production checks with Metal source (31.728 s) and the precompiled library (32.310 s). Both compiled layouts matched the Kyoto reference with 157 prefix tokens under Metal API Validation. The first matched trace had a sampling gap of 1.832 s, exceeding the 1 s limit. We retained it and its matching PNG, excluded its timings and repeated the complete trajectory with the original thresholds. All six fresh groups passed on the first attempt.

A clean build reproduced the two production executables, Metal source and library from `4504948` byte for byte. All 48 offline tests and three Metal suites passed. The analyzer reproduced the complete reports for experiments 34–36 exactly.

Use Bash, Python 3.11 or newer, macmon, the macOS 26 SDK and both prepared fixtures. For a timing or telemetry rejection, retain that directory and rerun the whole order once with unchanged checks.

```bash
set -euo pipefail
unset MTL_DEBUG_LAYER
make -j4 build/bench_dit_combo build/bench_dit_combo_metallib build/qwen_image_native build/qwen_image_native_metallib
python3 -B -m unittest discover -s tools -p 'test_*.py'
out=$(mktemp -d build/dit-combo.XXXXXX)
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused)
for mode in head1 base; do
    MTL_DEBUG_LAYER=1 ./build/bench_dit_combo_metallib "${args[@]}" --pipeline-experiment "layout-$mode" \
        --ref-dir build/kyoto-fox-wagasa-semi-realistic --out-png "$out/kyoto-$mode.png" \
        --json-out "$out/kyoto-$mode.json" > "$out/kyoto-$mode.log" 2>&1
    grep -F 'Kernel library=metallib,' "$out/kyoto-$mode.log"
    cmp "$out/kyoto-$mode.png" build/kyoto-fox-wagasa-semi-realistic.png
done
for mode in sweep sweep-shift; do
    ./build/bench_dit_combo_metallib "${args[@]}" --pipeline-experiment "layout-$mode" --ref-dir build/tokyo-1824 \
        --out-png "$out/$mode.png" --json-out "$out/$mode.json" > "$out/$mode.log" 2>&1
    python3 -B tools/analyze_dit_pipeline.py --combo --metallib "$out/$mode.log" --json-out "$out/$mode-summary.json"
done
MTL_DEBUG_LAYER=1 make test-metal
python3 -B tools/bench_dit_combo.py "$out" --compiled --capture
for order in uike ekiu kieu ueik euki ikue FM; do
    python3 -B tools/bench_dit_sustained.py "$out/fresh/$order" --order "$order" --interval 500
    python3 -B tools/analyze_dit_sustained.py "$out/fresh/$order" --json-out "$out/fresh/$order/summary.json"
done
python3 -B tools/bench_dit_combo.py "$out" --compiled --json-out "$out/trial.json"
```

## Experiment 38 · INT8 MLP tile order

[Experiment 13](#experiment-13--int8-projection-stores) varied panel height and output vector width. Here we keep the four-channel stores from [experiment 35](#experiment-35--token-major-attention-with-four-channel-int8-stores) and change which output tile each Metal threadgroup computes. Can nearby groups share more of the input and weight data?

**Keep the original dynamic panels.** Fixed-height addressing won all eight steps of the initial matched replay, but saved only 1.09% in total and took 0.296 s longer through PNG on average. Morton order won just two of six PNG comparisons against the original. Neither change consistently reduced the two projection times across both block sweeps.

### Fixed and interleaved coordinates

Both MLP projections compute 64 × 128 output tiles with INT8 inputs, four SIMD groups and 32 KiB of INT32 scratch per threadgroup. Gate/up computes 64 pairs per tile at depth 4,096. Down computes 128 output channels at depth 12,288. The 8,664 image rows span 136 token tiles (M). Gate/up has 192 channel tiles (N) and down has 32. All three counts are divisible by eight. The last token tile contains 24 valid rows, so the existing row bounds checks still apply.

A group of 64 consecutive linear IDs covers an 8 × 8 region. The table lists the axes selected by the low six bits of the ID, least significant bit first. These are assignments to threadgroups. Hardware decides their execution order.

| Case | Mode after `tile-` | Bits | Mapping |
| --- | --- | --- | --- |
| l | `base` | MMMNNN | Existing `guvec4` and `down_v4` with dynamic height |
| p | `panel8` | MMMNNN | Same coordinates with fixed shifts and masks |
| z | `mortonM` | MNMNMN | Morton order with the token coordinate first |
| q | `row8` | NNNMMM | Move along channels first |
| s | `mortonN` | NMNMNM | Morton order with the channel coordinate first |

Comparing p with l isolates the address calculation. Comparing z with p isolates traversal at fixed height. Comparing z with l measures their combined effect. The block sweeps also include q and s. A host test checks all 121,856 assignments across the four fixed mappings and both grids by encoding the output coordinates back into linear IDs and checking for duplicates.

All five modes use the same precompiled combo executable, W8A8 weights, grouped QKV, token-major BF16 SDPA, `out_v4`, H256, fused prefix and VAE. No weights are repacked for the new traversal. Measurements use Apple M5 Max, macOS 26.7.3, Tokyo seed 42, 1824×1216 and all eight steps with the latency trial enabled.

### Block replays

We sampled all 32 blocks twice, shifting each block by four denoising steps on the second sweep. Each sampled block used four rotations of the five modes plus a duplicate l. The 1,536 replays restored the original input. All BF16 Q, K, V, attention, SwiGLU and residual tensors matched byte for byte. Including the eight ordinary forwards, each sweep completed 512 MLP pairs with l and 128 with each alternative.

Each cell gives the first and shifted sweeps. We added gate/up and down times within each replay before taking four-run medians. Each block's reference is the average of its two l medians. Gap is their absolute difference as a percentage of that average. The table gives medians across blocks. Positive savings favor the candidate throughout this experiment.

| Metric | Control (ms) | Gap (%) | p (%) | z (%) | q (%) | s (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate/up | 21.953 / 24.215 | 1.63 / 0.90 | +1.18 / -0.10 | -0.15 / +0.09 | -0.46 / -0.26 | -0.38 / -0.41 |
| Down | 11.472 / 12.519 | 1.38 / 0.55 | +0.39 / -0.53 | -0.29 / -0.15 | +0.04 / -0.60 | +0.16 / -0.21 |
| MLP sum | 33.420 / 36.710 | 1.04 / 0.67 | +0.93 / -0.11 | -0.17 / -0.04 | +0.05 / -0.33 | -0.36 / -0.55 |
| Block wall | 93.388 / 97.151 | 2.23 / 1.35 | +0.78 / -0.33 | -0.58 / -0.32 | -0.17 / -0.16 | -0.14 / -0.50 |

At fixed height, z took 0.12% and 0.06% longer than p on the combined MLP projections, winning 16/32 and 14/32 blocks. Both N-first orders were also slower than p in the median paired comparison in each sweep.

Counting two operations per logical INT8 multiply-add gives 2.616 trillion operations per MLP pair. Dividing by the two kernel times, including their epilogues, gives the following median effective rates. They exclude separate quantization and the rest of the block.

| Sweep | l (TOPS) | p (TOPS) | z (TOPS) | q (TOPS) | s (TOPS) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 78.29 | 78.70 | 77.54 | 77.48 | 76.96 |
| Shifted | 71.27 | 71.37 | 71.35 | 70.93 | 71.02 |

### Matched trajectory

The `tile-triplets` diagnostic warms each configuration once and rotates l, p and z three times per step, reversing direction on alternate steps. Only l advances the trajectory. All 554,496 FP32 velocity values matched at each step. Each setting completed 800 gate/up and down pairs over 25 forwards. The figures below sum the eight per-step means of the three timed passes per setting.

Matched DiT totals were 27.3411 s for l, 27.0428 s for p, 27.2272 s for z. To check sensitivity to outlying passes we also recomputed each step with the median of the three passes.

| Trial / control | Saved (ms/step) | Saved (%) | Wins / 8 | Median pass saving (%) | Active cycles saved (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| p / l | +37.28 | +1.09 | 8 | +0.75 | +0.36 |
| z / p | -23.04 | -0.68 | 4 | -0.56 | -0.22 |
| z / l | +14.23 | +0.42 | 6 | +0.19 | +0.14 |

The first replay and all 18 launch measurements ran on external power. Dropping any one step from the initial replay still left p ahead of l by 0.88–1.23%. Estimated active cycles fell by only 0.36%.

After observing eight wins we ran the same diagnostic again, about 5 h 41 min after the production checks. All 415 samples of this separate run indicated battery power. We kept the comparisons within each run and did not pool the timings. The second replay gave 19.9483 s for l, 19.9305 s for p and 19.9880 s for z. The saving for p fell to 0.09% (5/8 wins), ranging from −0.10% to +0.47% when omitting a step. The z variant took 0.20% longer than l. The original eight wins did not repeat.

### Independent processes

We ran all six permutations of l, p and z, pairing each order with its reverse. Every case occupied each position twice. The primary latency spans process launch to the saved PNG marker. Exit includes cleanup. System caches remained in place. A continuous macmon trace per group samples system-wide GPU activity every 500 ms. Cycle counts are estimates from active time and frequency.

Each triple lists l / p / z regardless of execution order.

| Order | PNG (s) | DiT (s) | Active MHz | DiT (10⁹ cycles) |
| --- | ---: | ---: | ---: | ---: |
| lpz | 33.993 / 32.367 / 30.064 | 25.716 / 27.144 / 25.598 | 916.0 / 855.2 / 896.6 | 23.351 / 23.075 / 22.827 |
| zpl | 28.347 / 30.238 / 28.949 | 24.438 / 25.685 / 24.395 | 946.4 / 897.4 / 946.9 | 22.909 / 22.874 / 22.859 |
| pzl | 25.438 / 26.880 / 25.634 | 21.727 / 22.991 / 21.921 | 1072.6 / 1010.3 / 1064.8 | 23.058 / 23.110 / 23.181 |
| lzp | 25.299 / 24.843 / 24.702 | 21.593 / 21.182 / 21.072 | 1080.7 / 1103.5 / 1109.0 | 23.198 / 23.108 / 23.170 |
| zlp | 24.388 / 24.505 / 24.898 | 20.741 / 20.807 / 21.250 | 1126.6 / 1122.9 / 1096.9 | 23.232 / 23.161 / 23.109 |
| plz | 24.276 / 24.683 / 24.410 | 20.611 / 21.023 / 20.718 | 1132.6 / 1111.4 / 1128.2 | 23.078 / 23.210 / 23.130 |

Means over six launches per case. Setup covers model loading and buffer preparation.

| Case | Library + first pipeline (ms) | Setup (s) | DiT (s) | VAE (s) | PNG (s) | Exit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| l | 1.288 | 1.526 | 22.471 | 2.634 | 26.957 | 26.997 |
| p | 1.429 | 1.113 | 23.139 | 2.662 | 27.252 | 27.282 |
| z | 1.304 | 0.969 | 22.492 | 2.646 | 26.443 | 26.473 |

Savings subtract the trial from its control in each group. The percentage divides mean savings by the mean control. The last column gives the range of mean PNG savings when omitting each group in turn.

| Trial / control | Mean PNG saved (s) | Median (s) | PNG saved (%) | Wins / 6 | DiT saved (%) | Cycles saved (%) | Omit one (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p / l | -0.2956 | -0.2616 | -1.10 | 2 | -2.97 | +0.21 | -0.680 to +0.023 |
| z / p | +0.8098 | +0.7594 | +2.97 | 5 | +2.79 | +0.19 | +0.511 to +1.050 |
| z / l | +0.5142 | -0.1650 | +1.91 | 2 | -0.09 | +0.40 | -0.169 to +0.737 |

The p launch took 0.296 s longer through PNG than l on average and won one of six DiT comparisons. The apparent 0.514 s mean PNG saving for z over l came with a 0.557 s saving in model loading and buffer preparation. Omitting the first group reverses the PNG result to a 0.169 s loss. Median PNG time differences and the win count also favor l.

The z launch reached PNG in less time than p in five of six groups. Those were exactly the five groups in which z had the higher active GPU frequency. Estimated cycles fell only 0.19%, and the two synchronized MLP comparisons favored p by less than 0.2%. These data do not isolate a reproducible throughput improvement from Morton order.

### Ten-second budget

The fastest of the 18 trial launches was plz position 2 (l) at 24.276 s through PNG. Holding the other 3.665 s fixed leaves 6.335 s for DiT, down from 20.611 s. That requires 3.25× the throughput, or 24.75 ms per block across 256 blocks.

The two MLP projections accounted for 37.40% of control block time, averaging the two sweep medians. Removing that entire share of DiT projects to 16.57 s through PNG. Halving SDPA and all four INT8 projections projects to 14.57 s. These estimates apply synchronized block shares to a separate unprofiled launch at a different GPU frequency.

The two MLP products account for 669.81 trillion of the 967.50 trillion logical INT8 operations across the image blocks. Using the count from [experiment 8](#experiment-8--dit-throughput), the four dense projections alone would require 152.7 effective TOPS even if they had the entire 6.335 s DiT budget. This workload estimate excludes attention and other operators. It does not establish a hardware limit.

### Verification and reproduction

All 24 Tokyo PNGs in the accepted set matched the reference byte for byte. Production checks with Metal source and the precompiled library took 25.632 and 24.547 s through PNG respectively. The three primary configurations also matched the Kyoto reference with 157 prefix tokens under Metal API Validation. Both matched trajectories, all six launch groups and the production checks passed the original timing and telemetry checks on the first attempt.

A clean build reproduced both production executables, Metal source and library from `cc5dbeb` byte for byte. The tile coordinate test, 53 offline tests and three Metal suites passed. The updated analyzer reproduced the complete reports for experiments 34–37 exactly.

Use Bash, Python 3.11 or newer, macmon, the macOS 26 SDK and both prepared fixtures. Preserve a rejected timing or telemetry trace and repeat the entire order once with the same checks.

```bash
set -euo pipefail
unset MTL_DEBUG_LAYER
make -j4 build/test_dit_tiles build/bench_dit_combo_metallib build/qwen_image_native build/qwen_image_native_metallib
./build/test_dit_tiles
python3 -B -m unittest discover -s tools -p 'test_*.py'
out=$(mktemp -d build/dit-combo.XXXXXX)
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused)
for mode in mortonM panel8 base; do
    MTL_DEBUG_LAYER=1 ./build/bench_dit_combo_metallib "${args[@]}" --pipeline-experiment "tile-$mode" \
        --ref-dir build/kyoto-fox-wagasa-semi-realistic --out-png "$out/kyoto-$mode.png" \
        --json-out "$out/kyoto-$mode.json" > "$out/kyoto-$mode.log" 2>&1
    grep -F 'Kernel library=metallib,' "$out/kyoto-$mode.log"
    cmp "$out/kyoto-$mode.png" build/kyoto-fox-wagasa-semi-realistic.png
done
for mode in sweep sweep-shift; do
    ./build/bench_dit_combo_metallib "${args[@]}" --pipeline-experiment "tile-$mode" --ref-dir build/tokyo-1824 \
        --out-png "$out/$mode.png" --json-out "$out/$mode.json" > "$out/$mode.log" 2>&1
    python3 -B tools/analyze_dit_pipeline.py --combo --metallib "$out/$mode.log" --json-out "$out/$mode-summary.json"
done
MTL_DEBUG_LAYER=1 make test-metal
python3 -B tools/bench_dit_combo.py "$out" --tiles --capture
for order in lpz zpl pzl lzp zlp plz FM; do
    python3 -B tools/bench_dit_sustained.py "$out/fresh/$order" --order "$order" --interval 500
    python3 -B tools/analyze_dit_sustained.py "$out/fresh/$order" --json-out "$out/fresh/$order/summary.json"
done
python3 -B tools/bench_dit_combo.py "$out" --tiles --json-out "$out/trial.json"
python3 -B tools/bench_dit_combo.py "$out/repeat" --tiles --capture
python3 -B tools/analyze_dit_pipeline.py --combo --metallib "$out/repeat/matched/steps.log"
```

## Experiment 39 · Exact Strassen gate and up projections

[Experiment 38](#experiment-38--int8-mlp-tile-order) changed tile traversal without changing the number of products. Can one level of Strassen multiplication save time in the largest INT8 projection while preserving every integer dot product?

**Keep the original fused projection.** The seven products saved 7.81–11.60% of raw multiplication time across six inputs. Recombination consumed those savings even when we omitted preparation and carry repair. With exact corrections, the trial took 1.98–2.25× as long per sampled gate and added 8.206 s through PNG on average. Both prompts retained byte-identical output.

### Seven half-size products

The paired projection multiplies an 8,664 × 4,096 activation matrix by the transpose of a 24,576 × 4,096 weight matrix. Splitting each axis in half replaces eight products with seven. Across all 256 image blocks, that reduces the logical gate/up work from 446.54 to 390.72 trillion operations, counting a multiply and an add separately. Gate/up contributes 6/13 of the four INT8 projections, so this removes 5.77% of their original arithmetic before transforms and corrections.

The benchmark keeps the 64-channel gate/up panels, per-row scales, BF16 rounding, prefix and all other operators. For each image block it prepares both operands, computes seven INT8 products with INT32 accumulators, repairs the sums, then combines the products directly into the SwiGLU epilogue. Each group uses four SIMD groups for a 64 × 128 tile. A half-plane ends with 44 live rows.

A sum or difference of two signed bytes needs nine bits. For transformed operands `A = a + 256u` and `B = b + 256v`, the lowercase letters a and b denote signed low bytes and u and v are signed carries. The kernel computes

```text
A Bᵀ = a bᵀ + 256 (u Bᵀ + a vᵀ)
```

Using the full transformed B in the first correction includes the double carry once. Each row stores signed one-based indices for nonzero carries, with space for all 2,048 entries. The seven INT32 product planes occupy 1.388 GiB. The transformed bytes, transposes, indices and counts bring reusable scratch to 2.498 GiB. There is no persistent weight transform.

### Matched projections

On Apple M5 Max with macOS 26.7.3, we replayed the second denoising step at blocks 0, 16 and 31 for Tokyo and Kyoto. Each input had a warm-up followed by four pairs in AB, BA, BA, AB order. A uses the original fused gate. B includes both transforms, the seven products, both corrections and the epilogue. Each pair checks all 212,926,464 INT32 dots against a dense product and all 106,463,232 BF16 outputs against A outside the timers. The corrected gate output continues through the sampler.

The table gives four-run medians in milliseconds. Dense and Seven both write raw INT32 products. Partial times Seven and recombination in one submission with the operands already prepared. It omits carry repair and discards the result. It is a cost diagnostic. Only Fused and Full time complete, valid projections.

| Fixture | Block | Fused | Full | Dense | Seven | Partial | Full / fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokyo | 0 | 25.62 | 53.04 | 25.21 | 23.24 | 28.48 | 2.07× |
| Tokyo | 16 | 26.38 | 53.41 | 25.31 | 22.64 | 27.67 | 2.02× |
| Tokyo | 31 | 26.59 | 52.77 | 27.00 | 23.87 | 28.93 | 1.98× |
| Kyoto | 0 | 28.56 | 64.26 | 31.54 | 28.32 | 36.71 | 2.25× |
| Kyoto | 16 | 24.63 | 52.40 | 24.99 | 22.51 | 27.87 | 2.13× |
| Kyoto | 31 | 25.47 | 51.89 | 25.47 | 23.47 | 28.04 | 2.04× |

Seven beat Dense in 24/24 samples and saved 7.81–11.60% across the six block medians. Partial beat Fused in 4/24 samples and lost on all six medians. Full lost all 24 pairs. The raw product savings alone cannot cover the extra writes and recombination in this implementation. Each four-element set of outputs, one per quadrant, reads 4 + 2 + 2 + 4 product values. Together with the seven stores, this gives 19 × 4,332 × 12,288 × 4 bytes per gate and 1.036 TB per image before repairs. Caches can change physical traffic.

The following stage timers synchronize individually. Their medians need not sum to Full. Carry percentages use only the five transformed planes per operand that can overflow.

| Fixture | Block | Prepare (ms) | Fix X (ms) | Fix W (ms) | Combine (ms) | X carries | W carries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokyo | 0 | 9.79 | 6.58 | 9.65 | 4.96 | 0.522% | 0.775% |
| Tokyo | 16 | 10.09 | 6.57 | 9.31 | 4.90 | 0.597% | 0.766% |
| Tokyo | 31 | 11.06 | 5.20 | 9.51 | 5.09 | 0.459% | 0.761% |
| Kyoto | 0 | 11.41 | 10.12 | 14.35 | 5.98 | 0.515% | 0.775% |
| Kyoto | 16 | 9.73 | 6.46 | 9.20 | 4.98 | 0.585% | 0.766% |
| Kyoto | 31 | 9.78 | 4.22 | 9.42 | 5.17 | 0.391% | 0.761% |

Each activation carry affects 12,288 columns and each weight carry affects 4,332 rows. Even at these low rates, that is 6.28–7.43 billion signed correction terms per sampled gate. Kyoto block 0 varied the most, with individual Full times of 50.15–84.36 ms.

### Fresh launches

E and Z use the same precompiled benchmark binary. E calls the original fused gate for all 256 image blocks and Z replaces all 256. Each process generates Tokyo seed 42 at 1824×1216 with eight steps, W8A8 weights, BF16 attention, wide down, native VAE mid attention and all five MPS upsampling stages. There is no warm-up or replay. File caches remain available.

We ran EZZE then ZEEZ so each arm occupied each position once across the two sequences. The four pairs are adjacent within those orders. PNG measures launch through the saved-file message. Exit includes teardown. Active frequency and estimated active cycles use 500 ms system-wide macmon samples clipped to the DiT interval.

| Order · position | Case | Setup (s) | DiT (s) | VAE (s) | PNG (s) | Exit (s) | DiT MHz | Estimated DiT cycles (billions) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EZZE · 1 | E | 1.457 | 39.446 | 3.416 | 44.857 | 44.899 | 633 | 24.69 |
| EZZE · 2 | Z | 1.062 | 41.017 | 3.771 | 46.186 | 46.225 | 735 | 30.03 |
| EZZE · 3 | Z | 0.991 | 38.223 | 3.158 | 42.686 | 42.718 | 794 | 30.21 |
| EZZE · 4 | E | 0.876 | 28.062 | 3.066 | 32.299 | 32.337 | 855 | 23.86 |
| ZEEZ · 1 | Z | 0.886 | 35.744 | 3.228 | 40.269 | 40.306 | 859 | 30.56 |
| ZEEZ · 2 | E | 1.032 | 26.048 | 2.820 | 30.224 | 30.262 | 926 | 24.04 |
| ZEEZ · 3 | E | 0.878 | 26.004 | 3.239 | 30.413 | 30.450 | 927 | 24.00 |
| ZEEZ · 4 | Z | 0.919 | 36.902 | 3.331 | 41.479 | 41.512 | 825 | 30.31 |
| FM · 1 | F | 0.860 | 26.402 | 2.837 | 31.031 | 31.067 | 903 | 23.69 |
| FM · 2 | M | 0.861 | 24.763 | 2.808 | 29.066 | 29.102 | 962 | 23.68 |

The final two launches check the production executable with Metal source (F) and the precompiled library (M) separately. The four adjacent E/Z comparisons give these results.

| Metric | E mean | Z mean | Mean Z − E | Median paired Z − E | Z wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| PNG (s) | 34.449 | 42.655 | +8.206 | +10.216 | 0/4 |
| DiT (s) | 29.890 | 37.971 | +8.081 | +9.928 | 0/4 |
| Setup (s) | 1.061 | 0.965 | -0.096 | -0.053 | 2/4 |
| Estimated DiT cycles (billions) | 24.147 | 30.276 | +6.129 | +6.330 | 0/4 |

Z averaged 23.82% longer through PNG. Active GPU frequency varied from 633 to 927 MHz. The first control ran at 633 MHz, compared with 735 MHz for its trial. The PNG gap in that pair was 1.329 s. Estimated DiT active cycles increased 21.6–27.1% across the four pairs. These are estimates from system-wide activity, so other GPU users and frequency transitions can affect them.

### Ten-second budget

The fastest control reached PNG in 29.066 s, including 24.763 s in DiT. Holding the other stages fixed leaves 5.697 s for DiT, or 22.25 ms per image block. Even the entire 5.77% arithmetic reduction across the four projections would fall far short of the required 4.35× DiT throughput. A future seven-product implementation would need to address intermediate storage as well as carry repair.

### Verification and reproduction

All 11 Tokyo images and both Kyoto images in the measured set matched their reference PNGs byte for byte. The full Kyoto run used 157 prefix tokens and replaced all 256 image gates under Metal API Validation. The independent CPU test covers signed extrema, zero, full carry lists, simultaneous carries and partial tiles. The two prompt replays check the dense dots and BF16 results on real layers. The full image launches check gate coverage and final PNGs.

All three Metal suites, the tile traversal test and 57 offline tests passed. A clean build reproduced both production executables, the production Metal source and library, and the experiment 38 binary from `d8ccca1` byte for byte. The updated analyzer reproduced all 37 saved summaries for experiments 34–38, covering 114 launches. The three launch orders passed timing and telemetry checks on the first attempt.

Use Bash, Python 3.11 or newer, macmon, the macOS 26 SDK and the prepared Tokyo and Kyoto fixtures. If a timing or telemetry check fails, keep that trace separately and repeat the entire order once.

```bash
set -euo pipefail
unset MTL_DEBUG_LAYER
make -j4 build/bench_dit_strassen build/qwen_image_native build/qwen_image_native_metallib build/test_dit_tiles
./build/test_dit_tiles
python3 -B -m unittest discover -s tools -p 'test_*.py'
MTL_DEBUG_LAYER=1 ./build/bench_dit_strassen --self-test
MTL_DEBUG_LAYER=1 make test-metal
out=$(mktemp -d build/dit-strassen.XXXXXX)
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused)
for scene in tokyo kyoto; do
    fixture=build/tokyo-1824
    if test "$scene" = kyoto; then fixture=build/kyoto-fox-wagasa-semi-realistic; fi
    stem=$out/replay-$scene
    ./build/bench_dit_strassen "${args[@]}" --ref-dir "$fixture" --strassen-experiment replay \
        --out-png "$stem.png" --json-out "$stem.json" > "$stem.log" 2>&1
    python3 -B tools/analyze_dit_strassen.py "$scene" "$stem.log" --json-out "$out/$scene-summary.json"
done
stem=$out/validation-kyoto
MTL_DEBUG_LAYER=1 ./build/bench_dit_strassen "${args[@]}" --strassen-experiment full \
    --ref-dir build/kyoto-fox-wagasa-semi-realistic --out-png "$stem.png" --json-out "$stem.json" > "$stem.log" 2>&1
grep -Fx '[strassen] mode=full image_gates=256 replaced=256' "$stem.log"
grep -F 'Metal API Validation Enabled' "$stem.log"
cmp "$stem.png" build/kyoto-fox-wagasa-semi-realistic.png
for order in EZZE ZEEZ FM; do
    dir=$out/fresh/$order
    python3 -B tools/bench_dit_sustained.py "$dir" --order "$order" --interval 500
    python3 -B tools/analyze_dit_sustained.py "$dir" --json-out "$dir/summary.json"
done
```

## Experiment 40 · Strassen products in one threadgroup

[Experiment 39](#experiment-39--exact-strassen-gate-and-up-projections) wrote seven INT32 product planes and read them back for recombination. Can we remove those buffers and keep the exact same gate, up and SwiGLU results?

**Keep the original fused gate.** Reusing a product tile saved 55.6% of the explicit Strassen scratch. With exact carry repair, both local versions lost all 24 matched gate comparisons against the original and also increased mean PNG time over the previous Strassen implementation.

### Local accumulation

All four cases use the same precompiled benchmark executable, 1824×1216, eight steps, W8A8 weights, token-major BF16 attention and the fused prefix. The only change to generation is how the image gate/up projection runs. The benchmark checks that each launch visits all 32 blocks in each of the eight steps.

| Case | Mode | Computation | Product tile | Threads | Explicit product scratch per group |
| --- | --- | --- | --- | ---: | ---: |
| E | `base` | Original paired gate | 64 × 128 | 128 | 32 KiB |
| Z | `full` | Seven planes with separate repair and combination | 64 × 128 | 128 | 32 KiB |
| x | `local32` | One group owns all four quadrants of the tile | 32 × 128 | 128 | 16 KiB |
| y | `local64` | Same schedule with twice as many rows and threads | 64 × 128 | 256 | 32 KiB |

Both local kernels reuse one threadgroup tile for all seven products, using the same transformed bytes and sparse carry lists as Z. In the usual one-based Strassen numbering, P3 and P5 finish the upper right quadrant, then P2 and P4 finish the lower left. P1 contributes to both remaining diagonal sums. P6 finishes the lower right and P7 the upper left. Each lane processes four rows with four gate/up pairs per row. The last half-plane tile has 12 live rows for x and 44 for y.

For each product, the group corrects weight carries by column within the shared tile. Lanes apply activation carries as they read the tile by row. Both corrections use the same integer identity as in experiment 39. There are 19 explicit threadgroup barriers in the seven-product kernel, including five after weight correction. A completed pair goes through the original activation-first rescaling, SwiGLU and BF16 rounding.

Both local paths avoid allocating 7 × 4,332 × 12,288 × 4 bytes for product planes. Explicit reusable Strassen buffers fall from 2.498 GiB to 1.110 GiB. This also removes the seven product stores and twelve corresponding reads per set of four quadrant outputs, or 1.036 TB of logical accesses per image. These counts exclude repairs and compiler-managed storage. They do not measure physical memory traffic or peak process memory.

### Replays on identical inputs

The Apple M5 Max ran macOS 26.7.3. We sampled blocks 0, 16 and 31 of the second step for Tokyo seed 42 and Kyoto. At each input both local kernels first checked all 212,926,464 INT32 results against a dense matrix product and all 106,463,232 BF16 values against E. After warm-up, four timed rounds used the orders EZyx, ZxyE, xyEZ and yExZ. Each case occupied every position once and each ordered pair of adjacent cases occurred once. Each timed output started with a byte fill of 0xff and was compared with E after synchronization. The fill and checks were outside the timing interval. A checked local64 result advanced the sampler in the replay.

A separate diagnostic used the same transformed low bytes without operand preparation or carry correction in the timed region. It rotated Z, x and y through all three positions. Every local diagnostic result matched Z with corrections disabled. These outputs were discarded.

For each input the table reports the median of four complete timings or three diagnostic timings in milliseconds. Low marks the diagnostic. The full and low-byte measurements ran separately.

| Fixture · block | E | Z | x | y | Low Z | Low x | Low y |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokyo · 0 | 32.96 | 77.37 | 100.60 | 99.36 | 32.95 | 29.87 | 31.67 |
| Tokyo · 16 | 34.02 | 71.81 | 101.30 | 101.91 | 36.65 | 35.35 | 34.40 |
| Tokyo · 31 | 28.06 | 58.79 | 82.21 | 78.90 | 33.19 | 30.79 | 31.08 |
| Kyoto · 0 | 26.34 | 57.23 | 81.81 | 81.51 | 27.41 | 25.93 | 24.56 |
| Kyoto · 16 | 26.67 | 61.39 | 86.15 | 82.51 | 28.53 | 25.63 | 25.94 |
| Kyoto · 31 | 34.83 | 84.47 | 91.00 | 114.58 | 28.45 | 26.53 | 25.61 |

Relative to Z, x and y reduced diagnostic time by 7.00% and 7.70%, respectively, taking the median of the six per-input percentage changes. All six input medians improved for both sizes. In the complete gate the direction reversed on every input. The median increase over Z was 40.07% for x and 35.02% for y. In the 24 individual rounds, x beat Z once and y never did. Neither beat E.

The low-byte diagnostics for x and y were only 2.73% and 3.31% faster than the complete E gate by the same median measure. That comparison gives an indication of the time left for preparation and repair. It does not establish a speedup for a valid image. Preparation is identical across all three Strassen paths. The complete measurements include the cost of doing sparse repairs while the same group holds several live sums. This experiment cannot separate the costs of those gathers, synchronization and register pressure.

### Fresh launches

All four modes generated Tokyo seed 42 in new processes with no warm-up. File caches could persist. Each row is one complete sequence. Cells give seconds from launch until the program reported the saved PNG, with the columns in a fixed order for comparison.

| Order | E (s) | Z (s) | x (s) | y (s) |
| --- | ---: | ---: | ---: | ---: |
| EZyx | 36.525 | 48.010 | 55.856 | 56.049 |
| ZxEy | 34.077 | 42.579 | 53.576 | 49.848 |
| xyZE | 36.245 | 52.321 | 62.078 | 58.457 |
| yExZ | 56.345 | 53.817 | 66.494 | 53.831 |

These are arithmetic means of four launches per case. Exit includes teardown. The frequency and cycle estimates use system-wide macmon samples at 500 ms clipped to the DiT interval.

| Case | Setup (s) | DiT (s) | VAE (s) | PNG (s) | Exit (s) | DiT MHz | Estimated DiT cycles (billions) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E | 3.391 | 33.131 | 3.835 | 40.798 | 40.843 | 799 | 26.275 |
| Z | 1.206 | 43.874 | 3.694 | 49.182 | 49.227 | 764 | 33.232 |
| x | 1.655 | 54.031 | 3.424 | 59.501 | 59.540 | 729 | 39.193 |
| y | 1.458 | 48.648 | 3.982 | 54.546 | 54.597 | 793 | 38.420 |

For each pair, subtract the control in the same sequence from the trial. The cycle change divides the mean difference by the mean control. Wins count sequences in which the trial saved time through PNG.

| Trial − control | Mean PNG (s) | Median PNG (s) | PNG wins | Mean DiT (s) | DiT cycle change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Z − E | +8.384 | +9.994 | 1/4 | +10.743 | +26.48% |
| x − E | +18.703 | +19.415 | 0/4 | +20.899 | +49.16% |
| y − E | +13.748 | +17.647 | 1/4 | +15.517 | +46.22% |
| x − Z | +10.319 | +10.377 | 0/4 | +10.156 | +17.94% |
| y − Z | +5.364 | +6.702 | 0/4 | +4.774 | +15.61% |
| y − x | -4.955 | -3.675 | 3/4 | -5.382 | -1.97% |

The 32-row kernel increased mean PNG time by 20.98% over Z. The 64-row kernel increased it by 10.91%. Their DiT stages alone added 10.156 and 4.774 s, respectively. Mean active GPU frequency during DiT ranged from 683 to 869 MHz across launches. Both kernels increased estimated active cycles relative to Z in all four sequences, by 17.94% and 15.61% on average. System-wide samples can include activity from other processes.

The last E launch spent 10.390 s in setup, compared with 1.526 s for y in that sequence. Here y reached PNG 2.514 s sooner than E despite spending 6.907 s longer in DiT. We retained the entire sequence. Omitting one sequence at a time left mean PNG penalties of 16.326 to 21.554 s for x and 10.927 to 19.169 s for y against E. Against Z the penalties were 9.533 to 11.144 s and 4.473 to 7.148 s.

The first sequence completed in the intended order. We caught two transposed case labels in the pending schedule before the second sequence launched. The remaining sequences used the validated rotations. No out-of-order launches were included or discarded.

### Ten-second budget

The fastest launch in this run was ZxEy position 3 (E) at 34.077 s through PNG, with 29.319 s in DiT. Holding other costs fixed leaves 5.242 s for DiT. That would require 5.59× the measured DiT throughput. One level of Strassen on gate/up removes at most 5.77% of the four projections’ multiplication work before accounting for overhead.

### Verification and reproduction

All 17 Tokyo and three Kyoto outputs in the measured set matched the reference PNGs byte for byte. The two Kyoto validation launches used 157 prefix tokens and replaced all 256 image gates under Metal API Validation. A CPU reference test checked both kernels with positive and negative extremes, full carry lists, simultaneous carries, zeros and partial tiles. All three Metal suites, the tile traversal test and 61 offline tests passed.

The production executables, Metal source and compiled library all matched the clean build of `8b4e526` byte for byte. The updated analyzer reproduced the two experiment 39 replay summaries and 40 fresh-process reports from experiments 34–39 covering 124 launches.

Use Bash, Python 3.11 or newer, macmon, the macOS 26 SDK and the prepared Tokyo and Kyoto fixtures. The launch orders below are derived from the replay rotations. The final analyzer checks coverage, order, binary identity, telemetry and PNG hashes across the four sequences.

```bash
set -euo pipefail
unset MTL_DEBUG_LAYER
make -j4 build/bench_dit_strassen build/qwen_image_native build/qwen_image_native_metallib build/test_dit_tiles
./build/test_dit_tiles
python3 -B -m unittest discover -s tools -p 'test_*.py'
MTL_DEBUG_LAYER=1 ./build/bench_dit_strassen --self-test
MTL_DEBUG_LAYER=1 make test-metal
out=$(mktemp -d build/dit-strassen-local.XXXXXX)
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused)
for scene in tokyo kyoto; do
    fixture=build/tokyo-1824
    if test "$scene" = kyoto; then fixture=build/kyoto-fox-wagasa-semi-realistic; fi
    stem=$out/replay-$scene
    ./build/bench_dit_strassen "${args[@]}" --ref-dir "$fixture" --strassen-experiment local-replay \
        --out-png "$stem.png" --json-out "$stem.json" > "$stem.log" 2>&1
    python3 -B tools/analyze_dit_strassen.py "$scene" "$stem.log" --local --json-out "$out/$scene-summary.json"
done
for mode in local32 local64; do
    stem=$out/validation-$mode
    MTL_DEBUG_LAYER=1 ./build/bench_dit_strassen "${args[@]}" --strassen-experiment "$mode" \
        --ref-dir build/kyoto-fox-wagasa-semi-realistic --out-png "$stem.png" --json-out "$stem.json" > "$stem.log" 2>&1
    grep -Fx "[strassen] mode=$mode image_gates=256 replaced=256" "$stem.log"
    grep -F 'Metal API Validation Enabled' "$stem.log"
    grep -F 'Kernel library=metallib,' "$stem.log"
    cmp "$stem.png" build/kyoto-fox-wagasa-semi-realistic.png
done
orders=$(PYTHONPATH=tools python3 -B -c 'from analyze_dit_strassen import ORDERS; print(*ORDERS)')
for order in $orders; do
    dir=$out/fresh/$order
    python3 -B tools/bench_dit_sustained.py "$dir" --order "$order" --interval 500
    python3 -B tools/analyze_dit_sustained.py "$dir" --json-out "$dir/summary.json"
done
python3 -B tools/analyze_dit_strassen.py launches "$out/fresh" --json-out "$out/launches.json"
```

## Experiment 41 · Exact zero skipping in INT8 projections

**Keep the dense INT8 path.** Neither prompt produced a skippable 512-channel segment in the MLP down projection. Even at 16 channels we found no empty segments across any of the four image projections. With unmodified inputs the skip kernel took 2.36% longer in the median matched comparison and won 11 of 24 replay pairs.

### How much work can actually be skipped?

[Experiment 14](#experiment-14--exact-int8-deltas) looked for unchanged codes across steps and positions. Here we test whether a current INT8 activation or weight equals zero. The scan covers the four image projections in all 32 blocks of each of eight steps. The counts exclude the text prefix, attention itself and VAE. Both fixtures use 8,664 image tokens at 1824×1216 on the Apple M5 Max with macOS 26.7.3.

For a product with dimensions M × K and N × K, the dense cost is M × N × K multiply-adds (MACs). For each reduction channel, multiply the number of nonzero activation rows by the number of nonzero weight rows. Sum these products and subtract from the dense count. This counts a product with two zero operands only once.

For a tiled projection, a reduction segment can be omitted when all its activation rows or all its weight rows in the tile are zero. Count a participating tile at its live height, including the final 24 rows. The row tile is 64. The output tile is 64 for attention output and 128 for the other three projections, including the adjacent 64 + 64 gate/up panels. For a reduction segment of length G, multiply the total participating heights on the two sides by each other and by G. We test aligned segments of 1, 16, 128 and 512 channels. The one-channel case measures potential coverage at the current row and column tile sizes. The live kernel uses 512.

Metal counts nonzero codes per channel and row tile. The host checks the first, last and a rotating channel position per tile, checks all reported empty 512-channel segments and reuses static weight statistics across the eight steps. Scan times include synchronization and host checks, so they are excluded from latency comparisons.

| Projection | Tokyo zero inputs | Kyoto zero inputs | Zero weights | Tokyo zero products | Kyoto zero products |
| --- | ---: | ---: | ---: | ---: | ---: |
| QKV | 1.3253% | 1.3179% | 1.1957% | 2.5051% | 2.4978% |
| Attention output | 1.9455% | 1.9468% | 1.3209% | 3.2407% | 3.2420% |
| MLP gate/up | 1.2258% | 1.2274% | 1.1962% | 2.4073% | 2.4089% |
| MLP down | 1.4719% | 1.4578% | 1.2795% | 2.7326% | 2.7187% |
| All | 1.4854% | 1.4776% | 1.2249% | 2.5691% | 2.5650% |

Totals weight each code or MAC by its number of uses, including eight uses of each weight matrix. Each image has 483,750,756,483,072 dense MACs in these projections. Only attention output has any skippable single-channel tile work. This amounts to 747,405,312 MACs on Tokyo and 840,859,648 on Kyoto, or 0.000155% and 0.000174% of the four-projection totals. Neither fixture has a single skippable segment at G = 16, 128 or 512.

### Controlled MLP down replays

The down projection has the longest reduction. It uses 24 segments of 512 channels. For each 64 × 128 tile, a Metal kernel intersects a 24-bit activation mask with a weight mask. Each bit indicates at least one nonzero code in the corresponding operand segment. A zero prefix permits one shorter tensor operation over the remaining suffix. With holes, the kernel accumulates live 512-channel products in INT32. An empty intersection goes straight to the residual with a zero product. All paths scale the integer dot by the activation scale, then the weight scale, before the original gated BF16 residual.

The live trial scans weights once for each of 32 blocks and activations on every one of 256 calls. It retains all activation masks for a coverage check after the final DiT timer. This check is included in process latency. The masks and temporary flags occupy 156,416 bytes. The unmodified image path does not allocate them.

The replay samples blocks 0, 16 and 31 at step 2 for Tokyo seed 42 and Kyoto. It artificially clears the same segments on every activation row, holding scales, weights, gate and initial residual fixed. Only the original projection on unmodified input advances the sampler. For each pattern we warmed up both the dense (A) and skip (B) paths once, then timed four pairs in AB, BA, BA, AB order. Block 16 reversed each pair. Both arms use identical input. The synchronized timings include activation mask preparation for the candidate. Static weight masks are already available after warm-up. Pattern preparation, residual copies and output checks are outside the timers.

Each input contributes one median time per arm over four pairs. Each percentage is the median of six relative changes computed on those input medians. The timing columns report the separate medians across inputs. Wins count individual timed pairs. The mask is a hexadecimal bitset of cleared segments with the low bit denoting the first 512 channels.

| Pattern | Segments cleared | Mask | Dense ms | Skip ms | Change | Skip wins |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Unchanged | 0 | `000000` | 15.771 | 16.305 | +2.36% | 11/24 |
| Prefix | 1 | `000001` | 14.553 | 14.217 | -2.01% | 17/24 |
| Prefix | 3 | `000007` | 15.009 | 13.626 | -9.03% | 24/24 |
| Prefix | 6 | `00003f` | 14.520 | 11.674 | -19.80% | 24/24 |
| Prefix | 12 | `000fff` | 13.762 | 7.897 | -42.18% | 24/24 |
| Prefix | 18 | `03ffff` | 13.624 | 4.881 | -64.69% | 24/24 |
| Prefix | 21 | `1fffff` | 13.306 | 3.289 | -75.72% | 24/24 |
| Scattered | 12 | `555555` | 13.099 | 13.590 | +3.78% | 3/24 |
| Scattered | 18 | `777777` | 12.897 | 7.311 | -44.04% | 24/24 |
| Scattered | 21 | `7f7f7f` | 12.857 | 4.398 | -65.58% | 24/24 |
| Prefix | 24 | `ffffff` | 12.843 | 1.728 | -86.57% | 24/24 |

With a single empty leading segment, skipping won 17 of 24 pairs. With three leading segments empty (12.5% of K), it won all 24. Clearing half of K cut time by 42.18% when contiguous at the front but added 3.78% when alternating. The first case needs one tensor operation and the second needs twelve with synchronization and accumulation. The scattered pattern won all 24 pairs at 75% empty. These are sampled patterns on modified operands. Neither fixture naturally skipped any of the 24 segments in MLP down.

### Fresh Tokyo launches

Both cases use the same precompiled benchmark executable. Case `_` runs the production wide down projection. Case `g` enables the mask scan and conditional reduction. We launched two groups in orders `_gg_` and `g__g`, each image in a new process with no model warm-up or file cache reset. Both keep the latency trial, fused QKV and paired gate/up, W8A8, token-major BF16 attention, 1824×1216 and eight steps. The PNG timer ends at the saved-file message. Exit includes process teardown. All deltas are skip minus dense in seconds.

| Order | Dense PNG s | Skip PNG s | PNG Δ s | Dense DiT s | Skip DiT s | DiT Δ s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `_g` | 32.286 | 37.783 | +5.497 | 27.663 | 33.039 | +5.376 |
| `g_` | 34.083 | 35.764 | +1.681 | 29.792 | 31.209 | +1.417 |
| `g_` | 31.435 | 32.237 | +0.802 | 27.138 | 28.034 | +0.896 |
| `_g` | 34.063 | 41.883 | +7.820 | 29.438 | 35.733 | +6.295 |
| Mean | 32.967 | 36.917 | +3.950 | 28.508 | 32.004 | +3.496 |

The skip path took longer through PNG in all four pairs. Mean PNG time increased by 3.950 s and the median paired increase was 3.589 s. Mean DiT time increased by 3.496 s. Every live mask count agreed with the independent scan, with zero MACs saved.

| Case | Setup s | VAE s | Exit s | DiT MHz | DiT active | DiT Mcycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.908 | 3.241 | 33.005 | 831.5 | 99.44% | 23,538.6 |
| Skip | 1.127 | 3.385 | 36.960 | 747.2 | 99.30% | 23,559.0 |

macmon 0.12.2 sampled every 500 ms on AC power. Mcycles estimate the integral of GPU frequency times active fraction over the DiT interval. The mean changed by +0.09%. Frequency varied between launches. These four pairs cannot isolate the latency of the mask scan alone.

At the dense mean, work outside DiT including startup and PNG took 4.459 s. Holding that time fixed leaves 5.541 s for DiT under a 10 s budget, requiring a 5.14× speedup over 28.508 s. Even if all that DiT time were available for the four dense projections, they would need to sustain 174.6 TOPS, counting a multiply and an add as two operations. Attention and the remaining DiT work also need time.

### Validation and reproduction

The first replay stopped on a BF16 difference during warm-up. An added 536 × 4,096 test exercised the production wide path and reproduced the failure with the initial shader. Disabling floating-point reassociation and explicitly applying the activation scale first passed that test. We rebuilt and restarted the measurements. A separate 207 × 384 test checks the masks and coverage counts, all 79,488 integer dot products against the CPU and the BF16 residual against the dense Metal path. These tests cover empty, alternating, fully populated and partial tiles, including 15- and 24-row tails.

Each of the 264 timed replay pairs matched in all 35,487,744 BF16 residual values. The four scans and replays, eight fresh Tokyo launches and one Kyoto skip launch under Metal API Validation all reproduced their corresponding PNGs byte for byte. The production executables, Metal source and compiled library matched a clean build of `8058802` byte for byte. All three Metal suites, the tile tests and 67 offline tests passed. The updated analyzer reproduced four Strassen replay summaries and 44 process reports covering 140 launches from experiments 34–40.

Use Bash, Python 3.11 or newer, macmon, the macOS 26 SDK and the prepared Tokyo and Kyoto fixtures. The final analysis compares the live count with the independent Tokyo scan and checks that both groups used a single binary.

```bash
set -euo pipefail
unset MTL_DEBUG_LAYER
make -j4 build/bench_dit_zero build/qwen_image_native build/qwen_image_native_metallib build/test_dit_tiles
./build/test_dit_tiles
python3 -B -m unittest discover -s tools -p 'test_*.py'
MTL_DEBUG_LAYER=1 ./build/bench_dit_zero --self-test
MTL_DEBUG_LAYER=1 make test-metal
out=$(mktemp -d build/dit-zero.XXXXXX)
args=(--mode generate --width 1824 --height 1216 --steps 8 --metal-latency-trial --dit-fused)
for scene in tokyo kyoto; do
    fixture=build/tokyo-1824
    if test "$scene" = kyoto; then fixture=build/kyoto-fox-wagasa-semi-realistic; fi
    for mode in scan replay; do
        stem=$out/$mode-$scene
        ./build/bench_dit_zero "${args[@]}" --ref-dir "$fixture" --zero-experiment "$mode" \
            --out-png "$stem.png" --json-out "$stem.json" > "$stem.log" 2>&1
        python3 -B tools/analyze_dit_zero.py "$scene" "$stem.log" --json-out "$stem-summary.json"
    done
done
stem=$out/validation-skip
MTL_DEBUG_LAYER=1 ./build/bench_dit_zero "${args[@]}" --zero-experiment skip \
    --ref-dir build/kyoto-fox-wagasa-semi-realistic --out-png "$stem.png" --json-out "$stem.json" > "$stem.log" 2>&1
grep -Fx '[zero] mode=skip visits=1024 down=256 macs=0' "$stem.log"
grep -F 'Metal API Validation Enabled' "$stem.log"
grep -F 'Kernel library=metallib,' "$stem.log"
cmp "$stem.png" build/kyoto-fox-wagasa-semi-realistic.png
for order in _gg_ g__g; do
    dir=$out/fresh/$order
    python3 -B tools/bench_dit_sustained.py "$dir" --order "$order" --interval 500
    python3 -B tools/analyze_dit_sustained.py "$dir" --json-out "$dir/summary.json"
done
python3 -B tools/analyze_dit_zero.py tokyo "$out/scan-tokyo.log" --fresh "$out/fresh" --json-out "$out/launches.json"
```
