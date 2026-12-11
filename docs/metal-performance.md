# Metal image-generation experiments

This is the experiment register for the eight-step Qwen-Image-2.1-Turbo CLI. For single-image latency, time a fresh process from launch through PNG output. Use 1824×1216, the Tokyo prompt, seed 42, the W8A8 checkpoints, BF16 attention, and `--vae-mps-stage all --dit-wide-down` as the control. Interleave runs on the same GPU, record its model, compare outputs and report process and DiT times separately. Record operator profiles in separate runs.

At commit `124df27`, the M5 Max control averaged 31.22 s in five fresh processes. The second DiT step had 8,664 image tokens and 62 prefix tokens. The comparable M4 baseline is open. Earlier trials cover MPSGraph VAE convolutions, projection tiles, MPSGraph query/head splitting, deferred command-buffer waits and paired gate/up. [Earlier measurements](../README.md#dit-operator-and-command-buffer-experiments)

| ID | Candidate and status | Next comparison |
| --- | --- | --- |
| 1 | Full-sequence DiT attention · measured, retain MPSGraph token-major | Compare MPSGraph's token-major output with head-major output consumed directly by ConvRot. Then compare a multi-query Metal kernel that streams K/V tiles with the full-length MPSGraph operator. Check attention output, quantization, and complete generation. |
| 2 | VAE bottleneck attention · open | Replay the identical denoised latent. Measure attention separately within the 1.39 s mid stage and test a fused operator against the current 143 MiB BF16 score matrix. Check decode time, peak allocation, and RGBA differences. |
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

The custom kernel added 15.40 s per image on average. Against the control PNG, full-resolution RGB PSNR was 28.09 dB and mean absolute RGB error was 2.41 levels on a 0–255 scale. Alpha PSNR was 71.89 dB. Each setting reproduced its own PNG exactly. The generation default remains the full-length MPSGraph path with token-major output. Experiment 2, the VAE mid-stage attention replay, is next in the register.
