# Metal image-generation experiments

This is the experiment register for the eight-step Qwen-Image-2.1-Turbo CLI. For single-image latency, time a fresh process from launch through PNG output. Use 1824×1216, the Tokyo prompt, seed 42, the W8A8 checkpoints, BF16 attention, and `--vae-mps-stage all --dit-wide-down` as the control. Interleave runs on the same GPU, record its model, compare outputs and report process and DiT times separately. Record operator profiles in separate runs.

At commit `124df27`, the M5 Max control averaged 31.22 s in five fresh processes. The second DiT step had 8,664 image tokens and 62 prefix tokens. The comparable M4 baseline is open. Earlier trials cover MPSGraph VAE convolutions, projection tiles, MPSGraph query/head splitting, deferred command-buffer waits and paired gate/up. [Earlier measurements](../README.md#dit-operator-and-command-buffer-experiments)

| ID | Candidate and status | Next comparison |
| --- | --- | --- |
| 1 | Full-sequence DiT attention · in progress | Compare MPSGraph's token-major output with head-major output consumed directly by ConvRot. Then compare a multi-query Metal kernel that streams K/V tiles with the full-length MPSGraph operator. Check attention output, quantization, and complete generation. |
| 2 | VAE bottleneck attention · open | Replay the identical denoised latent. Measure attention separately within the 1.39 s mid stage and test a fused operator against the current 143 MiB BF16 score matrix. Check decode time, peak allocation, and RGBA differences. |
| 3 | SwiGLU to MLP down · open | Reduce intermediate BF16 writes and reads between SwiGLU and ConvRot/INT8 quantization. Preserve row scales and BF16 rounding. Compare the entire MLP on identical inputs before testing generation. |
| 4 | Mixed INT4/INT8 · existing code, target benchmark open | At 1824×1216, keep BF16 attention fixed and change one MLP projection mask at a time. Compare process time, allocation, and quality across seeds against W8A8. The earlier full-INT4 Metal generation was at 768×768. |
| 5 | Startup and repeat generation · open | Measure a precompiled Metal library on the first image. Separately measure model and graph reuse for the second and subsequent images, including resident memory. |
| 6 | ANE projections with GPU attention · open | Time one real DiT block sharing IOSurface buffers across ANE and GPU, including layout conversion, synchronization and load costs. Compare against the all-GPU block before implementing the full model. |

The ANE reference reports 39 s on an M4 mini at 1088×720 with a 4-bit model. Match the checkpoint, inputs, resolution, and timing boundary for a direct hardware comparison. [Qwen-Image ANE](https://github.com/AyaSakura-comp/qwen-image-ane#readme) · [maderix/ANE](https://github.com/maderix/ANE#readme)
