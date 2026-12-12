#pragma once

namespace throughput {
inline void block_study(DiT& d, const float* latent, float sigma) {
    if (!d.prefix_cached || d.M_img != 8664)
        throw std::runtime_error("Block study requires the image prompt prefix");
    const bool isolated = experiment == "gates";
    const int m = d.M_img;
    const size_t elements = size_t(m) * dim, bytes = elements * sizeof(uint16_t);
    constexpr size_t panel = 64 * dim;
    constexpr int n = 3*dim;
    Buffer<int8_t> rearranged(size_t(2)*n*dim), codes(elements);
    Buffer<float> scales(m);
    Buffer<uint16_t> original(elements), trial(elements), expected(3*elements);
    const std::vector<Gate> cases = isolated ?
        std::vector<Gate>{Gate::Base, Gate::Square, Gate::Dual, Gate::DualGrouped,
                          Gate::Paired, Gate::PairedGrouped, Gate::Repeat} :
        std::vector<Gate>{Gate::Base, Gate::Square, Gate::PairedGrouped, Gate::Repeat};
    const int count = int(cases.size());
    std::vector<std::array<double,4>> times(count);
    d.compute_modulation(sigma, d.d_mod_target, true, nullptr);
    launch_dit_img_in(latent, d.d_img_in_w, d.d_x, m);
    hipDeviceSynchronize();
    printf("[study] mode=%s step=2 rows=%d prefix=%d blocks=%d repeats=4 cases=%d\n",
           experiment.c_str(), m, d.S_prefix, DiT::NUM_BLOCKS, count);
    for (int i = 0; i < DiT::NUM_BLOCKS; ++i) {
        const auto& b = d.blocks[i];
        // Advance the reference trajectory once. Save the exact pre-GEMM
        // codes of this block outside the isolated gate timing.
        memcpy(original.data, d.d_x, bytes);
        if (isolated) {
            capture_codes = codes.data;
            capture_scales = scales.data;
        }
        gate_calls = 0;
        run_block(d, i, d.d_x);
        hipDeviceSynchronize();
        if (gate_calls != 1) throw std::runtime_error("Missing reference gate projection");
        capture_codes = nullptr;
        capture_scales = nullptr;
        memcpy(expected.data, d.d_swiglu, 3*bytes);
        double packing = 0;
        if (std::any_of(cases.begin(), cases.end(), paired)) {
            auto start = GpuTimer::Clock::now();
            for (int j = 0; j < n/64; ++j) {
                memcpy(rearranged.data + 2*j*panel, b.d_w_gu + j*panel, panel);
                memcpy(rearranged.data + (2*j+1)*panel, b.d_w_gu + (n/64+j)*panel, panel);
            }
            packing = std::chrono::duration<double, std::milli>(GpuTimer::Clock::now()-start).count();
            paired_panel = rearranged.data;
        }
        auto run = [&](int index) {
            if (!isolated) memcpy(trial.data, original.data, bytes);
            memset(d.d_swiglu, 0xff, 3*bytes);
            gate_calls = 0;
            gate = cases[index];
            GpuTimer timer;
            timer.start();
            if (isolated)
                launch_gemm_i8_swiglu(codes.data, scales.data, b.d_w_gu, b.d_s_gu,
                                      d.d_swiglu, m, n, dim);
            else
                run_block(d, i, trial.data);
            double ms = timer.stop_ms();
            gate = Gate::Base;
            if (gate_calls != 1) throw std::runtime_error("Missing replay gate projection");
            try {
                same(d.d_swiglu, expected.data, 3*bytes, "SwiGLU");
                if (!isolated) same(trial.data, d.d_x, bytes, "block residual");
            } catch (const std::runtime_error& e) {
                throw std::runtime_error("Block " + std::to_string(i) + " " +
                                         gate_names[int(cases[index])] + " " + e.what());
            }
            return ms;
        };
        if (i == 0) for (int j = 0; j < count; ++j) run(j);
        // Reverse each rotation on its second pass to balance time drift.
        // Vary the starting case with layer so one kernel cannot always
        // benefit from the data left by the reference execution.
        for (int r = 0; r < 4; ++r) {
            for (int j = 0; j < count; ++j) {
                int index = (i + (r / 2) * (count / 2) + (r % 2 ? count-1-j : j)) % count;
                times[index][r] = run(index);
            }
        }
        paired_panel = nullptr;
        printf("[sample] block=%d reorder=%.4f", i, packing);
        for (int j = 0; j < count; ++j) {
            const auto& t = times[j];
            printf(" %s=%.4f,%.4f,%.4f,%.4f", gate_names[int(cases[j])], t[0], t[1], t[2], t[3]);
        }
        putchar('\n');
    }
    puts("[check] all sampled outputs exact, generation timers include block probes");
}
} // namespace throughput
