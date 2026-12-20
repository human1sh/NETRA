#include "netra_engine.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    constexpr int N = 1000;
    constexpr double res = 30.0;
    std::vector<float> elev(static_cast<std::size_t>(N) * N, 0.0f);
    std::vector<float> clutter(static_cast<std::size_t>(N) * N, 1.5f);
    std::vector<float> pd(static_cast<std::size_t>(N) * N, 0.0f);

    for (int r = 0; r < N; ++r) {
        const double y = (static_cast<double>(r) / N) * 2.0 - 1.0;
        for (int c = 0; c < N; ++c) {
            const double x = (static_cast<double>(c) / N) * 2.0 - 1.0;
            const double ridge = 1400.0 * std::exp(-((x - 0.1) * (x - 0.1) / 0.08 + y * y / 0.35));
            elev[static_cast<std::size_t>(r) * N + c] = static_cast<float>(3200.0 + ridge);
        }
    }

    netra::RadarConfig rcfg;
    // Warmup
    netra::evaluate_radar_site_cpp(elev.data(), clutter.data(), N, N, N / 2, N / 2, res, rcfg, pd.data());

    constexpr int REPS = 5;
    double best_ms = 1e9;
    double sum_ms = 0.0;
    for (int i = 0; i < REPS; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        netra::evaluate_radar_site_cpp(elev.data(), clutter.data(), N, N, N / 2, N / 2, res, rcfg, pd.data());
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        sum_ms += ms;
        if (ms < best_ms) best_ms = ms;
    }

    std::size_t cov = 0;
    for (float v : pd) {
        if (v >= 0.80f) ++cov;
    }
    const double frac = static_cast<double>(cov) / static_cast<double>(pd.size());
    std::printf(
        "NETRA C++17 1000x1000 (30m) radar bench: mean=%.2f ms, best=%.2f ms, cov@0.80=%.4f\n",
        sum_ms / REPS, best_ms, frac
    );
    return 0;
}
