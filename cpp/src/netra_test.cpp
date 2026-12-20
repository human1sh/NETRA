#include "netra_engine.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    // 1. Flat terrain sanity test: near-sensor high P_d, strictly outside max_range == 0
    constexpr int N = 121;
    constexpr double res = 350.0;  // corner is at ~29.7 km > 24 km max_range
    std::vector<float> flat(static_cast<std::size_t>(N) * N, 1000.0f);
    std::vector<float> clutter(static_cast<std::size_t>(N) * N, 0.5f);
    std::vector<float> pd(static_cast<std::size_t>(N) * N, 0.0f);

    netra::RadarConfig rcfg;
    netra::evaluate_radar_site_cpp(flat.data(), clutter.data(), N, N, N / 2, N / 2, res, rcfg, pd.data());

    const float center_pd = pd[static_cast<std::size_t>(N / 2) * N + N / 2];
    const float corner_pd = pd[0];
    if (center_pd < 0.99f || corner_pd != 0.0f) {
        std::fprintf(stderr, "FAIL flat radar: center=%.4f corner=%.4f\n", center_pd, corner_pd);
        return 1;
    }

    // 2. Ridge occlusion test: tall wall east of sensor must cast shadow behind it
    std::vector<float> ridge = flat;
    for (int r = 0; r < N; ++r) {
        ridge[static_cast<std::size_t>(r) * N + (N / 2 + 8)] = 1600.0f;
    }
    netra::evaluate_radar_site_cpp(ridge.data(), clutter.data(), N, N, N / 2, N / 2, res, rcfg, pd.data());
    const float behind_wall = pd[static_cast<std::size_t>(N / 2) * N + (N / 2 + 18)];
    if (behind_wall > 1.0e-5f) {
        std::fprintf(stderr, "FAIL ridge shadow: behind_wall=%.6f\n", behind_wall);
        return 1;
    }

    // 3. EO-IR weather & range sanity
    netra::EOIRConfig ecfg;
    ecfg.visibility_km = 25.0;
    ecfg.cloud_fog_prob = 0.0;
    netra::evaluate_eoir_site_cpp(flat.data(), N, N, N / 2, N / 2, res, ecfg, pd.data());
    const float eoir_clear = pd[static_cast<std::size_t>(N / 2) * N + (N / 2 + 10)];
    ecfg.cloud_fog_prob = 0.70;
    netra::evaluate_eoir_site_cpp(flat.data(), N, N, N / 2, N / 2, res, ecfg, pd.data());
    const float eoir_fog = pd[static_cast<std::size_t>(N / 2) * N + (N / 2 + 10)];
    if (!(eoir_fog < eoir_clear && eoir_clear > 0.5f)) {
        std::fprintf(stderr, "FAIL eoir weather: clear=%.4f fog=%.4f\n", eoir_clear, eoir_fog);
        return 1;
    }

    // 4. ITU-R P.838 monotonicity
    const double g0 = netra::itu_p838_gamma(9.4, 0.0);
    const double g1 = netra::itu_p838_gamma(9.4, 5.0);
    const double g2 = netra::itu_p838_gamma(9.4, 25.0);
    if (!(g0 == 0.0 && g1 > 0.0 && g2 > g1)) {
        std::fprintf(stderr, "FAIL rain atten monotonicity: %.5f %.5f %.5f\n", g0, g1, g2);
        return 1;
    }

    std::printf("PASS all NETRA C++17 unit tests\n");
    return 0;
}
