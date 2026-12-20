#include "netra_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace netra {
namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double NEG_INF = -1.0e9;

inline double clamp_d(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

struct Octant {
    int dr_u, dc_u, dr_v, dc_v;
};

constexpr std::array<Octant, 8> kOctants = {{
    { 1,  0,  0,  1},
    { 1,  0,  0, -1},
    {-1,  0,  0,  1},
    {-1,  0,  0, -1},
    { 0,  1,  1,  0},
    { 0,  1, -1,  0},
    { 0, -1,  1,  0},
    { 0, -1, -1,  0},
}};

// O(R^2) exact octant radial horizon-slope DP matching Python propagation.py.
void radial_horizon_dp(
    const float* elev,
    int rows,
    int cols,
    int sr,
    int sc,
    double res,
    double max_range_m,
    double mast_h,
    double refraction_k,
    int& r0,
    int& r1,
    int& c0,
    int& c1,
    std::vector<double>& hor_slope
) {
    const int max_r_cells = static_cast<int>(std::ceil(max_range_m / res));
    r0 = std::max(0, sr - max_r_cells);
    r1 = std::min(rows, sr + max_r_cells + 1);
    c0 = std::max(0, sc - max_r_cells);
    c1 = std::min(cols, sc + max_r_cells + 1);
    const int bh = r1 - r0;
    const int bw = c1 - c0;
    const int lsr = sr - r0;
    const int lsc = sc - c0;
    const std::size_t n_box = static_cast<std::size_t>(bh) * static_cast<std::size_t>(bw);

    hor_slope.assign(n_box, NEG_INF);
    std::vector<double> own_slope(n_box, NEG_INF);

    const double z_s = static_cast<double>(elev[static_cast<std::size_t>(sr) * cols + sc]) + mast_h;
    const double inv_2reff = 1.0 / (2.0 * refraction_k * R_EARTH_M);
    const double r_lim = max_range_m + res;
    const double r_lim_sq = r_lim * r_lim;

    for (const auto& oc : kOctants) {
        for (int u = 1; u <= max_r_cells; ++u) {
            const double d_u = static_cast<double>(u) * res;
            const double d_u_sq = d_u * d_u;
            if (d_u_sq > r_lim_sq) {
                break;
            }
            const int base_r = lsr + oc.dr_u * u;
            const int base_c = lsc + oc.dc_u * u;

            // Compute exact valid v range inside [0, bh) x [0, bw) and circle
            int v_max = u;
            const double rem_sq = r_lim_sq - d_u_sq;
            const int v_rad = static_cast<int>(std::floor(std::sqrt(std::max(0.0, rem_sq)) / res));
            if (v_rad < v_max) {
                v_max = v_rad;
            }
            if (oc.dr_u != 0) {
                if (base_r < 0 || base_r >= bh) continue;
                const int b_lim = (oc.dc_v > 0) ? (bw - 1 - base_c) : base_c;
                if (b_lim < v_max) v_max = b_lim;
            } else {
                if (base_c < 0 || base_c >= bw) continue;
                const int b_lim = (oc.dr_v > 0) ? (bh - 1 - base_r) : base_r;
                if (b_lim < v_max) v_max = b_lim;
            }
            if (v_max < 0) continue;

            const double ratio = (u > 1) ? (static_cast<double>(u - 1) / static_cast<double>(u)) : 0.0;
            const int p_base_r = lsr + oc.dr_u * (u - 1);
            const int p_base_c = lsc + oc.dc_u * (u - 1);

            for (int v = 0; v <= v_max; ++v) {
                const int rr = base_r + oc.dr_v * v;
                const int cc = base_c + oc.dc_v * v;
                const double d_v = static_cast<double>(v) * res;
                const double d_sq = d_u_sq + d_v * d_v;
                const double d = std::sqrt(d_sq);

                double parent_hor = NEG_INF;
                if (u > 1) {
                    const double vp = static_cast<double>(v) * ratio;
                    const int v_lo = static_cast<int>(std::floor(vp));
                    const int v_hi = (v_lo + 1 <= u - 1) ? (v_lo + 1) : (u - 1);
                    const double frac = vp - static_cast<double>(v_lo);

                    int pr_lo = p_base_r + oc.dr_v * v_lo;
                    int pc_lo = p_base_c + oc.dc_v * v_lo;
                    int pr_hi = p_base_r + oc.dr_v * v_hi;
                    int pc_hi = p_base_c + oc.dc_v * v_hi;

                    pr_lo = std::clamp(pr_lo, 0, bh - 1);
                    pc_lo = std::clamp(pc_lo, 0, bw - 1);
                    pr_hi = std::clamp(pr_hi, 0, bh - 1);
                    pc_hi = std::clamp(pc_hi, 0, bw - 1);

                    const std::size_t idx_lo = static_cast<std::size_t>(pr_lo) * bw + pc_lo;
                    const std::size_t idx_hi = static_cast<std::size_t>(pr_hi) * bw + pc_hi;
                    const double s_lo = std::max(hor_slope[idx_lo], own_slope[idx_lo]);
                    const double s_hi = std::max(hor_slope[idx_hi], own_slope[idx_hi]);
                    parent_hor = (1.0 - frac) * s_lo + frac * s_hi;
                }

                const double z_elev = static_cast<double>(
                    elev[static_cast<std::size_t>(r0 + rr) * cols + (c0 + cc)]
                );
                const double z_g = z_elev - d_sq * inv_2reff;
                const double s_g = (z_g - z_s) / d;

                const std::size_t idx = static_cast<std::size_t>(rr) * bw + cc;
                hor_slope[idx] = parent_hor;
                own_slope[idx] = s_g;
            }
        }
    }
}

}  // namespace

double itu_p838_gamma(double frequency_ghz, double rain_rate_mm_hr) {
    if (rain_rate_mm_hr <= 0.0) return 0.0;
    constexpr std::array<double, 6> kFreqs = {3.0, 5.5, 9.4, 14.0, 20.0, 35.0};
    constexpr std::array<double, 6> kK = {0.00041, 0.00180, 0.00960, 0.03200, 0.07500, 0.28000};
    constexpr std::array<double, 6> kAlpha = {0.980, 1.150, 1.240, 1.170, 1.090, 0.960};

    const double f = clamp_d(frequency_ghz, kFreqs.front(), kFreqs.back());
    std::size_t seg = 0;
    for (std::size_t i = 0; i + 1 < kFreqs.size(); ++i) {
        if (f >= kFreqs[i] && f <= kFreqs[i + 1]) {
            seg = i;
            break;
        }
    }
    const double lf0 = std::log10(kFreqs[seg]);
    const double lf1 = std::log10(kFreqs[seg + 1]);
    const double t = (std::log10(f) - lf0) / (lf1 - lf0);
    const double log_k = std::log10(kK[seg]) + t * (std::log10(kK[seg + 1]) - std::log10(kK[seg]));
    const double k = std::pow(10.0, log_k);
    const double alpha = kAlpha[seg] + t * (kAlpha[seg + 1] - kAlpha[seg]);
    return k * std::pow(rain_rate_mm_hr, alpha);
}

double koschmieder_beta(double visibility_km, double contrast_threshold) {
    const double v = std::max(visibility_km, 0.05);
    const double c = clamp_d(contrast_threshold, 1.0e-4, 0.99);
    return -std::log(c) / v;
}

void evaluate_radar_site_cpp(
    const float* elevation_m,
    const float* clutter_db,
    int rows,
    int cols,
    int sr,
    int sc,
    double resolution_m,
    const RadarConfig& cfg,
    float* out_pd
) {
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    std::fill(out_pd, out_pd + total, 0.0f);

    int r0 = 0, r1 = 0, c0 = 0, c1 = 0;
    std::vector<double> hor_slope;
    radial_horizon_dp(
        elevation_m, rows, cols, sr, sc,
        resolution_m, cfg.max_range_m, cfg.mast_height_m, cfg.refraction_k,
        r0, r1, c0, c1, hor_slope
    );

    const int bw = c1 - c0;
    const double z_s = static_cast<double>(elevation_m[static_cast<std::size_t>(sr) * cols + sc]) + cfg.mast_height_m;
    const double r_eff = cfg.refraction_k * R_EARTH_M;
    const double inv_2reff = 1.0 / (2.0 * r_eff);
    const double max_r_sq = cfg.max_range_m * cfg.max_range_m;
    const double gamma_r = itu_p838_gamma(cfg.frequency_ghz, cfg.rain_rate_mm_hr);
    const double wavelength_m = SPEED_OF_LIGHT_MPS / (cfg.frequency_ghz * 1.0e9);
    const double rad2deg = 180.0 / PI;
    const double deg2rad = PI / 180.0;

    for (int r = r0; r < r1; ++r) {
        const double dy = static_cast<double>(r - sr) * resolution_m;
        const double dy_sq = dy * dy;
        const int lr = r - r0;
        const std::size_t row_off = static_cast<std::size_t>(r) * cols;
        const std::size_t lrow_off = static_cast<std::size_t>(lr) * bw;

        for (int c = c0; c < c1; ++c) {
            const double dx = static_cast<double>(c - sc) * resolution_m;
            const double d_sq = dy_sq + dx * dx;
            if (d_sq > max_r_sq) continue;

            const std::size_t gidx = row_off + c;
            if (d_sq == 0.0) {
                out_pd[gidx] = 0.995f;
                continue;
            }

            const double d = std::sqrt(d_sq);
            const double z_t = static_cast<double>(elevation_m[gidx]) + cfg.target_height_m - d_sq * inv_2reff;
            const double s_t = (z_t - z_s) / d;
            const double obs = hor_slope[lrow_off + (c - c0)];
            if (s_t < obs) continue;

            const double d_eff = (d > resolution_m) ? d : resolution_m;
            const double d_km = d_eff * 0.001;
            const double obs_eff = (obs < -1.0e6) ? (s_t - 0.1) : obs;
            const double margin_slope = std::max(s_t - obs_eff, 0.0);
            const double grazing_deg = std::atan(margin_slope) * rad2deg;

            const double snr_fs = cfg.snr_ref_db + 40.0 * std::log10(cfg.ref_range_m / d_eff);
            const double loss_rain = 2.0 * gamma_r * d_km;
            const double loss_clutter = static_cast<double>(clutter_db[gidx]);
            const double loss_grazing = (grazing_deg < cfg.min_grazing_deg) ? 4.0 : 0.0;

            const double r_f1_mid = std::sqrt(wavelength_m * d_eff * 0.25);
            const double approx_clearance = std::tan(grazing_deg * deg2rad) * (0.5 * d_eff);
            const double fresnel_frac = approx_clearance / std::max(r_f1_mid, 1.0e-3);
            double loss_fresnel = 0.0;
            if (fresnel_frac < cfg.fresnel_clearance_frac) {
                loss_fresnel = 6.0 * (1.0 - clamp_d(fresnel_frac / cfg.fresnel_clearance_frac, 0.0, 1.0));
            }

            const double snr_db = snr_fs - loss_rain - loss_clutter - loss_grazing - loss_fresnel;
            const double z_logit = clamp_d((snr_db - cfg.snr_detect_50_db) / cfg.snr_slope_db, -40.0, 40.0);
            out_pd[gidx] = static_cast<float>(1.0 / (1.0 + std::exp(-z_logit)));
        }
    }
}

void evaluate_eoir_site_cpp(
    const float* elevation_m,
    int rows,
    int cols,
    int sr,
    int sc,
    double resolution_m,
    const EOIRConfig& cfg,
    float* out_pd
) {
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    std::fill(out_pd, out_pd + total, 0.0f);

    int r0 = 0, r1 = 0, c0 = 0, c1 = 0;
    std::vector<double> hor_slope;
    radial_horizon_dp(
        elevation_m, rows, cols, sr, sc,
        resolution_m, cfg.max_range_m, cfg.mast_height_m, 1.0,
        r0, r1, c0, c1, hor_slope
    );

    const int bw = c1 - c0;
    const double z_s = static_cast<double>(elevation_m[static_cast<std::size_t>(sr) * cols + sc]) + cfg.mast_height_m;
    const double inv_2reff = 1.0 / (2.0 * R_EARTH_M);
    const double max_r_sq = cfg.max_range_m * cfg.max_range_m;
    const double beta = koschmieder_beta(cfg.visibility_km, cfg.contrast_threshold) * cfg.lwir_extinction_scale;
    const double weather_factor = 1.0 - cfg.cloud_obscuration_weight * cfg.cloud_fog_prob;
    const bool apply_glare = (cfg.solar_elevation_deg > 0.0 && cfg.solar_elevation_deg <= 55.0);
    const double rad2deg = 180.0 / PI;

    for (int r = r0; r < r1; ++r) {
        const double dy = static_cast<double>(r - sr) * resolution_m;
        const double dy_north = -static_cast<double>(r - sr);
        const double dy_sq = dy * dy;
        const int lr = r - r0;
        const std::size_t row_off = static_cast<std::size_t>(r) * cols;
        const std::size_t lrow_off = static_cast<std::size_t>(lr) * bw;

        for (int c = c0; c < c1; ++c) {
            const double dx = static_cast<double>(c - sc) * resolution_m;
            const double d_sq = dy_sq + dx * dx;
            if (d_sq > max_r_sq) continue;

            const std::size_t gidx = row_off + c;
            if (d_sq == 0.0) {
                out_pd[gidx] = static_cast<float>(cfg.p_detect_clear_max * weather_factor);
                continue;
            }

            const double d = std::sqrt(d_sq);
            const double z_t = static_cast<double>(elevation_m[gidx]) + cfg.target_height_m - d_sq * inv_2reff;
            const double s_t = (z_t - z_s) / d;
            if (s_t < hor_slope[lrow_off + (c - c0)]) continue;

            const double t_atm = std::exp(-beta * (d * 0.001));
            double glare = 1.0;
            if (apply_glare) {
                const double dx_east = static_cast<double>(c - sc);
                double bearing = std::atan2(dx_east, dy_north) * rad2deg;
                if (bearing < 0.0) bearing += 360.0;
                double diff = std::fmod(bearing - cfg.solar_azimuth_deg + 180.0, 360.0);
                if (diff < 0.0) diff += 360.0;
                diff = std::abs(diff - 180.0);
                if (diff < cfg.glare_half_angle_deg) {
                    const double t = diff / std::max(cfg.glare_half_angle_deg, 1.0e-6);
                    const double taper = 0.5 * (1.0 + std::cos(PI * t));
                    glare = 1.0 - cfg.glare_penalty * taper;
                }
            }

            const double pd = clamp_d(cfg.p_detect_clear_max * t_atm * weather_factor * glare, 0.0, 1.0);
            out_pd[gidx] = static_cast<float>(pd);
        }
    }
}

}  // namespace netra
