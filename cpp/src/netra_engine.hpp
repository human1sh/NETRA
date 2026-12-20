#pragma once

#include <cstdint>
#include <vector>

namespace netra {

constexpr double R_EARTH_M = 6371000.0;
constexpr double SPEED_OF_LIGHT_MPS = 299792458.0;

struct RadarConfig {
    double mast_height_m = 25.0;
    double target_height_m = 30.0;
    double max_range_m = 24000.0;
    double frequency_ghz = 9.4;
    double ref_range_m = 18000.0;
    double snr_ref_db = 12.0;
    double snr_detect_50_db = 6.0;
    double snr_slope_db = 2.2;
    double min_grazing_deg = 0.15;
    double fresnel_clearance_frac = 0.60;
    double refraction_k = 4.0 / 3.0;
    double rain_rate_mm_hr = 4.0;
};

struct EOIRConfig {
    double mast_height_m = 18.0;
    double target_height_m = 15.0;
    double max_range_m = 14000.0;
    double contrast_threshold = 0.05;
    double lwir_extinction_scale = 0.40;
    double cloud_obscuration_weight = 0.50;
    double visibility_km = 9.5;
    double cloud_fog_prob = 0.30;
    double solar_azimuth_deg = 135.0;
    double solar_elevation_deg = 28.0;
    double glare_half_angle_deg = 22.0;
    double glare_penalty = 0.35;
    double p_detect_clear_max = 0.96;
};

double itu_p838_gamma(double frequency_ghz, double rain_rate_mm_hr);
double koschmieder_beta(double visibility_km, double contrast_threshold);

// Evaluate single radar site P_d(r, c) into preallocated output buffer (rows * cols).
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
);

// Evaluate single EO-IR site P_d(r, c) into preallocated output buffer (rows * cols).
void evaluate_eoir_site_cpp(
    const float* elevation_m,
    int rows,
    int cols,
    int sr,
    int sc,
    double resolution_m,
    const EOIRConfig& cfg,
    float* out_pd
);

}  // namespace netra
