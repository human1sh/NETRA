#include "netra_engine.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

static py::array_t<float> py_evaluate_radar(
    py::array_t<float, py::array::c_style | py::array::forcecast> elevation_m,
    py::array_t<float, py::array::c_style | py::array::forcecast> clutter_db,
    int sr,
    int sc,
    double resolution_m,
    double mast_height_m,
    double target_height_m,
    double max_range_m,
    double frequency_ghz,
    double ref_range_m,
    double snr_ref_db,
    double snr_detect_50_db,
    double snr_slope_db,
    double min_grazing_deg,
    double fresnel_clearance_frac,
    double refraction_k,
    double rain_rate_mm_hr
) {
    auto eb = elevation_m.request();
    int rows = static_cast<int>(eb.shape[0]);
    int cols = static_cast<int>(eb.shape[1]);
    auto out = py::array_t<float>({rows, cols});

    netra::RadarConfig cfg;
    cfg.mast_height_m = mast_height_m;
    cfg.target_height_m = target_height_m;
    cfg.max_range_m = max_range_m;
    cfg.frequency_ghz = frequency_ghz;
    cfg.ref_range_m = ref_range_m;
    cfg.snr_ref_db = snr_ref_db;
    cfg.snr_detect_50_db = snr_detect_50_db;
    cfg.snr_slope_db = snr_slope_db;
    cfg.min_grazing_deg = min_grazing_deg;
    cfg.fresnel_clearance_frac = fresnel_clearance_frac;
    cfg.refraction_k = refraction_k;
    cfg.rain_rate_mm_hr = rain_rate_mm_hr;

    netra::evaluate_radar_site_cpp(
        static_cast<const float*>(eb.ptr),
        static_cast<const float*>(clutter_db.request().ptr),
        rows, cols, sr, sc, resolution_m, cfg,
        static_cast<float*>(out.request().ptr)
    );
    return out;
}

static py::array_t<float> py_evaluate_eoir(
    py::array_t<float, py::array::c_style | py::array::forcecast> elevation_m,
    int sr,
    int sc,
    double resolution_m,
    double mast_height_m,
    double target_height_m,
    double max_range_m,
    double contrast_threshold,
    double lwir_extinction_scale,
    double cloud_obscuration_weight,
    double visibility_km,
    double cloud_fog_prob,
    double solar_azimuth_deg,
    double solar_elevation_deg,
    double glare_half_angle_deg,
    double glare_penalty,
    double p_detect_clear_max
) {
    auto eb = elevation_m.request();
    int rows = static_cast<int>(eb.shape[0]);
    int cols = static_cast<int>(eb.shape[1]);
    auto out = py::array_t<float>({rows, cols});

    netra::EOIRConfig cfg;
    cfg.mast_height_m = mast_height_m;
    cfg.target_height_m = target_height_m;
    cfg.max_range_m = max_range_m;
    cfg.contrast_threshold = contrast_threshold;
    cfg.lwir_extinction_scale = lwir_extinction_scale;
    cfg.cloud_obscuration_weight = cloud_obscuration_weight;
    cfg.visibility_km = visibility_km;
    cfg.cloud_fog_prob = cloud_fog_prob;
    cfg.solar_azimuth_deg = solar_azimuth_deg;
    cfg.solar_elevation_deg = solar_elevation_deg;
    cfg.glare_half_angle_deg = glare_half_angle_deg;
    cfg.glare_penalty = glare_penalty;
    cfg.p_detect_clear_max = p_detect_clear_max;

    netra::evaluate_eoir_site_cpp(
        static_cast<const float*>(eb.ptr),
        rows, cols, sr, sc, resolution_m, cfg,
        static_cast<float*>(out.request().ptr)
    );
    return out;
}

PYBIND11_MODULE(netra_cpp, m) {
    m.doc() = "NETRA C++17 radial octant horizon-slope propagation kernel";
    m.def("evaluate_radar_site", &py_evaluate_radar, "Evaluate single radar site P_d map");
    m.def("evaluate_eoir_site", &py_evaluate_eoir, "Evaluate single EO-IR site P_d map");
}
