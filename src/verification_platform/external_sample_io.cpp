#include "external_sample_io.h"

#include <iomanip>
#include <ostream>

namespace external_sample_io {
namespace {

void write_string(std::ostream& output, const std::string& value)
{
    output << '"';
    for (unsigned char character : value) {
        switch (character) {
        case '"': output << "\\\""; break;
        case '\\': output << "\\\\"; break;
        case '\b': output << "\\b"; break;
        case '\f': output << "\\f"; break;
        case '\n': output << "\\n"; break;
        case '\r': output << "\\r"; break;
        case '\t': output << "\\t"; break;
        default:
            if (character < 0x20)
                output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                       << static_cast<int>(character) << std::dec << std::setfill(' ');
            else
                output << character;
        }
    }
    output << '"';
}

void write_vector(std::ostream& output, const cv::Point3d& vector)
{
    output << '[' << vector.x << ',' << vector.y << ',' << vector.z << ']';
}

void write_centroid(std::ostream& output, const cv::Point2d& centroid)
{
    output << '[' << centroid.x << ',' << centroid.y << ']';
}

void write_star(std::ostream& output, const std_str::Star& star, bool include_id)
{
    output << "{\"source_index\":" << star.source_index;
    if (include_id)
        output << ",\"hip_id\":" << star.id;
    output << ",\"vector\":";
    write_vector(output, include_id ? star.uv_camera : star.uv_inertial);
    if (!include_id) {
        output << ",\"centroid\":";
        write_centroid(output, star.centroid);
    }
    output << ",\"magnitude\":" << star.mag << '}';
}

void write_catalog_star(std::ostream& output, const ssim::DB& star)
{
    output << "{\"hip_id\":" << star.id << ",\"vector\":["
           << star.uv_inertial.a[0] << ',' << star.uv_inertial.a[1] << ','
           << star.uv_inertial.a[2] << "],\"magnitude\":" << star.mag << '}';
}

void write_parameters(std::ostream& output, const ssim::Configuration& config)
{
    output << "{\"coordinate_frames\":{\"observations\":\"inertial\","
           << "\"truth_stars\":\"camera\",\"catalog\":\"inertial\"},"
           << "\"op_resolution\":[" << config.optical_parameters.resolution.x << ','
           << config.optical_parameters.resolution.y << "],"
           << "\"op_pixel_size\":[" << config.optical_parameters.pixel_size.x << ','
           << config.optical_parameters.pixel_size.y << "],"
           << "\"op_sensor_size\":[" << config.optical_parameters.sensor_size.x << ','
           << config.optical_parameters.sensor_size.y << "],"
           << "\"op_focus\":" << config.optical_parameters.focus << ','
           << "\"op_center\":[" << config.optical_parameters.center.x << ','
           << config.optical_parameters.center.y << "],"
           << "\"op_max_mag\":" << config.optical_parameters.max_mag << ','
           << "\"sp_psf_B\":" << config.simulator_parameters.psf_B << ','
           << "\"sp_psf_C\":" << config.simulator_parameters.psf_C << ','
           << "\"sp_psf_sigma\":" << config.simulator_parameters.psf_sigma << ','
           << "\"sp_psf_roi\":" << config.simulator_parameters.psf_roi << ','
           << "\"sp_position_std_dev\":" << config.simulator_parameters.position_std_dev << ','
           << "\"sp_mag_std_dev\":" << config.simulator_parameters.mag_std_dev << ','
           << "\"sp_background_std_dev\":" << config.simulator_parameters.background_std_dev << ','
           << "\"sp_background_dc\":" << config.simulator_parameters.background_dc << ','
           << "\"sp_focus_std_dev\":" << config.simulator_parameters.focus_std_dev << ','
           << "\"sp_focus_dc\":" << config.simulator_parameters.focus_dc << ','
           << "\"sp_false_stars\":" << config.simulator_parameters.false_stars << ','
           << "\"sp_dropped_stars\":" << config.simulator_parameters.dropped_stars << ','
           << "\"sp_false_star_region\":"
           << static_cast<int>(config.simulator_parameters.false_star_region) << ','
           << "\"sp_false_star_region_size\":"
           << config.simulator_parameters.false_star_region_size << ','
           << "\"sp_generate_image\":"
           << (config.simulator_parameters.build_image ? "true" : "false") << ','
           << "\"cp_hipparcos_filename\":";
    write_string(output, config.catalog_parameters.hipparcos);
    output << ",\"cp_hipparcos2_filename\":";
    write_string(output, config.catalog_parameters.hipparcos2);
    output << ",\"cp_hipparcos_size\":" << config.catalog_parameters.hipparcos_size << ','
           << "\"cp_epoch\":" << config.catalog_parameters.epoch << '}';
}

void write_catalog(std::ostream& output, const ssim::StarSimulator& simulator)
{
    output << '[';
    const std::vector<ssim::DB>& catalog = simulator.identification_catalog();
    for (size_t index = 0; index < catalog.size(); ++index) {
        if (index)
            output << ',';
        write_catalog_star(output, catalog[index]);
    }
    output << ']';
}

}

bool begin_batch(std::ostream& output,
                 const ssim::StarSimulator& simulator,
                 const std::string& batch_id,
                 const std::string& sweep_name,
                 double sweep_value)
{
    const ssim::Configuration& config = simulator.config;
    output << std::setprecision(17)
           << "{\"schema_version\":1,\"batch_id\":";
    write_string(output, batch_id);
    output << ",\"sweep\":{\"name\":";
    write_string(output, sweep_name);
    output << ",\"value\":";
    if (sweep_name == "false-stars" || sweep_name == "dropped-stars")
        output << static_cast<int>(sweep_value);
    else
        output << sweep_value;
    output << "},\"parameters\":";
    write_parameters(output, config);
    output << ",\"catalog\":";
    write_catalog(output, simulator);
    output << ",\"samples\":[";
    return static_cast<bool>(output);
}

bool write_sample(std::ostream& output,
                  const std_str::Sky& sky,
                  const std::string& sample_id,
                  bool first_sample,
                  bool include_dropped_stars)
{
    if (!first_sample)
        output << ',';
    output << "{\"sample_id\":";
    write_string(output, sample_id);
    if (include_dropped_stars)
        output << ",\"dropped_stars\":" << sky.dropped_stars;
    output << ",\"observations\":[";
    for (size_t index = 0; index < sky.stars.size(); ++index) {
        if (index)
            output << ',';
        write_star(output, sky.stars[index], false);
    }

    output << "],\"truth_stars\":[";
    for (size_t index = 0; index < sky.truth_stars.size(); ++index) {
        if (index)
            output << ',';
        write_star(output, sky.truth_stars[index], true);
    }
    output << "]}";
    return static_cast<bool>(output);
}

bool end_batch(std::ostream& output)
{
    output << "]}\n";
    return static_cast<bool>(output);
}

}