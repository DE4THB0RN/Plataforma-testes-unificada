#ifndef EXTERNAL_SAMPLE_IO_H
#define EXTERNAL_SAMPLE_IO_H

#include <iosfwd>
#include <string>
#include "star_simulator/starsimulator.h"

namespace external_sample_io {

bool begin_batch(std::ostream& output,
                 const ssim::StarSimulator& simulator,
                 const std::string& batch_id,
                 const std::string& sweep_name,
                 double sweep_value);
bool write_sample(std::ostream& output,
                  const std_str::Sky& sky,
                  const std::string& sample_id,
                  bool first_sample,
                  bool include_dropped_stars = false);
bool end_batch(std::ostream& output);

}

#endif // EXTERNAL_SAMPLE_IO_H