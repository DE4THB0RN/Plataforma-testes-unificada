// Copyright 2019 Victor Hugo Schulz

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>

#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <string>

#include "external_sample_io.h"
#include "star_simulator/starsimulator.h"
#include "real_images/real_images.h"

#include "dut/centroiding.h"
#include "dut/star_identification.h"
#include "dut/attitude_determination.h"

#include "test/centroiding/test.h"
#include "test/star_id/test.h"
#include "test/star_tracker/test.h"

using namespace std;
using namespace std::chrono;
using namespace cv;
using namespace std_str; // standard structure
using namespace ssim;    // star simulator
using namespace st;

void process_centroiding(Sky& sky_in, Sky& sky_out);
void process_star_identification(Sky& sky_in, Sky& sky_out);
void process_attitude_determination(Sky& sky_in, Sky& sky_out);

enum dut_t {
    CENTROIDING_REGION_GROWING = 0, // 0
    STAR_ID_GRID = 3,               // 3
    ATTITUDE_DETERMINATION = 4,     // 4
    STAR_TRACKER = 5,               // 5
    STAR_SIMULATOR_VALIDATION = 7,  // 7
    STAR_ID_MPA = 8,                // 8
    STAR_ID_TRIANGLE = 9,           // 9
};

enum test_t {
    TEST_CENTROIDING,     // 0
    TEST_STAR_ID,         // 1
    TEST_ATTITUDE,        // 2
    TEST_STAR_TRACKER,    // 3
    TEST_STAR_TRACKER_IMG // 4
};

enum sequence_t {
    STAR_SIMULATOR, // 0
    REAL_IMAGES     // 1
};

int main(int argc, char* argv[])
{
    const bool export_samples = argc == 5 && string(argv[1]) == "--export-identification-samples";
    string export_path;
    string sweep_name;
    double sweep_value = 0.0;

    if (export_samples) {
        export_path = argv[2];
        sweep_name = argv[3];
        if (sweep_name != "position" && sweep_name != "magnitude" && sweep_name != "false-stars") {
            cerr << "Invalid sweep name for sample export." << endl;
            return 1;
        }
        try {
            size_t parsed_chars = 0;
            sweep_value = stod(argv[4], &parsed_chars);
            if (parsed_chars != string(argv[4]).size() || sweep_value < 0.0 ||
                    (sweep_name == "false-stars" && sweep_value != static_cast<int>(sweep_value))) {
                cerr << "Invalid sweep value for sample export." << endl;
                return 1;
            }
        } catch (const exception&) {
            cerr << "Invalid sweep value for sample export." << endl;
            return 1;
        }
    }

    dut_t dut_sel = CENTROIDING_REGION_GROWING;
    test_t test_sel = TEST_CENTROIDING;
    sequence_t sequence_sel = STAR_SIMULATOR;

    if (export_samples) {
        // Sample export is an additional mode; the regular benchmark arguments are unchanged.
    } else if (argc == 4) {
        dut_sel = (dut_t)atoi(argv[1]);
        test_sel = (test_t)atoi(argv[2]);
        sequence_sel = (sequence_t)atoi(argv[3]);
    } else {
        cout << "Usage: verification_platform [dut_id] [test_id] [sequence_id]"
               << "\n       verification_platform --export-identification-samples [output.json]"
             << " [position|magnitude|false-stars] [sweep_value]" << endl;
        return 1;
    }

    double n_tests = 0;
    cv::FileStorage fs("config/common.yml", cv::FileStorage::READ);
    fs["vp_n_tests"] >> n_tests;
    fs.release();

    StarSimulator ss;
    if (export_samples) {
        double configured_sweep_value = 0.0;
        if (sweep_name == "position")
            configured_sweep_value = ss.config.simulator_parameters.position_std_dev;
        else if (sweep_name == "magnitude")
            configured_sweep_value = ss.config.simulator_parameters.mag_std_dev;
        else
            configured_sweep_value = ss.config.simulator_parameters.false_stars;
        if (fabs(configured_sweep_value - sweep_value) > 1e-9) {
            cerr << "Sweep value does not match config/common.yml." << endl;
            return 1;
        }

        ofstream output(export_path.c_str(), ofstream::out | ofstream::trunc);
        if (!output.is_open()) {
            cerr << "Unable to open sample export file: " << export_path << endl;
            return 1;
        }
        if (n_tests <= 0) {
            cerr << "Sample export requires vp_n_tests > 0." << endl;
            return 1;
        }
        ss.config.simulator_parameters.build_image = false;
        const long long batch_id = duration_cast<microseconds>(
                system_clock::now().time_since_epoch()).count();
        const string batch_id_string = sweep_name + "-" + to_string(batch_id);
        if (!external_sample_io::begin_batch(output, ss, batch_id_string, sweep_name, sweep_value)) {
            cerr << "Failed to write sample batch header." << endl;
            return 1;
        }
        for (int i = 0; i < static_cast<int>(n_tests); ++i) {
            Sky sample = ss.generate_identification_sky();
            const string sample_id = batch_id_string + "-" + to_string(i);
            if (!external_sample_io::write_sample(output, sample, sample_id, i == 0)) {
                cerr << "Failed while writing sample " << sample_id << endl;
                return 1;
            }
        }
        if (!external_sample_io::end_batch(output)) {
            cerr << "Failed to finish sample batch." << endl;
            return 1;
        }
        return 0;
    }

    RealImages ri;
    Sky sky_in, sky_out;

    TestCentroiding test_centroiding;
    TestStarID test_star_id;
    TestStarTracker test_star_tracker;

    for (int i = 0; i < (int)n_tests; i++) {
        // DUT
        switch (dut_sel) {
        case CENTROIDING_REGION_GROWING: {
            // Sequence
            if (sequence_sel == STAR_SIMULATOR) {
                sky_in = ss.generate_sky();
            } else if (sequence_sel == REAL_IMAGES) {
                sky_in = ri.generate_sky();
            } else {
                return 1;
            }
            process_centroiding(sky_in, sky_out);
        } break;
        case STAR_ID_GRID: {
            ss.config.simulator_parameters.build_image = false;
            sky_in = ss.generate_identification_sky(); // Sequence
            process_star_identification(sky_in, sky_out);
        } break;
        case STAR_ID_MPA: {
            cerr << "MPA identifier is registered but its CLI adapter is not available yet." << endl;
            return 2;
        } break;
        case STAR_ID_TRIANGLE: {
            cerr << "Triangle identifier is registered but its CLI adapter is not available yet." << endl;
            return 2;
        } break;
        case ATTITUDE_DETERMINATION: {
            sky_in = ss.generate_sky(); // Sequence
            process_attitude_determination(sky_in, sky_out);
        } break;
        case STAR_TRACKER: {
            // Sequence
            if (sequence_sel == 0) {
                sky_in = ss.generate_sky();
            } else {
                sky_in = ri.generate_sky();
            }
            process_centroiding(sky_in, sky_out);
            process_star_identification(sky_out, sky_out);
            process_attitude_determination(sky_out, sky_out);
        } break;
        case STAR_SIMULATOR_VALIDATION: {
            // Quaternion q = { 0.6834717599437533, { -0.7265912966832452, 0.06356850147638535, -0.029841021490484475 } };
            Quaternion q = { 0.683248, { -0.72665, 0.0509266, -0.050578 } };
            sky_in = ss.generate_sky(q); // Sequence
            imshow("Generated image", sky_in.image);
            waitKey(0);
            return (0);
        }
        default: {
            cout << "Invalid dut." << endl;
            exit(1);
        } break;
        }

        // Scoreboard
        switch (test_sel) {
        case TEST_CENTROIDING: {
            test_centroiding.scoreboard(sky_in, sky_out);
        } break;
        case TEST_STAR_ID: {
            test_star_id.scoreboard(sky_in, sky_out);
        } break;
        case TEST_ATTITUDE: {
        } break;
        case TEST_STAR_TRACKER: {
            test_star_tracker.scoreboard(sky_in, sky_out);
        } break;
        case TEST_STAR_TRACKER_IMG: {
        } break;
        default: {
            cout << "Invalid test." << endl;
            exit(1);
        } break;
        }
    }

    // Test report
    switch (test_sel) {
    case TEST_CENTROIDING: {
        test_centroiding.report();
    } break;
    case TEST_STAR_ID: {
        test_star_id.report();
    } break;
    case TEST_ATTITUDE: {
    } break;
    case TEST_STAR_TRACKER: {
        test_star_tracker.report();
    } break;
    case TEST_STAR_TRACKER_IMG: {
    } break;
    default: {
        cout << "Invalid test." << endl;
        exit(1);
    } break;
    }

    return 0;
}

void process_centroiding(Sky& sky_in, Sky& sky_out)
{
    static Centroiding centroiding;
    auto start = high_resolution_clock::now();
    sky_out = centroiding.process(sky_in);
    auto end = high_resolution_clock::now();
    duration<double> elapsed_seconds = end - start;
    sky_out.time.push_back(elapsed_seconds.count());
    sky_out.time.push_back(0.0);
}

void process_star_identification(Sky& sky_in, Sky& sky_out)
{
    static StarIdentification star_identification;
    auto start = high_resolution_clock::now();
    sky_out = star_identification.identifyStars(sky_in);
    auto end = high_resolution_clock::now();
    duration<double> elapsed_seconds = end - start;
    sky_out.time.push_back(elapsed_seconds.count());
}

void process_attitude_determination(Sky& sky_in, Sky& sky_out)
{
    static AttitudeDetermination attitude_determination;
    auto start = high_resolution_clock::now();
    sky_out = attitude_determination.process(sky_in);
    auto end = high_resolution_clock::now();
    duration<double> elapsed_seconds = end - start;
    sky_out.time.push_back(elapsed_seconds.count());
}
