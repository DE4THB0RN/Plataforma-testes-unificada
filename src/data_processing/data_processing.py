#!/usr/bin/env python3

# Copyright 2019 Victor Hugo Schulz

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os, subprocess, csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import copy

DATA_DIR = "data"
DATA_PROCESSING_DIR = Path(__file__).resolve().parent
if str(DATA_PROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_PROCESSING_DIR))

FALSE_STAR_REGIONS = {"anywhere": 0, "center": 1, "periphery": 2}

from config_common import ConfigCommon
from config_dut import ConfigDut
from definitions import test_t, dut_t, sequence_t
from external_identification import expand_batch, read_batch, score_predictions

def false_stars_identifier(region: str = "anywhere") -> str:
    if region not in FALSE_STAR_REGIONS:
        raise ValueError("Unknown false-star region: " + str(region))
    base = "Star ID False Stars"
    return f"{base} ({region})"


def false_star_region_from_identifier(test_identifier: str) -> str | None:
    prefix = "Star ID False Stars ("
    if not test_identifier.startswith(prefix) or not test_identifier.endswith(")"):
        return None
    region = test_identifier[len(prefix):-1]
    if region not in FALSE_STAR_REGIONS:
        return None
    return region


def _region_args(common_config):
    region_value = common_config.sp_false_star_region
    region = next((name for name, value in FALSE_STAR_REGIONS.items() if value == region_value), None)
    if region is None:
        raise ValueError("Unknown false-star region value: " + str(region_value))
    return [region] if region != "anywhere" else []

def identify_algorithms(algorithm: str | list[str] | tuple[str, ...] | None = "all"):
    available = ["grid", "mpa", "triangle"]
    if algorithm is None:
        return available.copy()
    if isinstance(algorithm, (list, tuple, set)):
        normalized = []
        for item in algorithm:
            value = str(item).strip().lower()
            if value not in available:
                raise ValueError("Unknown identification algorithm: " + str(item))
            if value not in normalized:
                normalized.append(value)
        return normalized
    if str(algorithm).lower() in {"all", "*"}:
        return available.copy()
    value = str(algorithm).strip().lower()
    if value not in available:
        raise ValueError("Unknown identification algorithm: " + str(algorithm))
    return [value]


def shared_batch_path(test_identifier: str, sweep_name: str, sweep_value, region: str = "anywhere"):
    normalized = str(sweep_value).replace(" ", "_")
    region_suffix = f"_{region}" if sweep_name == "false-stars" and region != "anywhere" else ""
    return os.path.join("data", test_identifier, f"{sweep_name}_{normalized}{region_suffix}_shared_batch.json")


def _histogram_series(report_directory: str, algorithm: str) -> list[dict]:
    series = []
    for entry in sorted(os.listdir(report_directory)):
        lower_name = entry.lower()
        if not lower_name.endswith(".npy") or lower_name.endswith(("_x.npy", "_y.npy")):
            continue
        if algorithm not in lower_name:
            continue

        data = np.asarray(np.load(os.path.join(report_directory, entry)), dtype=float)
        if data.ndim != 2 or data.shape[1] < 3:
            continue
        totals = data[:, 2]
        valid = totals > 0
        if not np.any(valid):
            continue
        ratios = data[valid, 0] / totals[valid]
        counts, edges = np.histogram(ratios, bins=20, range=(0.0, 1.0), density=True)
        series.append({
            "label": Path(entry).stem,
            "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
            "y": counts.tolist(),
        })
    return series


def build_noise_curve_payload(test_identifier: str, algorithms: list[str] | str | None = None, base_dir: str = DATA_DIR) -> dict:
    """Build the shared noise-vs-accuracy payload for a sweep comparison across algorithms."""
    selected = identify_algorithms(algorithms)
    report_directory = os.path.join(base_dir, test_identifier)
    if not os.path.isdir(report_directory):
        print(f"[warning] No results found in '{report_directory}'; the sweep series will be empty. "
              f"Check base_dir (results are saved under '{DATA_DIR}/<test_identifier>/').")
    os.makedirs(report_directory, exist_ok=True)

    curves = []
    for algorithm in selected:
        if test_identifier == "Star ID Histogram":
            series = _histogram_series(report_directory, algorithm)
            curves.append({
                "name": algorithm,
                "series": series,
                "curve_count": len(series),
            })
            continue

        family_files = []
        for entry in sorted(os.listdir(report_directory)):
            path = os.path.join(report_directory, entry)
            if not os.path.isfile(path):
                continue
            lower_name = entry.lower()
            if algorithm == "grid":
                if lower_name.endswith("_x.npy") and "grid" in lower_name:
                    family_files.append(entry)
                elif lower_name.endswith("_y.npy") and "grid" in lower_name:
                    family_files.append(entry)
            elif algorithm == "mpa":
                if lower_name.endswith(("_x.npy", "_y.npy")) and "mpa" in lower_name:
                    family_files.append(entry)
            elif algorithm == "triangle":
                if lower_name.endswith(("_x.npy", "_y.npy")) and "triangle" in lower_name:
                    family_files.append(entry)

        x_map = {}
        y_map = {}
        for entry in family_files:
            if entry.endswith("_x.npy"):
                x_map[entry[:-len("_x.npy")]] = np.load(os.path.join(report_directory, entry))
            elif entry.endswith("_y.npy"):
                y_map[entry[:-len("_y.npy")]] = np.load(os.path.join(report_directory, entry))

        series = []
        for label in sorted(set(x_map) | set(y_map)):
            x_values = x_map.get(label)
            y_values = y_map.get(label)
            if x_values is None or y_values is None or len(x_values) != len(y_values):
                continue
            series.append({
                "label": label,
                "x": np.asarray(x_values, dtype=float).tolist(),
                "y": np.asarray(y_values, dtype=float).tolist(),
            })

        if not series:
            if os.path.isfile(os.path.join(report_directory, algorithm.capitalize() + ".npy")):
                single_result = np.load(os.path.join(report_directory, algorithm.capitalize() + ".npy"))
                series = [{"label": algorithm, "x": [0.0], "y": [float(np.asarray(single_result).reshape(-1)[0]) if np.asarray(single_result).size else 0.0]}]

        curves.append({
            "name": algorithm,
            "series": series,
            "curve_count": len(series),
        })

    false_star_region = false_star_region_from_identifier(test_identifier)
    sweep_name = "dropped-stars" if test_identifier == "Star ID Dropped Stars" else None
    sweep_values = sorted({
        float(value)
        for curve in curves
        for series in curve["series"]
        for value in series["x"]
    })
    summary = {
        "comparison_mode": "accuracy_vs_noise",
        "total_algorithms": len(curves),
        "algorithms": [item["name"] for item in curves],
    }
    result = {
        "test_identifier": test_identifier,
        "sweep_name": sweep_name,
        "sweep_values": sweep_values,
        "comparison_mode": "accuracy_vs_noise",
        "false_star_region": false_star_region,
        "algorithms": curves,
        "summary": summary,
    }
    if false_star_region is not None:
        result["summary"]["false_star_region"] = false_star_region
    if sweep_name is not None:
        result["summary"]["sweep_name"] = sweep_name
        result["summary"]["sweep_values"] = sweep_values
    return result


def generate_sweep_plot(test_identifier: str, algorithms: list[str] | str | None = None, base_dir: str = DATA_DIR, output_path: str | None = None, title: str | None = None) -> str:
    """Plot the accuracy-vs-noise comparison for all selected algorithms."""
    report = build_noise_curve_payload(test_identifier, algorithms=algorithms, base_dir=base_dir)
    if output_path is None:
        output_path = os.path.join(base_dir, test_identifier, f"{test_identifier}_comparison.png")

    output_directory = os.path.dirname(output_path)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.get_cmap("tab10")
    plotted = False

    for index, algorithm in enumerate(report["algorithms"]):
        for series in algorithm.get("series", []):
            x_values = np.asarray(series.get("x", []), dtype=float)
            y_values = np.asarray(series.get("y", []), dtype=float)
            if x_values.size == 0 or y_values.size == 0 or "mrad" in series.get("label", "").lower():
                continue

            label = algorithm["name"]
            plotted_y = y_values if test_identifier == "Star ID Histogram" else y_values * 100.0
            ax.plot(x_values, plotted_y, color=colors(index % 10), marker="o", linewidth=2, label=label)
            plotted = True

    if not plotted:
        ax.text(0.5, 0.5, "No sweep data available", ha="center", va="center", transform=ax.transAxes)

    ax.set_title(title or test_identifier)
    if test_identifier == "Star ID Histogram":
        ax.set_xlabel("Fraction of correctly identified stars")
        ax.set_ylabel("Probability density")
    elif "False Stars" in test_identifier:
        ax.set_xlabel("False stars (% of real stars)")
        ax.set_ylabel("Percentage of correctly identified stars")
    elif "Position" in test_identifier:
        ax.set_xlabel("Additive Gaussian noise on position (pixel)")
        ax.set_ylabel("Percentage of correctly identified stars")
    elif "Flat Increment" in test_identifier:
        ax.set_xlabel("Uniform increase in star magnitude (Mv)")
        ax.set_ylabel("Percentage of correctly identified stars")
    elif "Flat Decrement" in test_identifier:
        ax.set_xlabel("Uniform decrease in star magnitude (Mv)")
        ax.set_ylabel("Percentage of correctly identified stars")
    elif "Magnitude" in test_identifier:
        ax.set_xlabel("Increase in star magnitude (Mv)")
        ax.set_ylabel("Percentage of correctly identified stars")
    elif "Dropped Stars" in test_identifier:
        ax.set_xlabel("Number of dropped stars")
        ax.set_ylabel("Percentage of correctly identified stars")
    else:
        ax.set_xlabel("Noise parameter")
        ax.set_ylabel("Accuracy")
    if test_identifier != "Star ID Histogram":
        ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def generate_sweep_report(test_identifier: str, algorithms: list[str] | str | None = None, base_dir: str = DATA_DIR) -> dict:
    """Aggregate the saved sweep curves for one benchmark as a comparison report."""
    result = build_noise_curve_payload(test_identifier, algorithms=algorithms, base_dir=base_dir)
    summary_path = os.path.join(base_dir, test_identifier, "comparison_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)

    plot_path = generate_sweep_plot(test_identifier, algorithms=algorithms, base_dir=base_dir, title=f"{test_identifier} comparison")
    result["plot_path"] = plot_path

    data_folder = os.path.join(base_dir, test_identifier)

    targets = os.listdir(data_folder)

    for target in targets:
        if target.endswith(".json") and target != "comparison_summary.json":
            os.remove(os.path.join(data_folder, target))
            

    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    return result


def export_shared_batch(common_config: ConfigCommon, sweep_name: str, sweep_value, batch_path: str | None = None):
    batch_path = batch_path or shared_batch_path(common_config.test_identifier, sweep_name, sweep_value)
    directory = os.path.dirname(batch_path)
    os.makedirs(directory, exist_ok=True)
    print(f"Exporting shared batch for sweep {sweep_name} with value {sweep_value} to {batch_path}")
    export_cmd = [
        "bin/verification_platform",
        "--export-identification-samples",
        batch_path,
        sweep_name,
        str(sweep_value),
    ]
    if sweep_name == "false-stars":
        export_cmd.extend(_region_args(common_config))
    result = subprocess.run(export_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("Sample export failed for sweep " + sweep_name + ": " + (result.stderr or result.stdout or "unknown error"))
    return batch_path

class SingleTest:  # Base class
    shared_batch_paths = {}

    def __init__(self, common_list = [ConfigCommon()], dut_list = [ConfigDut()], record = True, force_rerun = False):
        os.makedirs("config", exist_ok=True)
        self.dut_list = copy.deepcopy(dut_list)
        self.common_list = copy.deepcopy(common_list)
        self.force_rerun = force_rerun
        for common, dut in zip(self.common_list, self.dut_list):
            self.common = common
            self.dut = dut
            self.parameters()
            if self.force_rerun or not self.exists(common, dut):
                self.configure(self.common, self.dut)

                self.run(self.common, self.dut, record)
                if(record):
                    self.save(self.common, self.dut)
        if(record):
            self.plot()

    def external_sweep(self):
        if "Dropped Stars" in self.common.test_identifier:
            return "dropped-stars", int(self.common.sp_dropped_stars)
        if self.common.sp_false_stars > 0 or "False Stars" in self.common.test_identifier:
            return "false-stars", float(int(self.common.sp_false_stars))
        if self.common.sp_mag_std_dev > 0 or "Magnitude" in self.common.test_identifier:
            return "magnitude", float(self.common.sp_mag_std_dev)
        return "position", float(self.common.sp_position_std_dev)

    def shared_batch_for_value(self, common_config, sweep_name, sweep_value):
        region_value = common_config.sp_false_star_region if sweep_name == "false-stars" else None
        batch_key = (common_config.test_identifier, sweep_name, sweep_value, region_value)
        export_path = self.shared_batch_paths.get(batch_key)
        if export_path is not None and os.path.isfile(export_path):
            return export_path

        region_name = next(
            (name for name, value in FALSE_STAR_REGIONS.items() if value == region_value),
            "anywhere",
        )
        export_path = shared_batch_path(
            common_config.test_identifier, sweep_name, sweep_value, region_name
        )
        export_path = export_shared_batch(common_config, sweep_name, sweep_value, export_path)
        self.shared_batch_paths[batch_key] = export_path
        return export_path

    def run_external_worker(self, common_config, dut_config):
        if dut_config.dut_name not in {"STAR_ID_MPA", "STAR_ID_TRIANGLE"}:
            raise ValueError("External worker path is only for MPA and Triangle DUTs.")
        worker_map = {"STAR_ID_MPA": "MPA/worker.py", "STAR_ID_TRIANGLE": "triangle/worker.py"}
        worker_path = worker_map[dut_config.dut_name]
        if not os.path.isfile(worker_path):
            raise FileNotFoundError("Missing external worker: " + worker_path)

        sweep_name, sweep_value = self.external_sweep()
        output_directory = os.path.join("data", common_config.test_identifier)
        os.makedirs(output_directory, exist_ok=True)
        export_path = self.shared_batch_for_value(common_config, sweep_name, sweep_value)
        batch = read_batch(export_path)
        sample_rows = []

        for sample in expand_batch(batch):
            payload_path = os.path.join(output_directory, sample["sample_id"] + ".json")
            payload = {
                "schema_version": 1,
                "sample_id": sample["sample_id"],
                "observations": sample["observations"],
                "catalog": sample["catalog"],
                "config": {
                    "max_mag": common_config.op_max_mag,
                    "angular_tolerance": dut_config.mpa_angular_tolerance if dut_config.dut_name == "STAR_ID_MPA" else dut_config.triangle_isa_threshold,
                    "magnitude_tolerance": dut_config.mpa_magnitude_tolerance,
                },
            }
            if "dropped_stars" in sample:
                payload["dropped_stars"] = sample["dropped_stars"]
            payload_path_obj = open(payload_path, "w", encoding="utf-8")
            payload_path_obj.write(json.dumps(payload, separators=(",", ":"), allow_nan=False))
            payload_path_obj.close()

            print(f"Running external worker for sample {sample['sample_id']} using {worker_path}...")
            worker_output = os.path.join(output_directory, sample["sample_id"] + ".out.json")
            proc = subprocess.run([sys.executable, worker_path, "--input", payload_path, "--output", worker_output], capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError("External worker failed for " + sample["sample_id"] + ": " + (proc.stderr or proc.stdout or "unknown error"))

            result_data = json.loads(open(worker_output, "r", encoding="utf-8").read())
            predictions = result_data.get("predictions")
            if predictions is None:
                raise ValueError("External worker output is missing a prediction contract for sample " + sample["sample_id"])
            score = score_predictions(sample, {"schema_version": 1, "sample_id": sample["sample_id"], "predictions": predictions})
            sample_rows.append([
                score["correct"],
                score["identified"],
                score["total"],
                score["false_positive"],
                score.get("runtime_seconds", 0.0),
            ])

        self.data = np.asarray(sample_rows, dtype=float) if sample_rows else np.asarray([[0.0, 0.0, 0.0, 0.0, 0.0]], dtype=float)
        return self.data
    def parameters (self):
        pass
    def delta_update(self, value):
        pass
    def exists(self, common_config, dut_config):
        directory_name = "data/" + common_config.test_identifier
        filename = directory_name + "/" + dut_config.dut_identifier + ".npy"
        return os.path.isfile(filename) # If the file already exists, skip test
    def configure(self, common_config, dut_config):
        common_config.generate_yml("config/common.yml")
        dut_config.generate_yml("config/dut.yml")
        if dut_config.dut_name in ("STAR_ID_GRID", "STAR_TRACKER"):
            subprocess.run(["bin/grid_database"])
    def run(self, common_config, dut_config, record):
        print("Running test: " + common_config.test_identifier + " for DUT: " + dut_config.dut_identifier)
        if dut_config.dut_name in {"STAR_ID_MPA", "STAR_ID_TRIANGLE"}:
            self.run_external_worker(common_config, dut_config)
            return

        if dut_config.dut_name == "STAR_ID_GRID" and common_config.test_identifier in {
            "Star ID Position",
            "Star ID Magnitude",
            "Star ID Magnitude Flat Increment",
            "Star ID Magnitude Flat Decrement",
            "Star ID False Stars (anywhere)",
            "Star ID False Stars (center)",
            "Star ID False Stars (periphery)",
            "Star ID Dropped Stars",
        }:
            sweep_name, sweep_value = self.external_sweep()
            batch_path = self.shared_batch_for_value(common_config, sweep_name, sweep_value)
            output_directory = os.path.join("data", common_config.test_identifier)
            os.makedirs(output_directory, exist_ok=True)
            output_path = os.path.join(output_directory, dut_config.dut_identifier + "_samples.tsv")
            command = ["bin/verification_platform", "--run-identification-batch", batch_path, output_path]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError("Grid batch replay failed: " + (result.stderr or result.stdout or "unknown error"))
            self.data = np.genfromtxt(output_path, comments="%", delimiter="\t")
            self.data = np.atleast_2d(self.data)
            return

        self.test_sel = test_t[common_config.test_name]
        self.dut_sel  = dut_t[dut_config.dut_name]
        self.sequence_sel = sequence_t[common_config.sequence_source]
        print("Call: bin/verification_platform " + str(self.dut_sel) + " " + str(self.test_sel) + " " + str(self.sequence_sel))
        if subprocess.call(["bin/verification_platform", str(self.dut_sel), str(self.test_sel), str(self.sequence_sel)]) :
        # if subprocess.call(["bin/verification_platform", str(self.dut_sel), str(self.sequence_sel)]), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) :
            exit()
        if(record):
            self.data = np.genfromtxt("data/" + common_config.output_filename, comments="%", delimiter="\t")
        # print("Data size:" + repr(np.size(self.data,axis=0)) + "x" + repr(np.size(self.data,axis=1)))
    def save(self, common_config, dut_config):
        directory_name = "data/" + common_config.test_identifier
        filename_base = directory_name + "/" + dut_config.dut_identifier
        os.makedirs(directory_name, exist_ok=True)
        np.save(filename_base + ".npy", self.data)    
    def plot(self):
        for common, dut in zip(self.common_list, self.dut_list):
            directory_name = "data/" + common.test_identifier
            filename_base = directory_name + "/" + dut.dut_identifier
            data = np.load(filename_base + ".npy")
            np.savetxt(filename_base + ".csv", data, delimiter=',')
            ratio = data[:,0] / data[:,2]
            plt.hist(ratio, bins = 20)
            # plt.hist(ratio, bins = 20, facecolor = "dimgrey")
            axes = plt.gca()
            axes.set_xlim([0,1])
            plt.xlabel(common.x_axis_name)
            plt.ylabel(common.y_axis_name)
            plt.grid()
            plt.savefig(filename_base + ".pdf")
            # plt.show()
            plt.clf()

class MultipleTests(SingleTest): # Base class
    def exists(self, common_config, dut_config):
        directory_name = "data/" + self.common.test_identifier
        filename_x = directory_name + "/" + dut_config.dut_identifier + "_x.npy"
        filename_y = directory_name + "/" + dut_config.dut_identifier + "_y.npy"
        return os.path.isfile(filename_x) and os.path.isfile(filename_y) # If the files already exists, skip test
    def run(self, common_config, dut_config, record):
        start = common_config.start
        end = common_config.end
        steps = common_config.steps
        self.x = np.linspace(start,end,steps)
        self.y = np.empty(steps)
        for i in range(0,steps) :
            self.delta_update(self.x[i])
            super().run(common_config, dut_config, record)
            self.y[i] = self.measure(self.data)
    def measure(self, data):
        total = np.size(data, axis=0)
        acc = np.sum(data, axis=0)
        return acc[4] / total if total else 0.0
    def save(self, common_config, dut_config):
        directory_name = "data/" + common_config.test_identifier
        filename_base = directory_name + "/" + dut_config.dut_identifier
        os.makedirs(directory_name, exist_ok=True)
        np.save(filename_base + "_x.npy", self.x)
        np.save(filename_base + "_y.npy", self.y)
    def plot(self):
        directory_name = "data/" + self.common_list[0].test_identifier
        linestyles = ['-', '--', '-.', ':']
        i = 0
        for common, dut in zip(self.common_list, self.dut_list):
            filename_base = directory_name + "/" + dut.dut_identifier
            if "Grid Binary" in filename_base:
                continue # Skip plotting for Grid Binary variations 
            x = np.load(filename_base + "_x.npy")
            np.savetxt(filename_base + "_x.csv", x, delimiter=',')
            y = np.load(filename_base + "_y.npy")
            np.savetxt(filename_base + "_y.csv", y, delimiter=',')
            plt.plot(x, y, label=dut.dut_identifier, linestyle=linestyles[i%len(linestyles)])
            i = i + 1
        plt.xlabel(common.x_axis_name)
        plt.ylabel(common.y_axis_name)
        plt.grid()
        plt.legend()
        plt.savefig(directory_name + "/" + self.common_list[0].test_identifier + ".pdf")
        # plt.show()
        plt.clf()

class TestStarIdHistogram(SingleTest):
    def parameters(self):
        if self.dut.dut_name == "STAR_TRACKER":
            self.dut.dut_name = "STAR_ID_GRID"
        self.common.test_name = "STAR_ID"
        self.common.test_identifier = "Star ID Histogram"
        self.common.sp_generate_image = 0
        self.common.n_tests = 10000
        self.common.x_axis_name = "Fraction of correctly identified stars"
        self.common.y_axis_name = "Tests"

class MultipleStarIdTests(MultipleTests):
    def measure(self, data):
        acc = np.sum(data, axis=0)
        return acc[0] / acc[2] if acc[2] else 0.0

    def configure_identification_test(self, identifier, x_axis_name):
        if self.dut.dut_name == "STAR_TRACKER":
            self.dut.dut_name = "STAR_ID_GRID"
        self.common.test_name = "STAR_ID"
        self.common.test_identifier = identifier
        self.common.sp_generate_image = 0
        self.common.x_axis_name = x_axis_name
        self.common.y_axis_name = "Percentage of correctly identified stars"

class TestStarIdPosition(MultipleStarIdTests):
    def parameters(self):
        self.configure_identification_test(
            "Star ID Position", "Additive Gaussian noise on position (pixel)")
        self.common.start = 0
        self.common.end = 2
        self.common.steps = 6
    def delta_update(self, value):
        self.common.sp_position_std_dev = value
        self.common.generate_yml("config/common.yml")

class TestStarIdMagnitude(MultipleStarIdTests):
    def __init__(self, *args, flat=False, direction=1, **kwargs):
        if direction not in (-1, 1):
            raise ValueError("Magnitude direction must be 1 or -1.")
        self.flat_magnitude = flat
        self.magnitude_direction = direction
        super().__init__(*args, **kwargs)

    def parameters(self):
        flat_magnitude = getattr(self, "flat_magnitude", False)
        magnitude_direction = getattr(self, "magnitude_direction", 1)
        identifier = "Star ID Magnitude"
        x_axis_name = "Additive Gaussian noise on magnitude (Mv)"
        if flat_magnitude:
            mode = "Increment" if magnitude_direction > 0 else "Decrement"
            identifier += f" Flat {mode}"
            x_axis_name = f"Flat magnitude {mode.lower()} (Mv)"
        self.configure_identification_test(
            identifier, x_axis_name)
        self.common.sp_mag_flat = flat_magnitude
        self.common.sp_mag_direction = magnitude_direction
        self.common.start = 0
        self.common.end = 1.25 if flat_magnitude else 2
        self.common.steps = 6
    def delta_update(self, value):
        self.common.sp_mag_std_dev = value
        self.common.generate_yml("config/common.yml")

class TestStarIdFalseStars(MultipleStarIdTests):
    def parameters(self):
        region_name = next(
            (name for name, value in FALSE_STAR_REGIONS.items() if value == self.common.sp_false_star_region),
            None,
        )
        if region_name is None:
            raise ValueError("Unknown false-star region value: " + str(self.common.sp_false_star_region))
        self.configure_identification_test(
            false_stars_identifier(region_name), "False stars (% of real stars)")
        self.common.start = 0
        self.common.end = 25
        self.common.steps = 6
    def delta_update(self, value):
        self.common.sp_false_stars = int(value)
        self.common.generate_yml("config/common.yml")

class TestStarIdDroppedStars(MultipleStarIdTests):
    def parameters(self):
        self.configure_identification_test(
            "Star ID Dropped Stars", "Number of dropped stars")
        self.common.start = 0
        self.common.end = 5
        self.common.steps = 6
    def delta_update(self, value):
        self.common.sp_dropped_stars = int(value)
        self.common.generate_yml("config/common.yml")

class TestStarTrackerPosition(MultipleTests):
    def parameters(self):
        self.common.test_identifier = "Star Tracker Position"
        self.common.start = 0 # pixels
        self.common.end = 2   # pixels
        self.common.steps = 6
        self.common.x_axis_name = "Additive Gaussian noise on position (pixel)"
        self.common.y_axis_name = "Ratio of correct attitude determination"
    def delta_update(self,value):
        self.common.sp_position_std_dev = value
        self.common.generate_yml("config/common.yml")

class TestStarTrackerPositionRPR(MultipleTests):
    def parameters(self):
        self.common.test_identifier = "Star Tracker Position Reproduction"
        self.common.start = 0 # pixels
        self.common.end = 1   # pixels
        self.common.steps = 6
        self.common.x_axis_name = "Additive Gaussian noise on position (pixel)"
        self.common.y_axis_name = "Ratio of correct attitude determination"
    def delta_update(self,value):
        self.common.sp_position_std_dev = value
        self.common.generate_yml("config/common.yml")
    def plot(self):
        directory_name = "data/" + self.common_list[0].test_identifier
        linestyles = ['-', '--', '-.', ':']
        i = 0
        for common, dut in zip(self.common_list, self.dut_list):
            filename_base = directory_name + "/" + dut.dut_identifier
            x = np.load(filename_base + "_x.npy")
            np.savetxt(filename_base + "_x.csv", x, delimiter=',')
            y = np.load(filename_base + "_y.npy")
            np.savetxt(filename_base + "_y.csv", y, delimiter=',')
            plotted_y = y * 100.0 if common.y_axis_name == "Percentage of correctly identified stars" else y
            plt.plot(x, plotted_y, label=dut.dut_identifier, linestyle=linestyles[i%len(linestyles)])
            i = i + 1
        plt.xlabel(common.x_axis_name)
        plt.ylabel(common.y_axis_name)
        if common.y_axis_name == "Percentage of correctly identified stars":
            axes = plt.gca()
            axes.set_ylim([0, 100])
        axes = plt.gca()
        axes.set_xlim([0,1])
        axes.set_ylim([0.795,1.005])
        plt.grid()
        plt.legend()
        plt.savefig(directory_name + "/" + self.common_list[0].test_identifier + ".pdf")
        plt.show()
        plt.clf()


class TestStarTrackerMagnitude(MultipleTests):
    def parameters(self):
        self.common.test_identifier = "Star Tracker Magnitude"
        self.common.start = 0 # mag
        self.common.end   = 2 # mag
        self.common.steps = 6
        self.common.x_axis_name = "Additive Gaussian noise on magnitude (mag)"
        self.common.y_axis_name = "Ratio of correct attitude determination"
    def delta_update(self,value):
        self.common.sp_mag_std_dev = value
        self.common.generate_yml("config/common.yml")

class TestStarTrackerFalseStars(MultipleTests):
    def parameters(self):
        self.common.test_identifier = "Star Tracker False Stars"
        self.common.start = 0 # percent
        self.common.end   = 25 # percent
        self.common.steps = 6
        self.common.x_axis_name = "False stars (% of real stars)"
        self.common.y_axis_name = "Ratio of correct attitude determination"
    def delta_update(self,value):
        self.common.sp_false_stars = value
        self.common.generate_yml("config/common.yml")

class TestStarTrackerGridSize(MultipleTests):
    def parameters(self):
        self.common.test_identifier = "Star Tracker Grid Size"
        self.common.start = 1
        self.common.end   = 64
        self.common.steps = self.common.end - self.common.start + 1
        self.common.x_axis_name = "Grid size g"
        self.common.y_axis_name = "Ratio of correct attitude determination"
    def delta_update(self,value):
        self.dut.gp_g = value
        self.dut.generate_yml("config/dut.yml")
        subprocess.run(["bin/grid_database"])

class TestStarTrackerFocusDC(MultipleTests):
    def parameters(self):
        self.common.test_identifier = "Star Tracker Focus DC"
        self.common.start = -2 # mm
        self.common.end   = +2 # mm
        self.common.steps = 100
        self.common.x_axis_name = "Change in focal length (mm)"
        self.common.y_axis_name = "Ratio of correct attitude determination"
    def delta_update(self,value):
        self.common.sp_focus_dc = value
        self.common.generate_yml("config/common.yml")

class TestStarTrackerRuntime(SingleTest):
    def parameters(self):
        # self.common.test_identifier = "Star Tracker Runtime"
        self.common.n_tests = 10000
    def plot(self):
        print("{:>20} {:>8} {:>8} {:>8} {:>8}".format("DUT","C", "C_noth", "S_ID", "Att"))
        for dut in self.dut_list:
            directory_name = "data/" + self.common.test_identifier
            filename_base = directory_name + "/" + dut.dut_identifier
            data = np.load(filename_base + ".npy")
            np.savetxt(filename_base + ".csv", data, delimiter=',')
            acc = data.sum(0)
            print("{:>20} {:>8.4f} {:>8.4f} {:>8.4f} {:>8.4f}".format(dut.dut_identifier, acc[0], acc[1], acc[2], acc[3]))

# ==========================================================================

plt.rcParams['lines.linewidth'] = 2
plt.rcParams["font.family"] = "STIXGeneral"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 12
plt.rcParams['legend.fontsize'] = 'medium'
plt.rcParams['figure.titlesize'] = 'large'
plt.rcParams['axes.labelsize'] = 'x-large'
plt.rcParams['xtick.labelsize'] = 'large'
plt.rcParams['ytick.labelsize'] = 'large'
plt.rcParams['figure.autolayout'] = True

# ==========================================================================
