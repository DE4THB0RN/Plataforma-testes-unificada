#!/usr/bin/env python3
"""CLI worker adapter for the MPA star-identification algorithm.

The benchmark runner and the C++ verification platform exchange structured
observations for star identification. This adapter exposes the same contract in a
lightweight JSON form so external implementations can participate in the same
benchmark workflow without changing the rest of the project.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _project_catalog(config=None):
    """Load the same Hipparcos catalog used by the rest of the benchmark."""
    hip_main = ROOT / "hipparcos" / "hip_main.dat"
    hip2 = ROOT / "hipparcos" / "hip2.dat"
    if not hip_main.exists() or not hip2.exists():
        return []

    mag_by_id = {}
    with hip_main.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if len(line) < 50:
                continue
            try:
                hip_id = int(line[8:14].strip())
            except ValueError:
                continue
            mag_text = line[41:46].strip()
            if not mag_text:
                continue
            try:
                mag_by_id[hip_id] = float(mag_text)
            except ValueError:
                continue

    max_mag = float((config or {}).get("max_mag", 6.0))
    catalog = []
    with hip2.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if len(line) < 40:
                continue
            try:
                hip_id = int(line[0:6].strip())
                ra = float(line[15:28].strip())
                de = float(line[29:42].strip())
            except ValueError:
                continue
            mag = mag_by_id.get(hip_id)
            if mag is None or mag > max_mag:
                continue
            x = float(__import__("math").cos(de) * __import__("math").cos(ra))
            y = float(__import__("math").cos(de) * __import__("math").sin(ra))
            z = float(__import__("math").sin(de))
            catalog.append({"id": hip_id, "x": x, "y": y, "z": z, "mag": mag})
    return catalog


def _as_vector(star):
    for key in ("uv_camera", "uv_inertial", "position", "vector"):
        if key in star:
            raw = star[key]
            if isinstance(raw, (list, tuple)) and len(raw) >= 3:
                return np.asarray(raw[:3], dtype=float)
    if {"x", "y", "z"}.issubset(star.keys()):
        return np.asarray([star["x"], star["y"], star["z"]], dtype=float)
    raise ValueError(f"Star payload does not define a usable vector: {star!r}")


def _normalize(v):
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError("Encountered a zero-length vector while normalizing star coordinates.")
    return v / norm


def _write_catalog(path: Path, catalog):
    with path.open("w", encoding="utf-8") as handle:
        for star in catalog:
            vec = _normalize(_as_vector(star))
            mag = float(star.get("mag", star.get("magnitude", 0.0)))
            ident = int(star.get("id", star.get("hip_id", -1)))
            handle.write(f"{vec[0]} {vec[1]} {vec[2]} {mag} {ident}\n")


def _write_observations(path: Path, observations):
    with path.open("w", encoding="utf-8") as handle:
        for idx, star in enumerate(observations):
            vec = _normalize(_as_vector(star))
            mag = float(star.get("mag", star.get("magnitude", 0.0)))
            source = int(star.get("source_index", idx))
            handle.write(f"{vec[0]} {vec[1]} {vec[2]} {mag} {source}\n")


def _read_matches(path: Path):
    matches = []
    if not path.exists():
        return matches
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        parts = stripped.split()
        if len(parts) < 4:
            continue
        try:
            x, y, z, hip_id = map(float, parts[:4])
        except ValueError:
            continue
        matches.append({
            "id": int(hip_id),
            "x": float(x),
            "y": float(y),
            "z": float(z),
        })
    return matches


def _prediction_from_matches(observations, matches):
    predictions = [{"source_index": int(star.get("source_index", idx)), "hip_id": None} for idx, star in enumerate(observations)]
    if not matches:
        return predictions

    observation_vectors = [_normalize(_as_vector(star)) for star in observations]
    for match in matches:
        if not {"x", "y", "z"}.issubset(match.keys()):
            continue
        match_vector = _normalize(np.asarray([float(match["x"]), float(match["y"]), float(match["z"])], dtype=float))
        best_idx = None
        best_distance = None
        for idx, vector in enumerate(observation_vectors):
            distance = float(np.linalg.norm(vector - match_vector))
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_idx = idx
        if best_idx is not None:
            predictions[best_idx]["hip_id"] = int(match.get("id", -1))
    return predictions


def run_mpa(observations, catalog, config, sample_id="mpa-worker-sample"):
    """Execute the repository MPA implementation against a JSON payload."""
    catalog = catalog or _project_catalog(config)
    if not catalog:
        raise ValueError("No Hipparcos catalog available for the MPA worker.")

    with tempfile.TemporaryDirectory(prefix="mpa_worker_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        catalog_file = tmp_root / "catalog.txt"
        obs_file = tmp_root / "observations.txt"
        output_dir = tmp_root
        catalog_npy = tmp_root / "catalog.npy"
        output_file = tmp_root / "0.txt"

        _write_catalog(catalog_file, catalog)
        _write_observations(obs_file, observations)

        angle_tol = float(config.get("angular_tolerance", 0.0005))
        mag_tol = float(config.get("magnitude_tolerance", 6.0))
        max_trials = int(config.get("max_trials", 50))
        min_intersections = int(config.get("min_intersections", 3))

        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "MPA" / "MPA_mag.py"),
                str(catalog_file),
                str(catalog_npy),
                str(angle_tol),
                str(mag_tol),
                str(max_trials),
                str(min_intersections),
                str(obs_file.with_suffix("")),
                str(tmp_root),
                "0",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"MPA worker failed: {proc.stderr or proc.stdout}")

        matches = _read_matches(output_file)
        predictions = _prediction_from_matches(observations, matches)
        return {
            "schema_version": 1,
            "sample_id": sample_id,
            "matches": matches,
            "predictions": predictions,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }


def main():
    parser = argparse.ArgumentParser(description="Run the MPA identifier as a CLI worker.")
    parser.add_argument("--input", required=True, help="JSON payload with observations, catalog and config.")
    parser.add_argument("--output", required=True, help="Destination JSON file.")
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = run_mpa(
        observations=payload.get("observations", []),
        catalog=payload.get("catalog", []),
        config=payload.get("config", {}),
        sample_id=payload.get("sample_id", "mpa-worker-sample"),
    )
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
