#!/usr/bin/env python3
"""CLI adapter for the Triangle star-identification algorithm.

This worker accepts the same JSON payload used by the project benchmark and
converts it into the arrays expected by the repository Triangle implementation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TRIANGLE_ROOT = Path(__file__).resolve().parent
if str(TRIANGLE_ROOT) not in sys.path:
    sys.path.insert(0, str(TRIANGLE_ROOT))

import math

import ground
import rpi_core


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
            x = math.cos(de) * math.cos(ra)
            y = math.cos(de) * math.sin(ra)
            z = math.sin(de)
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
    v = np.asarray(v, dtype=float)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError("Encountered a zero-length vector while normalizing star coordinates.")
    return v / norm


def _catalog_pairs(catalog):
    ids = []
    vectors = []
    for star in catalog:
        ids.append(int(star.get("id", star.get("hip_id", -1))))
        vectors.append(_normalize(_as_vector(star)))

    vectors = np.asarray(vectors, dtype=float).T
    if vectors.shape[1] == 0:
        return np.empty((0, 3), dtype=float), np.asarray([], dtype=int)

    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            dot = float(np.clip(np.dot(vectors[:, i], vectors[:, j]), -1.0, 1.0))
            angle = float(np.arccos(dot))
            pairs.append([ids[i], ids[j], angle])
    return np.asarray(pairs, dtype=float), np.asarray(ids, dtype=int)


def _to_observation_matrix(observations):
    vectors = []
    for star in observations:
        vectors.append(_normalize(_as_vector(star)))
    return np.asarray(vectors, dtype=float).T


def run_triangle(observations, catalog, config, sample_id="triangle-worker-sample"):
    """Execute the repository Triangle adapter against a JSON payload."""
    catalog = catalog or _project_catalog(config)
    if not catalog:
        return {"schema_version": 1, "sample_id": sample_id, "matches": [], "predictions": []}

    x_cat = np.asarray([_normalize(_as_vector(star)) for star in catalog], dtype=float).T
    x_obs = np.asarray([_normalize(_as_vector(star)) for star in observations], dtype=float).T

    idx_star_pairs, catalog_ids = _catalog_pairs(catalog)
    if idx_star_pairs.size == 0:
        return {"schema_version": 1, "sample_id": sample_id, "matches": [], "predictions": []}

    isa_thresh = float(config.get("isa_threshold", config.get("angular_tolerance", 0.0008)))
    nmatch = max(1, int(config.get("minimum_matches", config.get("nmatch", 6))))
    watchdog = float(config.get("watchdog_seconds", 60))

    k, m, q, _ = ground.kvector(idx_star_pairs[:, 2])
    q_est, idmatch, nmatches = rpi_core.triangle_isa_id(
        x_obs,
        x_cat,
        idx_star_pairs,
        isa_thresh,
        nmatch,
        k,
        (float(m), float(q)),
        watchdog=watchdog,
        verbose=True,
    )

    matches = []
    predictions = [{"source_index": int(star.get("source_index", idx)), "hip_id": None} for idx, star in enumerate(observations)]
    for idx, star in enumerate(observations):
        catalog_idx = int(idmatch[idx])
        if catalog_idx < 0 or catalog_idx >= len(catalog_ids):
            continue
        match = {
            "source_index": int(star.get("source_index", idx)),
            "id": int(catalog_ids[catalog_idx]),
            "score": float(nmatches) / max(1, len(observations)),
        }
        matches.append(match)
        for prediction in predictions:
            if prediction["source_index"] == match["source_index"]:
                prediction["hip_id"] = int(match["id"])
                break
    return {
        "schema_version": 1,
        "sample_id": sample_id,
        "matches": matches,
        "predictions": predictions,
        "nmatches": int(nmatches),
        "quaternion": q_est.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Run the Triangle identifier as a CLI worker.")
    parser.add_argument("--input", required=True, help="JSON payload with observations, catalog, and config.")
    parser.add_argument("--output", required=True, help="Destination JSON file.")
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = run_triangle(
        observations=payload.get("observations", []),
        catalog=payload.get("catalog", []),
        config=payload.get("config", {}),
        sample_id=payload.get("sample_id", "triangle-worker-sample"),
    )
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
