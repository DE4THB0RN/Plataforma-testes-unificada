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
import hashlib
import os
import shutil
import tempfile

import ground
import rpi_core

CACHE_VERSION = 1
CACHE_DIR = Path(os.environ.get("TRIANGLE_CACHE_DIR", TRIANGLE_ROOT / ".cache"))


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


def _catalog_arrays(catalog):
    ids = np.asarray([int(s.get("id", s.get("hip_id", -1))) for s in catalog], dtype=np.int64)
    x_cat = np.asarray([_normalize(_as_vector(s)) for s in catalog], dtype=float).T
    return ids, x_cat


def _fast_kvector(values):
    m, q, sorted_cat = rpi_core.kvec_values(values)
    nrow = len(sorted_cat)
    k = np.ones(nrow, dtype=int)
    k[0] = 1
    k[-1] = nrow
    if nrow > 2:
        x = np.arange(1, nrow - 1, dtype=int)
        z = m * (x + 1) + q
        k[1:-1] = np.minimum(np.searchsorted(sorted_cat[:, 1], z, side="right"), nrow - 1)
    return k, m, q, sorted_cat



def _catalog_pairs(x_cat):
    n = x_cat.shape[1]
    if n < 2:
        return np.empty((0, 4), dtype=float),np.empty(0, dtype=int), 0.0, 0.0
    ii, jj = np.triu_indices(n, k=1)
    ang = np.empty(ii.size, dtype=float)
    pos = 0
    for i in range (n - 1):
        dots = np.clip(x_cat[:, i + 1:].T @ x_cat[:, i], -1.0, 1.0)
        ang[pos:pos + dots.size] = np.arccos(dots)
        pos += dots.size

    k, m, q, sorted_cat = _fast_kvector(ang) # Extremely slow, but hopefully only runs once per catalogue
    pairs = np.empty((ii.size, 4), dtype=float)
    pairs[:, 0] = ii # Position in catalogue
    pairs[:, 1] = jj
    pairs[:, 2:] = sorted_cat # Original index ordered by angle
    
    return pairs, k, float(m), float(q)


def _build_cache(catalog):
    ids, x_cat = _catalog_arrays(catalog)
    pairs, k, m, q = _catalog_pairs(x_cat)
    return {"ids": ids, "x_cat": x_cat, "pairs": pairs, "k": k, "mq": np.asarray([m, q], dtype=float)}

def _cache_key(catalog, config):
    h = hashlib.sha1()
    h.update(f"triangle-cache-v{CACHE_VERSION}".encode())
    if catalog:
        ids, x_cat = _catalog_arrays(catalog)
        h.update(ids.tobytes())
        h.update(np.ascontiguousarray(x_cat).tobytes())
    else:
        h.update(f"max_mag={float((config or {}).get('max_mag', 6.0))}".encode())
        for name in ("hip_main.dat", "hip2.dat"):
            p = ROOT / "hipparcos" / name
            st = p.stat() if p.exists() else None
            h.update(f"{name}:{st.st_size if st else -1}:{st.st_mtime_ns if st else -1}".encode())
    return h.hexdigest()[:16]


def _load_cache(key):
    d = CACHE_DIR / key
    try:
        return {
            "ids": np.load(d / "ids.npy"),
            "x_cat": np.load(d / "x_cat.npy"),
            "pairs": np.load(d / "pairs.npy", mmap_mode="r"),
            "k": np.load(d / "k.npy"),
            "mq": np.load(d / "mq.npy"),
        }
    except (OSError, ValueError):
        return None


def _save_cache(key, data):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=CACHE_DIR, prefix=f".{key}."))
    try:
        for name, arr in data.items():
            np.save(tmp / f"{name}.npy", arr)
        try:
            os.replace(tmp, CACHE_DIR / key)
        except OSError:
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _to_observation_matrix(observations):
    vectors = []
    for star in observations:
        vectors.append(_normalize(_as_vector(star)))
    return np.asarray(vectors, dtype=float).T



def run_triangle(observations, catalog, config, sample_id="triangle-worker-sample"):
    """Execute the repository Triangle adapter against a JSON payload."""

    if not observations:
        return {"schema_version": 1, "sample_id": sample_id, "matches": [], "predictions": [], "nmatches": 0}
    
    catalog = catalog or None
    key = _cache_key(catalog, config)
    cache = _load_cache(key)
    if cache is None:
        catalog = catalog or _project_catalog(config)
        if not catalog:
            return {"schema_version": 1, "sample_id": sample_id, "matches": [], "predictions": []}
        cache = _build_cache(catalog)
        _save_cache(key, cache)


    x_cat = cache["x_cat"]
    catalog_ids = cache["ids"]
    idx_star_pairs = cache["pairs"]
    k = cache["k"]
    m, q = float(cache["mq"][0]), float(cache["mq"][1])
    if idx_star_pairs.size == 0:
        return {"schema_version": 1, "sample_id": sample_id, "matches": [], "predictions": []}

    x_obs = np.asarray([_normalize(_as_vector(star)) for star in observations], dtype=float).T

    isa_thresh = float(config.get("isa_threshold", config.get("angular_tolerance", 0.0008)))
    nmatch = max(1, int(config.get("minimum_matches", config.get("nmatch", 6))))
    watchdog = float(config.get("watchdog_seconds", 60))

    q_est, idmatch, nmatches = rpi_core.triangle_isa_id(
        x_obs,
        x_cat,
        idx_star_pairs,
        isa_thresh,
        nmatch,
        k,
        (m, q),
        watchdog=watchdog,
        verbose=True,
    )

    idmatch = np.asarray(idmatch).reshape(-1).astype(int)
    if nmatches < 1 or not np.all(np.isfinite(q_est)):
        idmatch = np.full(len(observations), -1, dtype=int)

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
