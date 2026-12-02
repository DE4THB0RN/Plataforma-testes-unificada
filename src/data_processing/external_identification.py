#!/usr/bin/env python3
"""Versioned JSON contract for external star-identification workers.

Observations deliberately contain no Hipparcos ID. Ground truth is kept in a
separate field so it can be used by the evaluator without leaking into an
algorithm's input. A prediction is required for every observation; ``hip_id``
is ``None`` when the algorithm did not identify that observation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = 1
SWEEP_NAMES = {"position", "magnitude", "false-stars", "dropped-stars"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{label} must be a JSON object.")
    return value


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool), f"{label} must be an integer.")
    _require(value >= minimum, f"{label} must be >= {minimum}.")
    return value


def _number(value: Any, label: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{label} must be a number.",
    )
    number = float(value)
    _require(math.isfinite(number), f"{label} must be finite.")
    return number


def _vector(value: Any, label: str) -> list[float]:
    _require(isinstance(value, (list, tuple)) and len(value) == 3, f"{label} must contain exactly 3 coordinates.")
    vector = [_number(coordinate, f"{label}[{index}]") for index, coordinate in enumerate(value)]
    _require(any(coordinate != 0.0 for coordinate in vector), f"{label} must not be a zero vector.")
    return vector


def _json_value(value: Any, label: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        _require(math.isfinite(value), f"{label} must contain only finite numbers.")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item, f"{label}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        _require(all(isinstance(key, str) for key in value), f"{label} object keys must be strings.")
        return {key: _json_value(item, f"{label}.{key}") for key, item in value.items()}
    raise ValueError(f"{label} contains a value that cannot be represented in JSON.")


def _star_record(value: Any, label: str, require_hip_id: bool) -> dict[str, Any]:
    record = _mapping(value, label)
    expected = {"source_index", "vector", "magnitude"}
    if require_hip_id:
        expected.add("hip_id")
    allowed = expected | ({"centroid"} if not require_hip_id else set())
    _require(expected.issubset(record) and set(record).issubset(allowed), f"{label} must contain exactly: {', '.join(sorted(expected))}, with optional centroid for observations.")

    output = {
        "source_index": _integer(record["source_index"], f"{label}.source_index"),
        "vector": _vector(record["vector"], f"{label}.vector"),
        "magnitude": _number(record["magnitude"], f"{label}.magnitude"),
    }
    if require_hip_id:
        output["hip_id"] = _integer(record["hip_id"], f"{label}.hip_id")
    if "centroid" in record:
        centroid = record["centroid"]
        _require(isinstance(centroid, (list, tuple)) and len(centroid) == 2, f"{label}.centroid must contain exactly 2 coordinates.")
        output["centroid"] = [
            _number(coordinate, f"{label}.centroid[{index}]")
            for index, coordinate in enumerate(centroid)
        ]
    return output


def validate_sample(value: Any) -> dict[str, Any]:
    """Validate and normalize a single generated test sample."""
    sample = _mapping(value, "sample")
    expected = {"schema_version", "sample_id", "sweep", "parameters", "observations", "truth_stars", "catalog"}
    optional = {"dropped_stars"}
    _require(expected.issubset(sample) and set(sample).issubset(expected | optional), f"sample must contain exactly: {', '.join(sorted(expected))}, with optional dropped_stars metadata.")
    _require(sample["schema_version"] == SCHEMA_VERSION, f"Unsupported schema_version: {sample['schema_version']!r}.")
    _require(isinstance(sample["sample_id"], str) and bool(sample["sample_id"].strip()), "sample.sample_id must be a non-empty string.")

    sweep = _mapping(sample["sweep"], "sample.sweep")
    _require(set(sweep) == {"name", "value"}, "sample.sweep must contain exactly: name, value.")
    _require(sweep["name"] in SWEEP_NAMES, f"Unsupported sweep name: {sweep['name']!r}.")

    if sweep["name"] in {"false-stars", "dropped-stars"}:
        sweep_value = _integer(sweep["value"], "sample.sweep.value")
        if sweep["name"] == "dropped-stars":
            _require(sweep_value <= 5, "sample.sweep.value for dropped-stars must be <= 5.")
    else:
        sweep_value = _number(sweep["value"], "sample.sweep.value")

    parameters = _mapping(sample["parameters"], "sample.parameters")
    normalized_parameters = _json_value(parameters, "sample.parameters")

    _require(isinstance(sample["observations"], list), "sample.observations must be an array.")
    observations = [
        _star_record(item, f"sample.observations[{index}]", require_hip_id=False)
        for index, item in enumerate(sample["observations"])
    ]
    observation_indices = [item["source_index"] for item in observations]
    _require(len(observation_indices) == len(set(observation_indices)), "sample.observations contains duplicate source_index values.")

    _require(isinstance(sample["truth_stars"], list), "sample.truth_stars must be an array.")
    truth_stars = [
        _star_record(item, f"sample.truth_stars[{index}]", require_hip_id=True)
        for index, item in enumerate(sample["truth_stars"])
    ]
    truth_indices = [item["source_index"] for item in truth_stars]
    _require(len(truth_indices) == len(set(truth_indices)), "sample.truth_stars contains duplicate source_index values.")

    _require(isinstance(sample["catalog"], list), "sample.catalog must be an array.")
    catalog = []
    for index, item in enumerate(sample["catalog"]):
        record = _mapping(item, f"sample.catalog[{index}]")
        _require(set(record) == {"hip_id", "vector", "magnitude"}, f"sample.catalog[{index}] must contain exactly: hip_id, vector, magnitude.")
        catalog.append({
            "hip_id": _integer(record["hip_id"], f"sample.catalog[{index}].hip_id"),
            "vector": _vector(record["vector"], f"sample.catalog[{index}].vector"),
            "magnitude": _number(record["magnitude"], f"sample.catalog[{index}].magnitude"),
        })
    catalog_ids = [item["hip_id"] for item in catalog]
    _require(len(catalog_ids) == len(set(catalog_ids)), "sample.catalog contains duplicate hip_id values.")

    result = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample["sample_id"],
        "sweep": {"name": sweep["name"], "value": sweep_value},
        "parameters": normalized_parameters,
        "observations": observations,
        "truth_stars": truth_stars,
        "catalog": catalog,
    }
    if "dropped_stars" in sample:
        result["dropped_stars"] = _integer(sample["dropped_stars"], "sample.dropped_stars")
    return result


def validate_predictions(sample_value: Any, prediction_value: Any) -> dict[str, Any]:
    """Validate worker predictions and require one result per input observation."""
    sample = validate_sample(sample_value)
    prediction = _mapping(prediction_value, "predictions")
    expected = {"schema_version", "sample_id", "predictions"}
    optional = {"runtime_seconds"}
    _require(expected.issubset(prediction) and set(prediction).issubset(expected | optional), "predictions must contain schema_version, sample_id, predictions, and optionally runtime_seconds.")
    _require(prediction["schema_version"] == SCHEMA_VERSION, f"Unsupported prediction schema_version: {prediction['schema_version']!r}.")
    _require(prediction["sample_id"] == sample["sample_id"], "predictions.sample_id does not match the input sample.")
    _require(isinstance(prediction["predictions"], list), "predictions.predictions must be an array.")

    normalized = []
    for index, item in enumerate(prediction["predictions"]):
        record = _mapping(item, f"predictions.predictions[{index}]")
        _require(set(record) == {"source_index", "hip_id"}, f"predictions.predictions[{index}] must contain exactly: source_index, hip_id.")
        hip_id = record["hip_id"]
        normalized.append({
            "source_index": _integer(record["source_index"], f"predictions.predictions[{index}].source_index"),
            "hip_id": None if hip_id is None else _integer(hip_id, f"predictions.predictions[{index}].hip_id"),
        })

    predicted_indices = [item["source_index"] for item in normalized]
    _require(len(predicted_indices) == len(set(predicted_indices)), "predictions contains duplicate source_index values.")
    expected_indices = {item["source_index"] for item in sample["observations"]}
    _require(set(predicted_indices) == expected_indices, "predictions must contain exactly one entry for every observation source_index.")

    result = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample["sample_id"],
        "predictions": normalized,
    }
    if "runtime_seconds" in prediction:
        runtime = _number(prediction["runtime_seconds"], "predictions.runtime_seconds")
        _require(runtime >= 0.0, "predictions.runtime_seconds must be >= 0.")
        result["runtime_seconds"] = runtime
    return result


def score_predictions(sample_value: Any, prediction_value: Any) -> dict[str, Any]:
    """Evaluate a validated prediction set against the sample truth table."""
    sample = validate_sample(sample_value)
    validated = validate_predictions(sample_value, prediction_value)
    truth_by_source = {star["source_index"]: star["hip_id"] for star in sample["truth_stars"]}

    correct = identified = total = 0
    for item in validated["predictions"]:
        hip_id = item["hip_id"]
        if hip_id is not None:
            identified += 1
        if item["source_index"] in truth_by_source:
            total += 1
            if hip_id is not None and hip_id == truth_by_source[item["source_index"]]:
                correct += 1

    false_positive = identified - correct
    result = {
        "sample_id": sample["sample_id"],
        "correct": correct,
        "identified": identified,
        "total": total,
        "false_positive": false_positive,
        "ratio": (correct / total) if total else 0.0,
    }
    if "runtime_seconds" in validated:
        result["runtime_seconds"] = validated["runtime_seconds"]
    return result


def serialize_sample(sample: Any) -> str:
    """Validate a sample and serialize it as deterministic JSON."""
    return json.dumps(validate_sample(sample), sort_keys=True, separators=(",", ":"), allow_nan=False)


def deserialize_sample(payload: str) -> dict[str, Any]:
    """Parse and validate a serialized sample."""
    try:
        value = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid sample JSON: {error.msg}.") from error
    return validate_sample(value)


def write_sample(path: str | Path, sample: Any) -> None:
    """Write a validated sample as UTF-8 JSON."""
    Path(path).write_text(serialize_sample(sample) + "\n", encoding="utf-8")


def read_sample(path: str | Path) -> dict[str, Any]:
    """Read and validate a UTF-8 JSON sample file."""
    return deserialize_sample(Path(path).read_text(encoding="utf-8"))


def validate_batch(value: Any) -> dict[str, Any]:
    """Validate a batch that shares one catalog and configuration across samples."""
    batch = _mapping(value, "batch")
    expected = {"schema_version", "batch_id", "sweep", "parameters", "catalog", "samples"}
    _require(set(batch) == expected, f"batch must contain exactly: {', '.join(sorted(expected))}.")
    _require(batch["schema_version"] == SCHEMA_VERSION, f"Unsupported schema_version: {batch['schema_version']!r}.")
    _require(isinstance(batch["batch_id"], str) and bool(batch["batch_id"].strip()), "batch.batch_id must be a non-empty string.")
    _require(isinstance(batch["samples"], list) and bool(batch["samples"]), "batch.samples must be a non-empty array.")

    template = validate_sample({
        "schema_version": SCHEMA_VERSION,
        "sample_id": "batch-template",
        "sweep": batch["sweep"],
        "parameters": batch["parameters"],
        "observations": [],
        "truth_stars": [],
        "catalog": batch["catalog"],
    })
    sample_ids = []
    normalized_samples = []
    for index, item in enumerate(batch["samples"]):
        sample_record = _mapping(item, f"batch.samples[{index}]")
        required_sample_keys = {"sample_id", "observations", "truth_stars"}
        allowed_sample_keys = required_sample_keys | {"dropped_stars"}
        _require(required_sample_keys.issubset(sample_record) and set(sample_record).issubset(allowed_sample_keys), f"batch.samples[{index}] must contain sample_id, observations, truth_stars, and optionally dropped_stars.")
        sample_id = sample_record["sample_id"]
        _require(isinstance(sample_id, str) and bool(sample_id.strip()), f"batch.samples[{index}].sample_id must be a non-empty string.")
        _require(isinstance(sample_record["observations"], list), f"batch.samples[{index}].observations must be an array.")
        _require(isinstance(sample_record["truth_stars"], list), f"batch.samples[{index}].truth_stars must be an array.")
        observations = [
            _star_record(star, f"batch.samples[{index}].observations[{star_index}]", require_hip_id=False)
            for star_index, star in enumerate(sample_record["observations"])
        ]
        truth_stars = [
            _star_record(star, f"batch.samples[{index}].truth_stars[{star_index}]", require_hip_id=True)
            for star_index, star in enumerate(sample_record["truth_stars"])
        ]
        observation_indices = [star["source_index"] for star in observations]
        truth_indices = [star["source_index"] for star in truth_stars]
        _require(len(observation_indices) == len(set(observation_indices)), f"batch.samples[{index}].observations contains duplicate source_index values.")
        _require(len(truth_indices) == len(set(truth_indices)), f"batch.samples[{index}].truth_stars contains duplicate source_index values.")
        sample_ids.append(sample_id)
        normalized_record = {
            "sample_id": sample_id,
            "observations": observations,
            "truth_stars": truth_stars,
        }
        if "dropped_stars" in sample_record:
            normalized_record["dropped_stars"] = _integer(sample_record["dropped_stars"], f"batch.samples[{index}].dropped_stars")
        normalized_samples.append(normalized_record)
    _require(len(sample_ids) == len(set(sample_ids)), "batch.samples contains duplicate sample_id values.")

    return {
        "schema_version": SCHEMA_VERSION,
        "batch_id": batch["batch_id"],
        "sweep": template["sweep"],
        "parameters": template["parameters"],
        "catalog": template["catalog"],
        "samples": normalized_samples,
    }


def expand_batch(value: Any) -> list[dict[str, Any]]:
    """Return validated individual sample records from a shared-catalog batch."""
    batch = validate_batch(value)
    return [
        validate_sample({
            "schema_version": SCHEMA_VERSION,
            "sample_id": item["sample_id"],
            "sweep": batch["sweep"],
            "parameters": batch["parameters"],
            "observations": item["observations"],
            "truth_stars": item["truth_stars"],
            "catalog": batch["catalog"],
            **({"dropped_stars": item["dropped_stars"]} if "dropped_stars" in item else {}),
        })
        for item in batch["samples"]
    ]


def serialize_batch(batch: Any) -> str:
    """Validate a shared-catalog batch and serialize deterministic JSON."""
    return json.dumps(validate_batch(batch), sort_keys=True, separators=(",", ":"), allow_nan=False)


def deserialize_batch(payload: str) -> dict[str, Any]:
    """Parse and validate a serialized shared-catalog batch."""
    try:
        value = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid batch JSON: {error.msg}.") from error
    return validate_batch(value)


def write_batch(path: str | Path, batch: Any) -> None:
    """Write a validated shared-catalog batch as UTF-8 JSON."""
    Path(path).write_text(serialize_batch(batch) + "\n", encoding="utf-8")


def read_batch(path: str | Path) -> dict[str, Any]:
    """Read and validate a shared-catalog batch file."""
    return deserialize_batch(Path(path).read_text(encoding="utf-8"))


def serialize_predictions(sample: Any, predictions: Any) -> str:
    """Validate worker output for a sample and serialize deterministic JSON."""
    result = validate_predictions(sample, predictions)
    return json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)


def deserialize_predictions(sample: Any, payload: str) -> dict[str, Any]:
    """Parse and validate serialized worker output against its input sample."""
    try:
        value = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid predictions JSON: {error.msg}.") from error
    return validate_predictions(sample, value)


def write_predictions(path: str | Path, sample: Any, predictions: Any) -> None:
    """Write validated worker predictions as UTF-8 JSON."""
    Path(path).write_text(serialize_predictions(sample, predictions) + "\n", encoding="utf-8")


def read_predictions(path: str | Path, sample: Any) -> dict[str, Any]:
    """Read and validate worker predictions against their input sample."""
    return deserialize_predictions(sample, Path(path).read_text(encoding="utf-8"))
