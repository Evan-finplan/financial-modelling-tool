"""Portable retirement model inputs and reproducible result snapshots."""

import base64
import binascii
import json
import math


MAX_ARCHIVE_BYTES = 15 * 1024 * 1024
MAX_ARCHIVE_RUNS = 60


def encode_client_archive(input_workbook, runs, preferences):
    payload = {
        "format": "retirement-model-client",
        "version": 1,
        "inputs_xlsx": base64.b64encode(input_workbook).decode("ascii"),
        "runs": runs,
        "preferences": preferences,
    }
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_ARCHIVE_BYTES:
        raise ValueError("The client file is too large.")
    return data


def _valid_input_data(value, depth=0):
    if depth > 5:
        return False
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return len(value) <= 10_000 and all(_valid_input_data(item, depth + 1) for item in value)
    if isinstance(value, dict):
        return len(value) <= 250 and all(_valid_input_data(item, depth + 1) for item in value.values())
    return False


def decode_client_archive(data, *, max_years, max_simulations, max_seed):
    if len(data) > MAX_ARCHIVE_BYTES:
        raise ValueError("The client file is too large.")
    try:
        payload = json.loads(data)
        if not isinstance(payload, dict) or payload.get("format") != "retirement-model-client" or payload.get("version") != 1:
            raise ValueError
        workbook = base64.b64decode(payload["inputs_xlsx"], validate=True)
        runs = payload["runs"]
        preferences = payload["preferences"]
        if not isinstance(runs, dict) or not isinstance(preferences, dict) or len(runs) > MAX_ARCHIVE_RUNS:
            raise ValueError
        scenario_count = 0
        for name, run in runs.items():
            if not name.strip() or len(name) > 200 or not isinstance(run, dict):
                raise ValueError
            seed, scenarios = run["seed"], run["scenarios"]
            if type(seed) is not int or not 0 <= seed <= max_seed or not isinstance(scenarios, dict) or not scenarios:
                raise ValueError
            scenario_count += len(scenarios)
            if scenario_count > MAX_ARCHIVE_RUNS:
                raise ValueError
            for label, inputs in scenarios.items():
                if not label.strip() or not isinstance(inputs, dict) or not _valid_input_data(inputs):
                    raise ValueError
                years, count = inputs.get("projection_years"), inputs.get("number_of_simulations")
                if type(years) is not int or not 1 <= years <= max_years or type(count) is not int or not 1 <= count <= max_simulations:
                    raise ValueError
    except (ValueError, TypeError, KeyError, RecursionError, binascii.Error) as exc:
        raise ValueError("Invalid or unsupported client file.") from exc
    return workbook, runs, preferences
