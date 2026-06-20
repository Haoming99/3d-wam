from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np


def flatten_numeric(value: dict[str, Any], prefix: str = "") -> dict[str, float]:
    result: dict[str, float] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(flatten_numeric(item, name))
        elif isinstance(item, (int, float, np.number)) and not isinstance(item, bool):
            numeric = float(item)
            if math.isfinite(numeric):
                result[name] = numeric
    return result


def summarize_records(records: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    grouped_by_task: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        camera = record["camera"]
        grouped[camera].append(record)
        grouped_by_task[(camera, record["task"])].append(record)

    return {
        "num_records": len(records),
        "by_camera": {camera: _summarize_group(items) for camera, items in sorted(grouped.items())},
        "by_camera_and_task": {
            camera: {
                task: _summarize_group(grouped_by_task[(camera, task)])
                for _, task in sorted(key for key in grouped_by_task if key[0] == camera)
            }
            for camera in sorted(grouped)
        },
    }


def _summarize_group(records: list[dict]) -> dict:
    values: dict[str, list[float]] = defaultdict(list)
    for record in records:
        flattened = flatten_numeric(
            {
                "depth": record.get("depth", {}),
                "pose": record.get("pose", {}),
                "intrinsics": record.get("intrinsics", {}),
                "runtime": record.get("runtime", {}),
            }
        )
        for key, value in flattened.items():
            values[key].append(value)

    metrics = {}
    for key, items in sorted(values.items()):
        array = np.asarray(items, dtype=np.float64)
        metrics[key] = {
            "mean": float(np.mean(array)),
            "median": float(np.median(array)),
            "std": float(np.std(array)),
            "count": int(len(array)),
        }
    return {"num_records": len(records), "metrics": metrics}
