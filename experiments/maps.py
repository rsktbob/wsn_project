"""Loading the map folders an experiment runs over."""

import json
import re
from pathlib import Path

from experiments import PROJECT_ROOT
from experiments.config import EXPERIMENT_PRESET


def parse_file_name(value):
    if value is None:
        return None
    if str(value).lower() in ("", "none", "null"):
        return None
    return value


def default_map_spec():
    """Return the historical single-map experiment configuration.

    Only reached when a caller passes no map folder at all; ``--maps`` always
    supplies one, so this is a fallback for direct library use and tests.
    """
    return {
        "name": Path(str(EXPERIMENT_PRESET["file"])).name,
        "file": parse_file_name(EXPERIMENT_PRESET["file"]),
        "boundary": int(EXPERIMENT_PRESET["boundary"]),
        "sensors": int(EXPERIMENT_PRESET["sensors"]),
        "targets": int(EXPERIMENT_PRESET["targets"]),
        "full_energy": float(EXPERIMENT_PRESET["full_energy"]),
        "map_seed": None,
    }


def natural_key(path):
    return [int(part) if part.isdigit() else part
            for part in re.split(r"(\d+)", path.name)]


def load_map_specs(path):
    """Collect every map folder under ``path``, sorted by folder name
    (numbers compared as numbers, so MAP2 comes before MAP10).

    A map folder holds ``sensor.csv`` and ``metadata.json``; the metadata
    supplies boundary, sensors, targets and map_seed. ``path`` may also be a
    single map folder, which then runs on its own.
    """
    if path is None:
        return [default_map_spec()]
    root = Path(path).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    if not root.is_dir():
        raise FileNotFoundError(f"map folder does not exist: {root}")
    if (root / "sensor.csv").is_file():
        map_dirs = [root]
    else:
        map_dirs = sorted(
            (child for child in root.iterdir() if (child / "sensor.csv").is_file()),
            key=natural_key,
        )
    if not map_dirs:
        raise ValueError(f"no map folders (with sensor.csv) under {root}")

    specs = []
    for map_dir in map_dirs:
        metadata_path = map_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"map has no metadata.json: {map_dir}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        try:
            file_path = str(map_dir.relative_to(PROJECT_ROOT))
        except ValueError:
            file_path = str(map_dir)
        spec = {
            "name": map_dir.name,
            "file": file_path,
            "boundary": int(metadata["boundary"]),
            "sensors": int(metadata["sensors"]),
            "targets": int(metadata["targets"]),
            "full_energy": float(
                metadata.get("full_energy", EXPERIMENT_PRESET["full_energy"])
            ),
            "map_seed": metadata.get("map_seed"),
            "geometry_sha256": metadata.get("geometry_sha256"),
        }
        if min(spec["boundary"], spec["sensors"], spec["targets"]) <= 0:
            raise ValueError(f"{metadata_path}: dimensions must be positive")
        specs.append(spec)
    return specs


def current_map_spec(args):
    return getattr(args, "_current_map", default_map_spec())
