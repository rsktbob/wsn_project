"""Generate reproducible WSN map datasets for experiments.

Each batch goes into one folder, one subfolder per map
(``data/<B><S><T>_<prefix>/<prefix>01/sensor.csv`` by default), and
``--maps <folder>`` then runs every map in it. Targets remain on the
deterministic grid used by :class:`Problem`, so a map seed controls the
randomly deployed sensor coordinates only.
"""

from __future__ import annotations

import argparse
import json
import random
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from Problem.Problem import Problem

PROJECT_ROOT = Path(__file__).resolve().parent


def geometry_fingerprint(sensor):
    """Identify coordinates independently of sensor ids and CSV formatting."""
    points = np.asarray(sensor, dtype="<f8")
    points = points[np.lexsort((points[:, 1], points[:, 0]))]
    return hashlib.sha256(points.tobytes()).hexdigest()


def write_svg_preview(problem, output_path, dataset_name, seed):
    """Write a dependency-free SVG preview of sensors, targets, and the BS."""
    size = 720
    margin = 48
    scale = (size - 2 * margin) / float(problem.BOUNDARY)

    def point(x, y):
        return margin + float(x) * scale, size - margin - float(y) * scale

    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="720" '
        'viewBox="0 0 720 720">',
        '<rect width="720" height="720" fill="white"/>',
        f'<text x="48" y="28" font-family="sans-serif" font-size="18">'
        f'{dataset_name} (map seed {seed})</text>',
        '<rect x="48" y="48" width="624" height="624" fill="none" '
        'stroke="#666" stroke-width="1"/>',
    ]
    for x, y in problem.target:
        sx, sy = point(x, y)
        elements.append(
            f'<path d="M {sx - 3:.2f} {sy - 3:.2f} L {sx + 3:.2f} {sy + 3:.2f} '
            f'M {sx - 3:.2f} {sy + 3:.2f} L {sx + 3:.2f} {sy - 3:.2f}" '
            'stroke="#d95f02" stroke-width="1.2"/>'
        )
    for x, y in problem.sensor:
        sx, sy = point(x, y)
        elements.append(
            f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="2.4" fill="#1b77b3"/>'
        )
    bsx, bsy = point(*problem.BS)
    elements.append(
        f'<circle cx="{bsx:.2f}" cy="{bsy:.2f}" r="6" fill="#2b8c3e" '
        'stroke="#145522" stroke-width="2"/>'
    )
    elements.append('</svg>')
    output_path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def generate_map(boundary, sensors, targets, map_id, seed, output_root, overwrite=False):
    """Generate one valid map and save its data, preview, and metadata."""
    if boundary <= 6 or not 0 < sensors <= (boundary - 6) ** 2 or targets <= 0:
        raise ValueError("invalid map size for the integer coordinate generator")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", map_id):
        raise ValueError("map id must contain only letters, numbers, _ or -")
    dataset_name = str(map_id)
    dataset_dir = Path(output_root) / dataset_name
    if dataset_dir.exists() and not overwrite:
        raise FileExistsError(f"dataset already exists: {dataset_dir}")
    if dataset_dir.exists() and not dataset_dir.is_dir():
        raise FileExistsError(f"dataset path is not a directory: {dataset_dir}")
    seed = int(seed)
    np.random.seed(seed)
    random.seed(seed)
    problem = Problem(
        B=int(boundary),
        S=int(sensors),
        T=int(targets),
        F=10,
        FILE=None,
    )
    candidate_counts = np.sum(problem.target_sensor_mask, axis=1)
    required = int(problem.DATA_GENERATION_MIN_COVERAGE)
    if int(np.min(candidate_counts)) < required:
        raise RuntimeError(
            f"Problem generated an invalid map for seed {seed}: "
            f"minimum coverage {int(np.min(candidate_counts))} < {required}"
        )

    dataset_dir.mkdir(parents=True, exist_ok=overwrite)
    temporary_csv = dataset_dir / ".sensor.csv.tmp"
    temporary_metadata = dataset_dir / ".metadata.json.tmp"
    temporary_svg = dataset_dir / ".sensor.svg.tmp"

    # Keep the historical CSV shape, including its index column, because
    # Problem.create_map_data reads columns 1 and 2 as x/y coordinates.
    pd.DataFrame(problem.sensor).to_csv(temporary_csv)

    metadata = {
        "dataset": dataset_name,
        "map_id": str(map_id),
        "map_seed": seed,
        "boundary": int(boundary),
        "sensors": int(sensors),
        "targets": int(targets),
        "base_station": [float(value) for value in problem.BS],
        "target_layout": "fixed_grid",
        "sensor_layout": "uniform_random_unique",
        "geometry_sha256": geometry_fingerprint(problem.sensor),
        "numpy_version": np.__version__,
        "rng": "numpy.random.RandomState/MT19937",
        "generation_attempts": int(problem.generation_attempts),
        "minimum_coverage_required": required,
        "validation": "every target has at least three sensor candidates at maximum sensing radius; not a routing proof",
        "coverage_candidates_min": int(np.min(candidate_counts)),
        "coverage_candidates_mean": float(np.mean(candidate_counts)),
    }
    temporary_metadata.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    write_svg_preview(
        problem,
        temporary_svg,
        dataset_name,
        seed,
    )
    # Replace only after all three new files are complete, so generation
    # failures leave the previous dataset intact.
    temporary_csv.replace(dataset_dir / "sensor.csv")
    temporary_metadata.replace(dataset_dir / "metadata.json")
    temporary_svg.replace(dataset_dir / "sensor.svg")
    return dataset_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate reproducible WSN sensor maps into one folder."
    )
    parser.add_argument("--boundary", type=int, default=100)
    parser.add_argument("--sensors", type=int, default=100)
    parser.add_argument("--targets", type=int, default=100)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument(
        "--seed",
        type=int,
        default=1001,
        help="First map seed; subsequent maps use seed + index.",
    )
    parser.add_argument("--prefix", default="MAP",
                        help="Map names are <prefix>01, <prefix>02, ...")
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Folder that receives the maps; pass it to --maps afterwards. "
            "Relative paths are under the project root. "
            "Default: data/<B><S><T>_<prefix>."
        ),
    )
    parser.add_argument("--overwrite", action="store_true",
                        help="Atomically replace generated files in matching map folders.")
    return parser.parse_args(argv)


def resolve_output(args):
    if args.output is None:
        return PROJECT_ROOT / "data" / f"{args.boundary}{args.sensors}{args.targets}_{args.prefix}"
    path = args.output.expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path):
    """Show project files relative to the root, the way --maps accepts them."""
    path = Path(path).absolute()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main(argv=None):
    args = parse_args(argv)
    if args.boundary <= 0 or args.sensors <= 0 or args.targets <= 0:
        raise ValueError("boundary, sensors, and targets must be positive")
    if args.count <= 0:
        raise ValueError("count must be positive")
    output_root = resolve_output(args)
    width = max(2, len(str(args.count)))
    requests = [
        (f"{args.prefix}{index + 1:0{width}d}", args.seed + index)
        for index in range(args.count)
    ]
    # Preflight the whole batch before creating any map.
    for map_id, _ in requests:
        destination = output_root / map_id
        if destination.exists() and not args.overwrite:
            raise FileExistsError(f"map already exists: {destination}")

    generated = []
    fingerprints = set()
    for map_id, map_seed in requests:
        dataset_dir = generate_map(
            args.boundary,
            args.sensors,
            args.targets,
            map_id,
            map_seed,
            output_root,
            overwrite=args.overwrite,
        )
        metadata = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
        if metadata["geometry_sha256"] in fingerprints:
            raise ValueError(f"duplicate coordinates in generated batch: {map_id}")
        fingerprints.add(metadata["geometry_sha256"])
        generated.append(dataset_dir)
    print(f"generated {len(generated)} map(s) in {display_path(output_root)}")
    print("use with: --maps", display_path(output_root))


if __name__ == "__main__":
    main()
