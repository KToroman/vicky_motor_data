#!/usr/bin/env python3
"""Inspect MATLAB dataset structures and emit a JSON summary.

Usage:
    python scripts/inspect_matlab_dataset.py \
      --output experiments/matlab_structure_summary.json \
      /path/to/struct_rs_R1.mat /path/to/struct_r1b_R1.mat
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy.io import loadmat
except Exception as exc:  # pragma: no cover - import-time environment issue
    raise SystemExit(
        "scipy is required to inspect MATLAB .mat files. "
        "Install it first (e.g. `uv add scipy`), then re-run this script."
    ) from exc

try:
    import h5py
except Exception as exc:
    raise SystemExit("h5py is required to inspect MATLAB v7.3 .mat files. ") from exc


@dataclass
class InspectConfig:
    max_depth: int = 4
    max_object_items: int = 5


def _is_mat_struct(value: Any) -> bool:
    return hasattr(value, "_fieldnames") and isinstance(
        getattr(value, "_fieldnames"), list
    )


def _shape_hint(shape: tuple[int, ...]) -> dict[str, bool]:
    run_axis_10 = any(dim == 10 for dim in shape)
    channel_axis_11 = any(dim == 11 for dim in shape)
    plausible_time_axis = any(dim >= 256 for dim in shape)
    return {
        "contains_run_axis_10": run_axis_10,
        "contains_channel_axis_11": channel_axis_11,
        "contains_plausible_time_axis_ge_256": plausible_time_axis,
    }


def _summarize_ndarray(value: np.ndarray, path: str) -> dict[str, Any]:
    size_value = getattr(value, "size", 0)
    summary: dict[str, Any] = {
        "path": path,
        "kind": "ndarray",
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "ndim": value.ndim,
        "size": int(size_value) if size_value is not None else 0,
    }
    summary.update(_shape_hint(value.shape))
    return summary


def _summarize_h5_dataset(value: h5py.Dataset, path: str) -> dict[str, Any]:
    shape = tuple(int(dim) for dim in value.shape)
    size_value = getattr(value, "size", 0)
    summary: dict[str, Any] = {
        "path": path,
        "kind": "h5py_dataset",
        "shape": list(shape),
        "dtype": str(value.dtype),
        "ndim": len(shape),
        "size": int(size_value) if size_value is not None else 0,
    }
    summary.update(_shape_hint(shape))
    if "MATLAB_class" in value.attrs:
        matlab_class = value.attrs["MATLAB_class"]
        if isinstance(matlab_class, bytes):
            matlab_class = matlab_class.decode("utf-8", errors="replace")
        summary["matlab_class"] = str(matlab_class)
    return summary


def _to_serializable_scalar(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _walk(value: Any, path: str, cfg: InspectConfig, depth: int) -> dict[str, Any]:
    if depth > cfg.max_depth:
        return {"path": path, "kind": "max_depth_reached"}

    if _is_mat_struct(value):
        fields = list(getattr(value, "_fieldnames") or [])
        children = []
        for name in fields:
            child = getattr(value, name)
            children.append(_walk(child, f"{path}.{name}", cfg, depth + 1))
        return {
            "path": path,
            "kind": "mat_struct",
            "field_count": len(fields),
            "fields": fields,
            "children": children,
        }

    if isinstance(value, dict):
        keys = [k for k in value.keys() if not str(k).startswith("__")]
        children = [_walk(value[k], f"{path}.{k}", cfg, depth + 1) for k in keys]
        return {
            "path": path,
            "kind": "dict",
            "key_count": len(keys),
            "keys": [str(k) for k in keys],
            "children": children,
        }

    if isinstance(value, np.ndarray):
        base = _summarize_ndarray(value, path)

        if value.dtype == object and value.size > 0:
            sample_children = []
            for i, item in enumerate(value.flat[: cfg.max_object_items]):
                sample_children.append(_walk(item, f"{path}[{i}]", cfg, depth + 1))
            base["object_samples"] = sample_children

        return base

    if isinstance(value, h5py.Group):
        children = []
        keys = [k for k in value.keys() if k != "#refs#"]
        for key in keys:
            children.append(_walk(value[key], f"{path}.{key}", cfg, depth + 1))
        result: dict[str, Any] = {
            "path": path,
            "kind": "h5py_group",
            "key_count": len(keys),
            "keys": keys,
            "children": children,
        }
        if "MATLAB_class" in value.attrs:
            matlab_class = value.attrs["MATLAB_class"]
            if isinstance(matlab_class, bytes):
                matlab_class = matlab_class.decode("utf-8", errors="replace")
            result["matlab_class"] = str(matlab_class)
        return result

    if isinstance(value, h5py.Dataset):
        return _summarize_h5_dataset(value, path)

    if isinstance(value, (list, tuple)):
        children = []
        for i, item in enumerate(value[: cfg.max_object_items]):
            children.append(_walk(item, f"{path}[{i}]", cfg, depth + 1))
        return {
            "path": path,
            "kind": type(value).__name__,
            "length": len(value),
            "sample_children": children,
        }

    if np.isscalar(value):
        return {
            "path": path,
            "kind": "scalar",
            "value_type": type(value).__name__,
            "value": _to_serializable_scalar(value),
        }

    return {
        "path": path,
        "kind": type(value).__name__,
        "repr": repr(value)[:200],
    }


def _collect_array_leaves(node: dict[str, Any], out: list[dict[str, Any]]) -> None:
    if node.get("kind") in {"ndarray", "h5py_dataset"}:
        out.append(
            {
                "path": node.get("path"),
                "shape": node.get("shape"),
                "dtype": node.get("dtype"),
                "contains_run_axis_10": node.get("contains_run_axis_10", False),
                "contains_channel_axis_11": node.get("contains_channel_axis_11", False),
                "contains_plausible_time_axis_ge_256": node.get(
                    "contains_plausible_time_axis_ge_256", False
                ),
            }
        )

    for child in node.get("children", []):
        _collect_array_leaves(child, out)
    for child in node.get("sample_children", []):
        _collect_array_leaves(child, out)
    for child in node.get("object_samples", []):
        _collect_array_leaves(child, out)


def inspect_mat_file(file_path: Path, cfg: InspectConfig) -> dict[str, Any]:
    try:
        mat = loadmat(file_path, struct_as_record=False, squeeze_me=False)
    except NotImplementedError:
        with h5py.File(file_path, "r") as h5file:
            public_keys = [k for k in h5file.keys() if k != "#refs#"]
            root = {k: h5file[k] for k in public_keys}
            tree = _walk(root, "root", cfg, depth=0)

            array_leaves: list[dict[str, Any]] = []
            _collect_array_leaves(tree, array_leaves)

            return {
                "file": str(file_path),
                "backend": "hdf5",
                "top_level_keys": public_keys,
                "tree": tree,
                "array_leaves": array_leaves,
            }

    public_keys = [k for k in mat.keys() if not k.startswith("__")]

    root = {k: mat[k] for k in public_keys}
    tree = _walk(root, "root", cfg, depth=0)

    array_leaves: list[dict[str, Any]] = []
    _collect_array_leaves(tree, array_leaves)

    return {
        "file": str(file_path),
        "backend": "scipy",
        "top_level_keys": public_keys,
        "tree": tree,
        "array_leaves": array_leaves,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect MATLAB .mat dataset structures"
    )
    parser.add_argument(
        "mat_files", nargs="+", type=Path, help="Input MATLAB .mat files"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/matlab_structure_summary.json"),
        help="Output JSON summary path",
    )
    parser.add_argument(
        "--max-depth", type=int, default=4, help="Recursion depth limit"
    )
    parser.add_argument(
        "--max-object-items",
        type=int,
        default=5,
        help="Max sampled elements for object arrays/lists",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = InspectConfig(
        max_depth=args.max_depth, max_object_items=args.max_object_items
    )

    files = [p.resolve() for p in args.mat_files]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise SystemExit(f"Missing input files: {missing}")

    results = [inspect_mat_file(path, cfg) for path in files]

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_payload = {
        "generated_by": "scripts/inspect_matlab_dataset.py",
        "max_depth": cfg.max_depth,
        "max_object_items": cfg.max_object_items,
        "files": results,
    }
    output_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")

    print(f"Wrote summary to: {output_path}")
    for item in results:
        print(f"- {item['file']}")
        print(f"  top-level keys: {item['top_level_keys']}")
        print(f"  array leaf count: {len(item['array_leaves'])}")


if __name__ == "__main__":
    main()
