import csv
import json
from pathlib import Path

import numpy as np


FEATURE_DIM = 6
DEFAULT_BASIS_DIMS = [0, 1, 5]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_ROOT = PROJECT_ROOT / "log"


# 直接改这里就行，不需要命令行传参。
# 默认值尽量和 `Train_fc_tcnhf2_adm_comp.py` 当前版本保持一致。
config = {
    "inputs": [
        str(LOG_ROOT / "rbf_episode_logs" / "*.csv"),
    ],
    "parameter_names": ["kx", "ky", "krz", "dx", "dy", "drz"],
    "num_basis": 4,
    "basis_dims": [0, 1, 5],  # 对应 sx, sy, srz
    "min_contact_ratio": 0.05,
    "success_only": False,
    "center_quantile": 0.65,
    "min_width": 0.25,
    "width_scale": 1.0,
    "output_json": None,  # 例如: LOG_ROOT / "rbf_episode_logs" / "rbf_suggestion.json"
}


def expand_input_paths(patterns):
    paths = []
    for pattern in patterns:
        pattern = str(pattern)
        matched = sorted(PROJECT_ROOT.glob(pattern)) if not Path(pattern).is_absolute() else sorted(Path("/").glob(pattern.lstrip("/")))
        if matched:
            paths.extend(matched)
        else:
            path = Path(pattern)
            if path.exists():
                paths.append(path)
    unique_paths = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_paths.append(path)
    return unique_paths


def parse_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_rows(paths):
    rows = []
    for path in paths:
        with path.open("r", newline="", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                row["_source_file"] = str(path)
                rows.append(row)
    return rows


def extract_feature_matrix(rows, prefix):
    matrix = np.zeros((len(rows), FEATURE_DIM), dtype=np.float64)
    for row_idx, row in enumerate(rows):
        for dim in range(FEATURE_DIM):
            matrix[row_idx, dim] = float(row.get(f"{prefix}_{dim}", 0.0))
    return matrix


def robust_width(values, *, min_width, width_scale):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return float(min_width)

    q25 = float(np.quantile(values, 0.25))
    q75 = float(np.quantile(values, 0.75))
    iqr = max(q75 - q25, 0.0)
    q50 = float(np.quantile(values, 0.50))
    width = max(min_width, width_scale * max(iqr, 0.35 * q50))
    return float(width)


def build_suggested_config(rows, *, basis_dims, center_quantile, min_width, width_scale):
    feature_mean = extract_feature_matrix(rows, "rbf_feature_z_mean")
    feature_absmax = extract_feature_matrix(rows, "rbf_feature_z_absmax")

    dominant_dim = np.argmax(feature_absmax, axis=1)
    suggested_widths = np.array(
        [
            robust_width(feature_absmax[:, dim], min_width=min_width, width_scale=width_scale)
            for dim in range(FEATURE_DIM)
        ],
        dtype=np.float64,
    )

    centers = [np.zeros(FEATURE_DIM, dtype=np.float64)]
    widths = [suggested_widths.copy()]

    basis_debug = []
    for dim in basis_dims:
        dominant_mask = dominant_dim == dim
        dominant_values = feature_absmax[dominant_mask, dim]
        fallback_values = feature_absmax[:, dim]
        chosen_values = dominant_values if dominant_values.size > 0 else fallback_values
        center_level = float(np.quantile(chosen_values, center_quantile)) if chosen_values.size > 0 else 0.0
        center = np.zeros(FEATURE_DIM, dtype=np.float64)
        center[dim] = center_level
        centers.append(center)
        widths.append(suggested_widths.copy())
        basis_debug.append(
            {
                "dim": int(dim),
                "center_level": center_level,
                "num_dominant_episodes": int(np.sum(dominant_mask)),
                "dominant_absmax_mean": float(np.mean(dominant_values)) if dominant_values.size > 0 else 0.0,
                "all_absmax_mean": float(np.mean(fallback_values)) if fallback_values.size > 0 else 0.0,
            }
        )

    return {
        "centers": np.asarray(centers, dtype=np.float64),
        "widths": np.asarray(widths, dtype=np.float64),
        "feature_mean": feature_mean,
        "feature_absmax": feature_absmax,
        "basis_debug": basis_debug,
    }


def print_vector_summary(name, values):
    values = np.asarray(values, dtype=np.float64)
    print(
        f"{name:<20} "
        f"mean={np.array2string(np.mean(values, axis=0), precision=3)} | "
        f"p50={np.array2string(np.quantile(values, 0.50, axis=0), precision=3)} | "
        f"p75={np.array2string(np.quantile(values, 0.75, axis=0), precision=3)} | "
        f"max={np.array2string(np.max(values, axis=0), precision=3)}"
    )


def main():
    inputs = config.get("inputs", [])
    basis_dims = list(config.get("basis_dims", DEFAULT_BASIS_DIMS))
    if not basis_dims:
        basis_dims = DEFAULT_BASIS_DIMS
    if any(dim < 0 or dim >= FEATURE_DIM for dim in basis_dims):
        raise ValueError(f"`basis_dims` must be within [0, {FEATURE_DIM - 1}].")

    paths = expand_input_paths(inputs)
    if not paths:
        raise FileNotFoundError(
            f"No CSV files matched `config['inputs']`: {inputs}"
        )

    rows = load_rows(paths)
    if not rows:
        raise RuntimeError("No episode rows found in the provided CSV files.")

    filtered_rows = []
    for row in rows:
        contact_ratio = float(row.get("contact_ratio", 0.0))
        is_success = parse_bool(row.get("is_success", False))
        if contact_ratio < float(config.get("min_contact_ratio", 0.05)):
            continue
        if bool(config.get("success_only", False)) and not is_success:
            continue
        filtered_rows.append(row)

    if not filtered_rows:
        raise RuntimeError(
            "No rows survived filtering. Try lowering `config['min_contact_ratio']` "
            "or setting `config['success_only'] = False`."
        )

    suggestion = build_suggested_config(
        filtered_rows,
        basis_dims=basis_dims,
        center_quantile=float(config.get("center_quantile", 0.65)),
        min_width=float(config.get("min_width", 0.25)),
        width_scale=float(config.get("width_scale", 1.0)),
    )

    feature_mean = suggestion["feature_mean"]
    feature_absmax = suggestion["feature_absmax"]
    centers = suggestion["centers"]
    widths = suggestion["widths"]

    print("RBF 日志分析")
    print(f"files_loaded          = {len(paths)}")
    print(f"episodes_total        = {len(rows)}")
    print(f"episodes_after_filter = {len(filtered_rows)}")
    print(f"basis_dims            = {basis_dims}")
    print(f"parameter_names       = {config.get('parameter_names', [])}")
    print(f"num_basis             = {config.get('num_basis', len(centers))}")
    print(f"success_only          = {bool(config.get('success_only', False))}")
    print(f"min_contact_ratio     = {float(config.get('min_contact_ratio', 0.05)):.3f}")
    print("")

    print_vector_summary("feature_z_mean", feature_mean)
    print_vector_summary("feature_z_absmax", feature_absmax)
    print("")

    for item in suggestion["basis_debug"]:
        print(
            f"basis_dim={item['dim']} | "
            f"center_level={item['center_level']:.3f} | "
            f"dominant_eps={item['num_dominant_episodes']} | "
            f"dominant_absmax_mean={item['dominant_absmax_mean']:.3f} | "
            f"all_absmax_mean={item['all_absmax_mean']:.3f}"
        )
    print("")

    centers_list = np.round(centers, 4).tolist()
    widths_list = np.round(widths, 4).tolist()

    print("建议写回 config 的片段")
    print(json.dumps({"centers": centers_list, "widths": widths_list}, ensure_ascii=False, indent=2))

    output_json = config.get("output_json", None)
    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_files": [str(path) for path in paths],
            "episodes_total": len(rows),
            "episodes_after_filter": len(filtered_rows),
            "basis_dims": basis_dims,
            "parameter_names": list(config.get("parameter_names", [])),
            "num_basis": int(config.get("num_basis", len(centers))),
            "success_only": bool(config.get("success_only", False)),
            "min_contact_ratio": float(config.get("min_contact_ratio", 0.05)),
            "center_quantile": float(config.get("center_quantile", 0.65)),
            "min_width": float(config.get("min_width", 0.25)),
            "width_scale": float(config.get("width_scale", 1.0)),
            "centers": centers_list,
            "widths": widths_list,
            "basis_debug": suggestion["basis_debug"],
        }
        with output_json.open("w", encoding="utf-8") as outfile:
            json.dump(payload, outfile, ensure_ascii=False, indent=2)
        print(f"\n已保存建议配置到: {output_json}")


if __name__ == "__main__":
    main()
