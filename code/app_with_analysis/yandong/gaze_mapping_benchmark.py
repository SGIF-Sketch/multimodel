import argparse
import csv
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from multi_backend_gaze_test import (
    STANDARD_TARGETS,
    fit_predictor,
    nearest_target_name,
    predict_screen,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
RUNS_DIR = PROJECT_ROOT / "data" / "eye_tracking" / "multi_backend" / "runs"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "eye_tracking" / "mapping_benchmark" / "runs"


class CustomPredictor:
    def __init__(self, model):
        self.model = model

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        return np.asarray([predict_screen(row, self.model) for row in x], dtype=float)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark gaze-to-screen mapping algorithms on saved runs.")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--run", action="append", default=None, help="Run folder name or run_id. Can be repeated.")
    parser.add_argument("--attention-label", action="append", default=None, help="Filter by run_config attention_label.")
    parser.add_argument("--backends", default="mediapipe,l2cs")
    parser.add_argument("--feature-sets", default="default,all,compact")
    parser.add_argument("--models", default="all")
    parser.add_argument("--max-train-per-target", type=int, default=250)
    parser.add_argument("--min-train-per-target", type=int, default=20)
    parser.add_argument("--random-seed", type=int, default=7)
    parser.add_argument("--rbf-k", type=int, default=6)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-prefix", default=None)
    return parser.parse_args(argv)


def load_run_folders(runs_dir, requested_runs=None, attention_labels=None):
    runs_dir = Path(runs_dir)
    folders = [path for path in runs_dir.iterdir() if path.is_dir()]
    selected = []
    requested = set(requested_runs or [])
    labels = set(attention_labels or [])
    for folder in sorted(folders):
        config_path = folder / "run_config.json"
        if not config_path.exists():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        run_id = config.get("run_id") or folder.name
        if requested and folder.name not in requested and run_id not in requested:
            continue
        if labels and config.get("attention_label") not in labels:
            continue
        json_name = (config.get("files") or {}).get("json") or f"multi_backend_gaze_{run_id}.json"
        json_path = folder / json_name
        if not json_path.exists():
            continue
        selected.append((folder, config, json_path))
    return selected


def transform_features(backend, features, feature_set):
    x = np.asarray(features, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)

    if backend == "mediapipe":
        if feature_set == "default":
            return x[:, [0, 1, 2, 3]]
        if feature_set == "all":
            return x
        if feature_set == "compact":
            avg_x = (x[:, 0] + x[:, 2]) / 2.0
            avg_y = (x[:, 1] + x[:, 3]) / 2.0
            diff_x = x[:, 0] - x[:, 2]
            diff_y = x[:, 1] - x[:, 3]
            return np.column_stack([avg_x, avg_y, diff_x, diff_y])
        if feature_set == "eye_head":
            return x[:, [0, 1, 2, 3, 4, 5, 6, 7]]
    elif backend == "l2cs":
        if feature_set == "default":
            return x[:, [0, 1]]
        if feature_set == "all":
            return x
        if feature_set == "compact":
            return x[:, [0, 1, 2, 3]]
        if feature_set == "angles_bbox":
            return x[:, [0, 1, 2, 3, 4, 5]]
    return None


def valid_feature_sets(backend, requested):
    available = {
        "mediapipe": ["default", "compact", "eye_head", "all"],
        "l2cs": ["default", "compact", "angles_bbox", "all"],
    }.get(backend, ["default", "all"])
    if requested == ["all"]:
        return available
    return [item for item in requested if item in available]


def downsample_training(features, points, target_names, max_per_target, seed):
    if not max_per_target or max_per_target <= 0:
        return np.asarray(features), np.asarray(points), list(target_names)
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for idx, target_name in enumerate(target_names):
        grouped[target_name].append(idx)
    selected = []
    for target_name in sorted(grouped):
        indices = grouped[target_name]
        if len(indices) > max_per_target:
            indices = rng.sample(indices, max_per_target)
        selected.extend(indices)
    selected.sort()
    return np.asarray(features)[selected], np.asarray(points)[selected], [target_names[i] for i in selected]


def extract_backend_data(payload, backend, feature_set, max_train_per_target, seed):
    raw = payload.get("raw_records") or []
    train_features = []
    train_points = []
    train_names = []
    target_counts = Counter()
    test_groups = defaultdict(lambda: {"features": [], "outputs": [], "target": None})
    test_processed = Counter()
    test_invalid = Counter()
    test_reason_counts = Counter()

    for record in raw:
        if record.get("backend") != backend:
            continue
        phase = record.get("phase")
        target_name = record.get("target")
        target_point = (float(record.get("target_x", 0.0)), float(record.get("target_y", 0.0)))
        if phase == "test":
            key = (record.get("round"), record.get("target_index"), target_name, target_point[0], target_point[1])
            test_processed[key] += 1
            if not record.get("valid") or record.get("feature") is None:
                test_invalid[key] += 1
                for reason in record.get("reasons") or ["invalid"]:
                    test_reason_counts[reason] += 1
                continue
            transformed = transform_features(backend, record["feature"], feature_set)
            if transformed is None:
                continue
            test_groups[key]["features"].append(transformed[0])
            test_groups[key]["outputs"].append(record)
            test_groups[key]["target"] = (target_name, target_point[0], target_point[1])
        elif phase == "calibration":
            if not record.get("valid") or record.get("feature") is None:
                continue
            transformed = transform_features(backend, record["feature"], feature_set)
            if transformed is None:
                continue
            train_features.append(transformed[0])
            train_points.append([target_point[0], target_point[1]])
            train_names.append(target_name)
            target_counts[target_name] += 1

    if not train_features:
        return None

    train_features, train_points, train_names = downsample_training(
        train_features,
        train_points,
        train_names,
        max_train_per_target,
        seed,
    )
    trials = []
    for key, group in sorted(test_groups.items()):
        if not group["features"] or group["target"] is None:
            continue
        trials.append(
            {
                "key": key,
                "target": group["target"],
                "features": np.asarray(group["features"], dtype=float),
                "valid_samples": len(group["features"]),
                "processed_samples": int(test_processed[key]),
                "invalid_samples": int(test_invalid[key]),
            }
        )
    return {
        "x_train": np.asarray(train_features, dtype=float),
        "y_train": np.asarray(train_points, dtype=float),
        "target_names": train_names,
        "target_counts": dict(target_counts),
        "trials": trials,
        "test_reason_counts": dict(test_reason_counts),
    }


def build_sklearn_model(model_name, seed):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import BayesianRidge, HuberRegressor, Ridge
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.svm import SVR
    from sklearn.cross_decomposition import PLSRegression

    if model_name == "knn5_distance":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance"))
    if model_name == "knn15_distance":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15, weights="distance"))
    if model_name == "knn45_distance":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=45, weights="distance"))
    if model_name == "ridge_linear":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if model_name == "ridge_poly2":
        return make_pipeline(StandardScaler(), PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=1.0))
    if model_name == "ridge_poly3":
        return make_pipeline(StandardScaler(), PolynomialFeatures(degree=3, include_bias=False), Ridge(alpha=3.0))
    if model_name == "bayesian_poly2":
        return make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, include_bias=False),
            MultiOutputRegressor(BayesianRidge()),
        )
    if model_name == "huber_poly2":
        return make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, include_bias=False),
            MultiOutputRegressor(HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=500)),
        )
    if model_name == "kernel_ridge_rbf":
        return make_pipeline(StandardScaler(), KernelRidge(alpha=0.03, kernel="rbf", gamma=0.5))
    if model_name == "svr_rbf":
        return make_pipeline(StandardScaler(), MultiOutputRegressor(SVR(C=20.0, gamma="scale", epsilon=0.025)))
    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=240,
            min_samples_leaf=4,
            max_features=0.9,
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=320,
            min_samples_leaf=3,
            max_features=1.0,
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "gradient_boosting":
        return MultiOutputRegressor(
            GradientBoostingRegressor(
                n_estimators=180,
                learning_rate=0.035,
                max_depth=2,
                min_samples_leaf=5,
                random_state=seed,
            )
        )
    if model_name == "mlp_small":
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(48, 24),
                activation="tanh",
                alpha=0.002,
                learning_rate_init=0.002,
                max_iter=800,
                random_state=seed,
                early_stopping=True,
                n_iter_no_change=35,
            ),
        )
    if model_name == "pls2":
        return make_pipeline(StandardScaler(), PLSRegression(n_components=2))
    raise ValueError(f"Unknown model: {model_name}")


def available_models(requested):
    all_models = [
        "custom_rbf",
        "custom_ridge",
        "knn5_distance",
        "knn15_distance",
        "knn45_distance",
        "ridge_linear",
        "ridge_poly2",
        "ridge_poly3",
        "bayesian_poly2",
        "huber_poly2",
        "kernel_ridge_rbf",
        "svr_rbf",
        "random_forest",
        "extra_trees",
        "gradient_boosting",
        "mlp_small",
        "pls2",
    ]
    if requested == ["all"]:
        return all_models
    return [name for name in requested if name in all_models]


def fit_model(model_name, x_train, y_train, target_names, args):
    if model_name == "custom_rbf":
        model = fit_predictor(x_train, y_train, target_names, None, method="rbf", rbf_k=args.rbf_k)
        return CustomPredictor(model)
    if model_name == "custom_ridge":
        model = fit_predictor(x_train, y_train, target_names, None, method="ridge", rbf_k=args.rbf_k)
        return CustomPredictor(model)
    estimator = build_sklearn_model(model_name, args.random_seed)
    estimator.fit(x_train, y_train)
    return estimator


def predict_estimator(estimator, x):
    pred = np.asarray(estimator.predict(x), dtype=float)
    if pred.ndim == 1:
        pred = pred.reshape(-1, 2)
    return np.clip(pred[:, :2], 0.0, 1.0)


def evaluate_model(estimator, trials, screen_width, screen_height):
    trial_rows = []
    errors = []
    correct_count = 0
    for trial in trials:
        target_name, target_x, target_y = trial["target"]
        predictions = predict_estimator(estimator, trial["features"])
        pred = np.median(predictions, axis=0)
        nearest, nearest_error = nearest_target_name(pred, STANDARD_TARGETS, screen_width, screen_height)
        tx, ty = target_x * screen_width, target_y * screen_height
        px, py = pred[0] * screen_width, pred[1] * screen_height
        error_px = float(math.hypot(px - tx, py - ty))
        correct = nearest == target_name
        correct_count += int(correct)
        errors.append(error_px)
        trial_rows.append(
            {
                "round": trial["key"][0],
                "target_index": trial["key"][1],
                "target": target_name,
                "nearest": nearest,
                "correct": int(correct),
                "target_x": target_x,
                "target_y": target_y,
                "pred_x": float(pred[0]),
                "pred_y": float(pred[1]),
                "error_px": error_px,
                "nearest_error_px": nearest_error,
                "valid_samples": trial["valid_samples"],
                "processed_samples": trial["processed_samples"],
                "invalid_samples": trial["invalid_samples"],
            }
        )
    return {
        "trial_count": len(trial_rows),
        "hit_rate": correct_count / len(trial_rows) if trial_rows else 0.0,
        "median_error_px": float(np.median(errors)) if errors else None,
        "mean_error_px": float(np.mean(errors)) if errors else None,
        "p75_error_px": float(np.percentile(errors, 75)) if errors else None,
        "max_error_px": float(np.max(errors)) if errors else None,
        "trial_rows": trial_rows,
    }


def write_summary_csv(path, rows):
    fieldnames = [
        "run_id",
        "folder",
        "attention_label",
        "participant_state",
        "backend",
        "feature_set",
        "model",
        "trial_count",
        "hit_rate",
        "median_error_px",
        "mean_error_px",
        "p75_error_px",
        "max_error_px",
        "train_samples",
        "train_min_per_target",
        "train_max_per_target",
        "test_reason_counts",
        "fit_seconds",
        "status",
        "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def write_trial_csv(path, rows):
    fieldnames = [
        "run_id",
        "backend",
        "feature_set",
        "model",
        "round",
        "target_index",
        "target",
        "nearest",
        "correct",
        "target_x",
        "target_y",
        "pred_x",
        "pred_y",
        "error_px",
        "nearest_error_px",
        "valid_samples",
        "processed_samples",
        "invalid_samples",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def write_report(path, rows, sources):
    completed = [row for row in rows if row.get("status") == "ok"]
    by_run_backend = defaultdict(list)
    for row in completed:
        by_run_backend[(row["run_id"], row["backend"])].append(row)

    lines = [
        "# Gaze Mapping Benchmark",
        "",
        "This benchmark trains screen-mapping models on saved calibration samples and evaluates them on saved test trials.",
        "",
        "## Sources Used",
    ]
    for label, url in sources:
        lines.append(f"- [{label}]({url})")
    lines.extend(["", "## Best Results"])
    for key in sorted(by_run_backend):
        best = sorted(
            by_run_backend[key],
            key=lambda row: (
                row["median_error_px"] if row["median_error_px"] is not None else 1e9,
                -row["hit_rate"],
            ),
        )[:5]
        lines.append(f"### {key[0]} / {key[1]}")
        for row in best:
            lines.append(
                f"- `{row['model']}` + `{row['feature_set']}`: "
                f"hit {row['hit_rate'] * 100:.1f}%, median {row['median_error_px']:.1f}px, "
                f"mean {row['mean_error_px']:.1f}px"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    requested_backends = [item.strip() for item in args.backends.split(",") if item.strip()]
    requested_features = [item.strip() for item in args.feature_sets.split(",") if item.strip()]
    requested_models = [item.strip() for item in args.models.split(",") if item.strip()]
    models = available_models(requested_models)
    runs = load_run_folders(args.runs_dir, args.run, args.attention_label)
    if not runs:
        raise RuntimeError("No matching completed runs found.")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_prefix = args.output_prefix or f"gaze_mapping_benchmark_{timestamp}"
    output_base = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR
    output_dir = output_base / output_prefix
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"{output_prefix}_summary.csv"
    trial_path = output_dir / f"{output_prefix}_trials.csv"
    json_path = output_dir / f"{output_prefix}.json"
    report_path = output_dir / "REPORT.md"

    print("=" * 78)
    print("Gaze mapping benchmark")
    print(f"Runs: {len(runs)}")
    print(f"Backends: {requested_backends}")
    print(f"Models: {len(models)}")
    print(f"Output: {output_dir}")
    print("=" * 78)

    summary_rows = []
    all_trial_rows = []
    target_names = [name for name, _, _ in STANDARD_TARGETS]

    for folder, config, json_path_in in runs:
        payload = json.loads(json_path_in.read_text(encoding="utf-8"))
        run_id = config.get("run_id") or folder.name
        screen = payload.get("screen") or {}
        screen_width = int(screen.get("width", 1920))
        screen_height = int(screen.get("height", 1080))

        for backend in requested_backends:
            for feature_set in valid_feature_sets(backend, requested_features):
                data = extract_backend_data(
                    payload,
                    backend,
                    feature_set,
                    args.max_train_per_target,
                    args.random_seed,
                )
                if data is None:
                    continue

                counts = Counter(data["target_names"])
                min_count = min((counts.get(name, 0) for name in target_names), default=0)
                max_count = max((counts.get(name, 0) for name in target_names), default=0)
                if min_count < args.min_train_per_target or not data["trials"]:
                    summary_rows.append(
                        {
                            "run_id": run_id,
                            "folder": folder.name,
                            "attention_label": config.get("attention_label"),
                            "participant_state": config.get("participant_state"),
                            "backend": backend,
                            "feature_set": feature_set,
                            "status": "insufficient_data",
                            "train_samples": len(data["x_train"]),
                            "train_min_per_target": min_count,
                            "train_max_per_target": max_count,
                            "test_reason_counts": json.dumps(data["test_reason_counts"], ensure_ascii=False),
                        }
                    )
                    continue

                for model_name in models:
                    row_base = {
                        "run_id": run_id,
                        "folder": folder.name,
                        "attention_label": config.get("attention_label"),
                        "participant_state": config.get("participant_state"),
                        "backend": backend,
                        "feature_set": feature_set,
                        "model": model_name,
                        "train_samples": len(data["x_train"]),
                        "train_min_per_target": min_count,
                        "train_max_per_target": max_count,
                        "test_reason_counts": json.dumps(data["test_reason_counts"], ensure_ascii=False),
                    }
                    started = time.perf_counter()
                    try:
                        estimator = fit_model(
                            model_name,
                            data["x_train"],
                            data["y_train"],
                            data["target_names"],
                            args,
                        )
                        result = evaluate_model(estimator, data["trials"], screen_width, screen_height)
                        row = {
                            **row_base,
                            "trial_count": result["trial_count"],
                            "hit_rate": result["hit_rate"],
                            "median_error_px": result["median_error_px"],
                            "mean_error_px": result["mean_error_px"],
                            "p75_error_px": result["p75_error_px"],
                            "max_error_px": result["max_error_px"],
                            "fit_seconds": time.perf_counter() - started,
                            "status": "ok",
                        }
                        summary_rows.append(row)
                        for trial in result["trial_rows"]:
                            all_trial_rows.append(
                                {
                                    "run_id": run_id,
                                    "backend": backend,
                                    "feature_set": feature_set,
                                    "model": model_name,
                                    **trial,
                                }
                            )
                        print(
                            f"[OK] {run_id} {backend:10s} {feature_set:10s} {model_name:18s} "
                            f"hit={result['hit_rate'] * 100:5.1f}% med={result['median_error_px']:7.1f}px"
                        )
                    except Exception as exc:
                        summary_rows.append(
                            {
                                **row_base,
                                "fit_seconds": time.perf_counter() - started,
                                "status": "error",
                                "error": str(exc),
                            }
                        )
                        print(f"[ERR] {run_id} {backend} {feature_set} {model_name}: {exc}")

    sources = [
        ("WebGazer.js", "https://github.com/brownhci/webgazer"),
        ("WebGazer paper", "https://www.ijcai.org/Proceedings/16/Papers/540.pdf"),
        ("GazeFollower", "https://github.com/ganchengzhu/gazefollower"),
        ("OpenFace", "https://github.com/TadasBaltrusaitis/OpenFace"),
        ("MPIIGaze PyTorch demo", "https://github.com/hysts/pytorch_mpiigaze_demo"),
    ]
    write_summary_csv(summary_path, summary_rows)
    write_trial_csv(trial_path, all_trial_rows)
    write_report(report_path, summary_rows, sources)
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
        "sources": sources,
        "summary": summary_rows,
        "trial_rows_path": str(trial_path),
        "summary_csv_path": str(summary_path),
        "report_path": str(report_path),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 78)
    print(f"[SAVED] {summary_path}")
    print(f"[SAVED] {trial_path}")
    print(f"[SAVED] {json_path}")
    print(f"[SAVED] {report_path}")


if __name__ == "__main__":
    main()
