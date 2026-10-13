"""Train every selected algorithm on the same holdout and preserve its pipeline."""
from __future__ import annotations

import math
import time
import warnings as warning_module

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .data_io import MAX_COLUMNS, MAX_FEATURES, MAX_ROWS, column_kind, json_value


ALGORITHMS = {
    "classification": [
        {"id": "logistic_regression", "label": "逻辑回归", "description": "通过输入特征的加权组合估计类别概率。"},
        {"id": "knn", "label": "KNN", "description": "参考最相似的 K 个训练样本进行判断。"},
        {"id": "decision_tree", "label": "决策树", "description": "用一连串条件划分样本并判断类别。"},
        {"id": "random_forest", "label": "随机森林", "description": "综合多棵决策树的判断。"},
        {"id": "extra_trees", "label": "极随机树", "description": "综合具有更多随机划分的多棵树。"},
    ],
    "regression": [
        {"id": "linear_regression", "label": "线性回归", "description": "使用特征的加权组合预测一个数值。"},
        {"id": "knn", "label": "KNN 回归", "description": "参考最相似样本的目标数值。"},
        {"id": "decision_tree", "label": "决策树回归", "description": "按条件划分样本并预测数值。"},
        {"id": "random_forest", "label": "随机森林回归", "description": "综合多棵树的数值预测。"},
        {"id": "extra_trees", "label": "极随机树回归", "description": "综合随机划分树的数值预测。"},
    ],
}


def _bounded_int(value, name, low, high):
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是整数。")
    try:
        number = int(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} 必须是整数。") from exc
    if str(value).strip() not in (str(number), str(float(number))) and not isinstance(value, int):
        raise ValueError(f"{name} 必须是整数。")
    if not low <= number <= high:
        raise ValueError(f"{name} 应在 {low}～{high} 之间。")
    return number


def _normalise_config(frame, config):
    if not isinstance(config, dict):
        raise ValueError("训练配置格式错误。")
    task = config.get("task", "classification")
    if task not in ALGORITHMS:
        raise ValueError("请选择分类或回归任务。")
    target = config.get("target")
    if not isinstance(target, str) or target not in frame.columns:
        raise ValueError("请选择数据中存在的预测目标列。")
    features = config.get("features", [])
    if not isinstance(features, list) or not 1 <= len(features) <= MAX_FEATURES or len(set(features)) != len(features):
        raise ValueError("请选择 1～30 个不同的输入特征。")
    if any(not isinstance(name, str) or name not in frame.columns for name in features):
        raise ValueError("有输入特征不在数据表中。")
    split = config.get("split", "random")
    if split not in ("random", "group", "time"):
        raise ValueError("请选择随机、按组或按时间划分。")
    split_column = config.get("split_column") or None
    if split in ("group", "time") and split_column not in frame.columns:
        raise ValueError("请选择有效的分组或时间列。")
    if target in features or (split_column is not None and split_column in features):
        raise ValueError("预测目标和划分依据不能同时作为输入特征。")
    algorithms = config.get("algorithms", [])
    supported = {item["id"] for item in ALGORITHMS[task]}
    if not isinstance(algorithms, list) or not algorithms or any(item not in supported for item in algorithms):
        raise ValueError("请选择至少一种适用于当前任务的算法。")
    algorithms = list(dict.fromkeys(algorithms))
    try:
        test_size = float(config.get("test_size", .2))
    except (TypeError, ValueError) as exc:
        raise ValueError("测试比例应为 0.1～0.5。") from exc
    if not math.isfinite(test_size) or not .1 <= test_size <= .5:
        raise ValueError("测试比例应为 10%～50%。")
    params = config.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError("算法参数格式错误。")
    params = {"n_estimators": _bounded_int(params.get("n_estimators", 100), "树数量", 10, 200),
              "max_depth": _bounded_int(params.get("max_depth", 5), "最大深度", 1, 20),
              "k": _bounded_int(params.get("k", 5), "K", 1, 200)}
    return {"task": task, "target": target, "features": features, "algorithms": algorithms, "split": split,
            "split_column": split_column, "test_size": test_size, "seed": _bounded_int(config.get("seed", 42), "随机种子", 0, 2**32 - 1),
            "params": params, "deduplicate": bool(config.get("deduplicate", True))}


def _schema(frame, features):
    result = []
    for name in features:
        series = frame[name]
        kind = column_kind(series)
        non_missing = series.dropna()
        default = json_value(non_missing.median()) if kind == "numeric" else (json_value(non_missing.mode().iloc[0]) if len(non_missing) else "")
        result.append({"name": name, "kind": kind, "dtype": str(series.dtype), "examples": [json_value(value) for value in non_missing.unique()[:5]], "default": default})
    return result


def _prepare_features(frame, schema):
    missing = [entry["name"] for entry in schema if entry["name"] not in frame.columns]
    if missing:
        raise ValueError("缺少模型需要的字段：" + "、".join(missing))
    output = frame[[entry["name"] for entry in schema]].copy()
    for entry in schema:
        name = entry["name"]
        if entry["kind"] == "numeric":
            try:
                output[name] = pd.to_numeric(output[name], errors="raise").astype(float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"字段“{name}”应为数字，请去掉单位、文字等内容。") from exc
            values = output[name].to_numpy()
            if np.isinf(values).any():
                raise ValueError(f"字段“{name}”含无穷值，请修正数据。")
        else:
            output[name] = output[name].map(lambda value: np.nan if pd.isna(value) else str(value)).astype(object)
    return output


def _preprocessor(X, schema):
    numeric = [item["name"] for item in schema if item["kind"] == "numeric"]
    categorical = [item["name"] for item in schema if item["kind"] == "categorical"]
    expanded = len(numeric)
    for name in categorical:
        count = X[name].nunique(dropna=True)
        if count > 100:
            raise ValueError(f"字段“{name}”超过 100 个类别，可能是编号或长文本，请取消该特征。")
        expanded += count + 1
    if expanded > 400:
        raise ValueError("类别编码展开后超过 400 个特征，请减少类别字段。")
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="未记录", keep_empty_features=True)), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def _split_indices(data, y, config, notes):
    indices = np.arange(len(data))
    if config["split"] == "group":
        groups = data[config["split_column"]]
        if groups.isna().any() or groups.nunique() < 2:
            raise ValueError("分组字段不能缺失，并且至少需要两个不同的组。")
        splitter = GroupShuffleSplit(n_splits=1, test_size=config["test_size"], random_state=config["seed"])
        train, test = next(splitter.split(data, y, groups=groups.astype(str)))
        notes.append("训练和测试没有共享的组；实际行数比例由组大小决定。")
    elif config["split"] == "time":
        raw = data[config["split_column"]]
        if pd.api.types.is_numeric_dtype(raw):
            ordered = pd.to_numeric(raw, errors="coerce")
            if not np.isfinite(ordered).all():
                raise ValueError("时间字段有缺失或无效数值。")
        else:
            ordered = pd.to_datetime(raw, errors="coerce", utc=True)
        if ordered.isna().any() or ordered.nunique() < 2:
            raise ValueError("时间字段必须可完整解析且包含至少两个时刻。")
        unique = np.sort(ordered.unique())
        cut = max(1, min(len(unique) - 1, int(len(unique) * (1 - config["test_size"]))))
        threshold = unique[cut]
        train = indices[(ordered < threshold).to_numpy()]
        test = indices[(ordered >= threshold).to_numpy()]
        notes.append("较早数据训练、较晚数据测试；同一时刻的记录不会跨训练和测试。")
    else:
        stratify = None
        if config["task"] == "classification":
            counts = y.value_counts()
            n_test = math.ceil(len(data) * config["test_size"])
            if counts.min() < 2 or min(n_test, len(data) - n_test) < len(counts):
                raise ValueError("随机分类划分需要每类至少两条记录，且训练、测试均能覆盖所有类别。请增加数据或调整测试比例。")
            stratify = y
        train, test = train_test_split(indices, test_size=config["test_size"], random_state=config["seed"], stratify=stratify)
    if min(len(train), len(test)) < 2:
        raise ValueError("训练集和测试集都至少需要两条记录，请调整划分方式或增加数据。")
    if config["task"] == "classification":
        if y.iloc[train].nunique() < 2:
            raise ValueError("训练集只有一个类别，请调整划分或增加数据。")
        unseen = set(y.iloc[test]) - set(y.iloc[train])
        if unseen:
            notes.append("测试集中存在训练未出现的类别：" + "、".join(sorted(unseen)) + "；模型无法学习这些类别。")
    return train, test


def _estimator(algorithm, config, n_train):
    classification = config["task"] == "classification"
    params = config["params"]
    seed = config["seed"]
    if algorithm == "knn":
        if params["k"] > n_train:
            raise ValueError(f"K={params['k']} 超过训练样本数 {n_train}，请减小 K。")
        cls = KNeighborsClassifier if classification else KNeighborsRegressor
        return cls(n_neighbors=params["k"], n_jobs=1)
    if algorithm == "decision_tree":
        cls = DecisionTreeClassifier if classification else DecisionTreeRegressor
        return cls(max_depth=params["max_depth"], random_state=seed)
    if algorithm in ("random_forest", "extra_trees"):
        cls = {("random_forest", True): RandomForestClassifier, ("random_forest", False): RandomForestRegressor,
               ("extra_trees", True): ExtraTreesClassifier, ("extra_trees", False): ExtraTreesRegressor}[(algorithm, classification)]
        return cls(n_estimators=params["n_estimators"], max_depth=params["max_depth"], random_state=seed, n_jobs=1)
    if algorithm == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=seed)
    if algorithm == "linear_regression":
        return LinearRegression(n_jobs=1)
    raise ValueError("不支持的算法。")


def _metrics(task, actual, predicted):
    if task == "classification":
        return {"accuracy": float(accuracy_score(actual, predicted)), "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
                "precision_macro": float(precision_score(actual, predicted, average="macro", zero_division=0)),
                "recall_macro": float(recall_score(actual, predicted, average="macro", zero_division=0)),
                "f1_macro": float(f1_score(actual, predicted, average="macro", zero_division=0))}
    return {"mae": float(mean_absolute_error(actual, predicted)), "rmse": float(np.sqrt(mean_squared_error(actual, predicted))), "r2": float(r2_score(actual, predicted))}


def train_models(frame: pd.DataFrame, config: dict, progress=None) -> dict:
    """Fit each model only on train rows; the retained pipeline is the tested one."""
    if not isinstance(frame, pd.DataFrame) or frame.empty or len(frame) > MAX_ROWS or len(frame.columns) > MAX_COLUMNS:
        raise ValueError("数据表为空或超过工作台的数据规模限制。")
    cfg = _normalise_config(frame, config)
    notes = []
    data = frame.copy()
    missing_target = data[cfg["target"]].isna()
    if missing_target.any():
        notes.append(f"已排除 {int(missing_target.sum())} 条目标缺失的记录。")
        data = data.loc[~missing_target]
    if cfg["deduplicate"]:
        duplicates = data.duplicated()
        if duplicates.any():
            notes.append(f"已排除 {int(duplicates.sum())} 条完全重复的记录。")
            data = data.loc[~duplicates]
    if len(data) < 10:
        raise ValueError("清理后至少需要 10 条有效样本。")
    if len(data) < 50:
        notes.append("有效样本少于 50 条，评估结果可能随划分变化较大。")
    y = data[cfg["target"]].copy()
    if cfg["task"] == "classification":
        y = y.astype(str)
        if not 2 <= y.nunique() <= 20:
            raise ValueError("分类任务需要 2～20 个类别，连续数值请使用回归。")
    else:
        try:
            y = pd.to_numeric(y, errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("回归目标必须是数字。") from exc
        if not np.isfinite(y.to_numpy()).all() or y.nunique() < 2:
            raise ValueError("回归目标不能包含无穷值，且需要至少两个不同数值。")
    schema = _schema(data, cfg["features"])
    X = _prepare_features(data, schema)
    train, test = _split_indices(data, y, cfg, notes)
    # Cardinality checks and all learned preprocessing use train rows only.
    prep = _preprocessor(X.iloc[train], schema)
    if progress:
        progress(.05, "数据检查与训练/测试划分完成")
    results = {}
    failures = {}
    for position, algorithm in enumerate(cfg["algorithms"]):
        start = time.perf_counter()
        try:
            from sklearn.base import clone
            pipeline = Pipeline([("preprocess", clone(prep)), ("model", _estimator(algorithm, cfg, len(train)))])
            with warning_module.catch_warnings(record=True) as caught:
                warning_module.simplefilter("always")
                pipeline.fit(X.iloc[train], y.iloc[train])
                train_prediction = pipeline.predict(X.iloc[train])
                test_prediction = pipeline.predict(X.iloc[test])
            for item in caught:
                message = str(item.message)
                if "converg" in message.lower():
                    notes.append(f"{algorithm} 未充分收敛，可调整输入或改用其他算法。")
            result = {"pipeline": pipeline, "train_metrics": _metrics(cfg["task"], y.iloc[train], train_prediction),
                      "test_metrics": _metrics(cfg["task"], y.iloc[test], test_prediction), "seconds": float(time.perf_counter() - start)}
            if cfg["task"] == "classification":
                labels = sorted(set(y))
                result.update({"labels": labels, "confusion_matrix": confusion_matrix(y.iloc[test], test_prediction, labels=labels).tolist()})
            results[algorithm] = result
        except Exception as exc:
            failures[algorithm] = str(exc) or type(exc).__name__
        if progress:
            progress(.05 + .95 * (position + 1) / len(cfg["algorithms"]), f"{algorithm} 训练完成" if algorithm in results else f"{algorithm} 训练失败，继续其他模型")
    # Schema examples/defaults are display hints, not learned transform parameters.
    return {"results": results, "failures": failures, "task": cfg["task"], "target": cfg["target"], "features": cfg["features"],
            "feature_schema": schema, "train_indices": [json_value(value) for value in data.index[train]],
            "test_indices": [json_value(value) for value in data.index[test]], "warnings": list(dict.fromkeys(notes)), "config": cfg,
            "train_rows": len(train), "test_rows": len(test), "usable_rows": len(data)}


def _unique_output_name(existing, proposed):
    result = proposed
    suffix = 2
    while result in existing:
        result = f"{proposed}_{suffix}"
        suffix += 1
    existing.add(result)
    return result


def predict_bundle(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty or len(frame) > MAX_ROWS:
        raise ValueError("请提供 1～20,000 条预测记录。")
    pipeline = bundle.get("pipeline")
    schema = bundle.get("feature_schema")
    if pipeline is None or not schema:
        raise ValueError("模型缺少预测流程或输入规则，请重新训练。")
    X = _prepare_features(frame, schema)
    output = frame.copy()
    existing = set(output.columns)
    prediction_name = _unique_output_name(existing, "wb_prediction")
    predictions = pipeline.predict(X)
    if bundle["task"] == "regression" and not np.isfinite(np.asarray(predictions, dtype=float)).all():
        raise ValueError("模型预测得到无效数值，请检查输入和训练数据。")
    output[prediction_name] = predictions
    if bundle["task"] == "classification" and hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X)
        if not np.isfinite(probabilities).all():
            raise ValueError("模型输出了无效概率，请检查输入数据。")
        for index, label in enumerate(pipeline.classes_):
            probability_name = _unique_output_name(existing, "wb_probability_" + str(label))
            output[probability_name] = probabilities[:, index]
    output.attrs["prediction_column"] = prediction_name
    return output
