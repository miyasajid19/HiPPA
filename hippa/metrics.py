from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2 or np.allclose(y_true, y_true[0]) or np.allclose(y_pred, y_pred[0]):
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return 0.0
    rank_true = pd.Series(y_true).rank(method="average").to_numpy()
    rank_pred = pd.Series(y_pred).rank(method="average").to_numpy()
    return pearson_corr(rank_true, rank_pred)


def quadratic_weighted_kappa(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_rating: int | None = None,
    max_rating: int | None = None,
) -> float:
    if y_true.size == 0:
        return 0.0

    y_true_int = np.rint(y_true).astype(int)
    y_pred_int = np.rint(y_pred).astype(int)

    if min_rating is None:
        min_rating = int(min(y_true_int.min(), y_pred_int.min()))
    if max_rating is None:
        max_rating = int(max(y_true_int.max(), y_pred_int.max()))

    num_ratings = max_rating - min_rating + 1
    if num_ratings <= 1:
        return 1.0

    conf_mat = np.zeros((num_ratings, num_ratings), dtype=np.float64)
    for true_value, pred_value in zip(y_true_int, y_pred_int, strict=True):
        conf_mat[true_value - min_rating, pred_value - min_rating] += 1.0

    true_hist = conf_mat.sum(axis=1)
    pred_hist = conf_mat.sum(axis=0)
    expected = np.outer(true_hist, pred_hist) / max(conf_mat.sum(), 1.0)

    weights = np.zeros_like(conf_mat)
    for i in range(num_ratings):
        for j in range(num_ratings):
            weights[i, j] = ((i - j) ** 2) / ((num_ratings - 1) ** 2)

    numerator = float(np.sum(weights * conf_mat))
    denominator = float(np.sum(weights * expected))
    if denominator == 0.0:
        return 0.0
    return float(1.0 - numerator / denominator)


def evaluate_columns(
    frame: pd.DataFrame,
    target_columns: dict[str, str],
    group_column: str = "age_group",
) -> dict[str, dict[str, object]]:
    report: dict[str, dict[str, object]] = {}
    for target_column, prediction_column in target_columns.items():
        subset = frame[[target_column, prediction_column, group_column]].dropna()
        y_true = subset[target_column].to_numpy(dtype=np.float64)
        y_pred = subset[prediction_column].to_numpy(dtype=np.float64)
        metrics = {
            "mse": mean_squared_error(y_true, y_pred),
            "pearson": pearson_corr(y_true, y_pred),
            "spearman": spearman_corr(y_true, y_pred),
        }
        if "completeness" not in target_column:
            metrics["qwk"] = quadratic_weighted_kappa(y_true, y_pred)

        by_group: dict[str, dict[str, float]] = {}
        for group_value, group_frame in subset.groupby(group_column):
            group_true = group_frame[target_column].to_numpy(dtype=np.float64)
            group_pred = group_frame[prediction_column].to_numpy(dtype=np.float64)
            by_group[str(group_value)] = {
                "mse": mean_squared_error(group_true, group_pred),
                "pearson": pearson_corr(group_true, group_pred),
                "spearman": spearman_corr(group_true, group_pred),
            }
        report[target_column] = {"overall": metrics, "by_group": by_group}
    return report


def write_metrics(report: dict[str, object], output_path: str | Path) -> None:
    Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
