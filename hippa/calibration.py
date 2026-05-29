from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CALIBRATOR_FILENAME = "phone_calibrator.joblib"

RIDGE_CATEGORICAL_FEATURES = [
    "phone_symbol",
    "phone_symbol_clean",
    "age_group",
    "gender",
    "word_text",
]
TREE_CATEGORICAL_FEATURES = [
    "phone_symbol",
    "phone_symbol_clean",
    "age_group",
    "gender",
]
NUMERIC_FEATURES = [
    "pred_clip",
    "pred_sq",
    "utt_pred_mean",
    "utt_pred_std",
    "word_pred_mean",
    "word_pred_std",
    "pred_center_utt",
    "pred_center_word",
    "word_len_chars",
    "phone_stress_digit",
    "is_vowel",
    "is_first_phone",
    "phone_index_float",
    "word_index_float",
    "word_phone_count",
    "rel_phone_index",
    "rel_word_index",
    "pred_word_accuracy",
    "pred_word_stress",
    "pred_word_total",
    "pred_sentence_accuracy",
    "pred_sentence_completeness",
    "pred_sentence_fluency",
    "pred_sentence_prosodic",
    "pred_sentence_total",
]


@dataclass(slots=True)
class PhoneScoreCalibrator:
    ridge_pipeline: Pipeline
    tree_pipeline: Pipeline
    tree_weight: float = 0.65

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        features = build_phone_calibration_features(frame)
        ridge_prediction = self.ridge_pipeline.predict(features[RIDGE_CATEGORICAL_FEATURES + NUMERIC_FEATURES])
        tree_prediction = self.tree_pipeline.predict(features[TREE_CATEGORICAL_FEATURES + NUMERIC_FEATURES])
        calibrated = (1.0 - self.tree_weight) * ridge_prediction + self.tree_weight * tree_prediction
        return np.clip(calibrated, 0.0, 2.0)


def calibrator_path(artifact_dir: str | Path) -> Path:
    return Path(artifact_dir) / "checkpoints" / CALIBRATOR_FILENAME


def _as_float_series(frame: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in frame:
        return pd.Series(default, index=frame.index, dtype="float64")
    values = pd.to_numeric(frame[column], errors="coerce")
    fallback = values.mean()
    if pd.isna(fallback):
        fallback = default
    return values.fillna(float(fallback)).astype("float64")


def merge_phone_context(
    phones: pd.DataFrame,
    words: pd.DataFrame | None = None,
    utterances: pd.DataFrame | None = None,
) -> pd.DataFrame:
    frame = phones.copy()
    if words is not None and not words.empty:
        word_columns = [
            column
            for column in [
                "utt_id",
                "word_index",
                "word_text",
                "pred_word_accuracy",
                "pred_word_stress",
                "pred_word_total",
            ]
            if column in words.columns
        ]
        if {"utt_id", "word_index"}.issubset(word_columns):
            frame = frame.merge(words[word_columns], on=["utt_id", "word_index"], how="left")

    if utterances is not None and not utterances.empty:
        utterance_columns = [
            column
            for column in [
                "utt_id",
                "pred_sentence_accuracy",
                "pred_sentence_completeness",
                "pred_sentence_fluency",
                "pred_sentence_prosodic",
                "pred_sentence_total",
            ]
            if column in utterances.columns
        ]
        if "utt_id" in utterance_columns:
            frame = frame.merge(utterances[utterance_columns], on="utt_id", how="left")

    return frame


def build_phone_calibration_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame.copy()
    prediction_column = "pred_phone_accuracy_raw" if "pred_phone_accuracy_raw" in features else "pred_phone_accuracy"
    features["pred_clip"] = _as_float_series(features, prediction_column).clip(0.0, 2.0)
    features["pred_sq"] = features["pred_clip"] ** 2

    utterance_group = features.groupby("utt_id", dropna=False)["pred_clip"]
    word_group = features.groupby(["utt_id", "word_index"], dropna=False)["pred_clip"]
    features["utt_pred_mean"] = utterance_group.transform("mean")
    features["utt_pred_std"] = utterance_group.transform("std").fillna(0.0)
    features["word_pred_mean"] = word_group.transform("mean")
    features["word_pred_std"] = word_group.transform("std").fillna(0.0)
    features["pred_center_utt"] = features["pred_clip"] - features["utt_pred_mean"]
    features["pred_center_word"] = features["pred_clip"] - features["word_pred_mean"]

    if "word_text" not in features:
        features["word_text"] = ""
    features["word_text"] = features["word_text"].fillna("").astype(str)
    features["word_len_chars"] = features["word_text"].str.len().astype("float64")
    if "phone_symbol" not in features:
        features["phone_symbol"] = ""
    features["phone_symbol"] = features["phone_symbol"].fillna("").astype(str)
    features["phone_symbol_clean"] = features["phone_symbol"].str.replace(r"\d", "", regex=True)
    stress_digit = features["phone_symbol"].str.extract(r"(\d)").fillna(0).astype("float64")[0]
    features["phone_stress_digit"] = stress_digit
    features["is_vowel"] = features["phone_symbol"].str.contains(r"\d", regex=True).astype("float64")

    features["phone_index_float"] = _as_float_series(features, "phone_index_in_word")
    features["word_index_float"] = _as_float_series(features, "word_index")
    features["is_first_phone"] = (features["phone_index_float"] == 0.0).astype("float64")
    features["word_phone_count"] = (
        features.groupby(["utt_id", "word_index"], dropna=False)["phone_index_float"].transform("max") + 1.0
    )
    utterance_last_word = features.groupby("utt_id", dropna=False)["word_index_float"].transform("max")
    features["rel_phone_index"] = features["phone_index_float"] / np.maximum(features["word_phone_count"] - 1.0, 1.0)
    features["rel_word_index"] = features["word_index_float"] / np.maximum(utterance_last_word, 1.0)

    for column in [
        "pred_word_accuracy",
        "pred_word_stress",
        "pred_word_total",
        "pred_sentence_accuracy",
        "pred_sentence_completeness",
        "pred_sentence_fluency",
        "pred_sentence_prosodic",
        "pred_sentence_total",
    ]:
        features[column] = _as_float_series(features, column)

    for column in ["age_group", "gender"]:
        if column not in features:
            features[column] = "unknown"
        features[column] = features[column].fillna("unknown").astype(str)

    return features


def fit_phone_calibrator(
    phones: pd.DataFrame,
    words: pd.DataFrame | None = None,
    utterances: pd.DataFrame | None = None,
) -> PhoneScoreCalibrator | None:
    merged = merge_phone_context(phones, words, utterances)
    if "split" not in merged:
        return None
    training_frame = merged.loc[merged["split"] == "train"].copy()
    if training_frame.empty or "target_phone_accuracy" not in training_frame:
        return None

    features = build_phone_calibration_features(training_frame)
    target = pd.to_numeric(training_frame["target_phone_accuracy"], errors="coerce")
    valid = target.notna()
    if valid.sum() < 100:
        return None

    ridge_preprocess = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), RIDGE_CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    tree_preprocess = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), TREE_CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    ridge_pipeline = Pipeline(
        [
            ("preprocess", ridge_preprocess),
            ("model", RidgeCV(alphas=np.logspace(-5, 5, 30))),
        ]
    )
    tree_pipeline = Pipeline(
        [
            ("preprocess", tree_preprocess),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=200,
                    learning_rate=0.035,
                    l2_regularization=0.05,
                    max_leaf_nodes=15,
                    min_samples_leaf=30,
                    random_state=17,
                ),
            ),
        ]
    )

    ridge_pipeline.fit(features.loc[valid, RIDGE_CATEGORICAL_FEATURES + NUMERIC_FEATURES], target.loc[valid])
    tree_pipeline.fit(features.loc[valid, TREE_CATEGORICAL_FEATURES + NUMERIC_FEATURES], target.loc[valid])
    return PhoneScoreCalibrator(ridge_pipeline=ridge_pipeline, tree_pipeline=tree_pipeline)


def apply_phone_calibrator(
    phones: pd.DataFrame,
    calibrator: PhoneScoreCalibrator | None,
    words: pd.DataFrame | None = None,
    utterances: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if calibrator is None or phones.empty:
        return phones
    merged = merge_phone_context(phones, words, utterances)
    calibrated = calibrator.predict(merged)
    output = phones.copy()
    if "pred_phone_accuracy_raw" not in output.columns:
        output["pred_phone_accuracy_raw"] = output["pred_phone_accuracy"]
    output["pred_phone_accuracy"] = calibrated
    return output


def save_phone_calibrator(calibrator: PhoneScoreCalibrator, artifact_dir: str | Path) -> Path:
    path = calibrator_path(artifact_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrator, path)
    return path


def load_phone_calibrator(artifact_dir: str | Path) -> PhoneScoreCalibrator | None:
    path = calibrator_path(artifact_dir)
    if not path.exists():
        return None
    return joblib.load(path)
