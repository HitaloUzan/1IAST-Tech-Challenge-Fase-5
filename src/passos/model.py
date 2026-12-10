"""Model families, Cross Venn-Abers calibration, metrics and threshold selection."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from venn_abers import VennAbers

from passos.features import MODEL_CATEGORICAL, MODEL_NUMERIC, FeatureBuilder

SEED = 42
BASELINE_FEATURES = ["dist_limite_inferior"]


def preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), numeric)]
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def make_estimator(family: str, params: dict | None = None) -> Pipeline:
    params = dict(params or {})
    if family == "baseline":
        return Pipeline([("features", FeatureBuilder()), ("prep", preprocessor(BASELINE_FEATURES, [], scale=True)),
                         ("clf", LogisticRegression())])
    if family == "logreg":
        return Pipeline([("features", FeatureBuilder()), ("prep", preprocessor(MODEL_NUMERIC, MODEL_CATEGORICAL, scale=True)),
                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", **params))])
    if family == "lightgbm":
        from lightgbm import LGBMClassifier
        return Pipeline([("features", FeatureBuilder()), ("prep", preprocessor(MODEL_NUMERIC, MODEL_CATEGORICAL, scale=False)),
                         ("clf", LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1, **params))])
    if family == "catboost":
        from catboost import CatBoostClassifier
        return Pipeline([("features", FeatureBuilder()), ("prep", preprocessor(MODEL_NUMERIC, MODEL_CATEGORICAL, scale=False)),
                         ("clf", CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=1,
                                                    allow_writing_files=False, **params))])
    raise ValueError(f"familia desconhecida: {family}")


def search_space(family: str, trial) -> dict:
    if family == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    if family == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 32),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if family == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 100, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "depth": trial.suggest_int("depth", 2, 6),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        }
    return {}


def cv_folds(y: pd.Series, groups: pd.Series, n_splits: int = 5):
    """Folds grouped by student: the same RA never appears in train and validation of one fold."""
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, groups))


def oof_predict(estimator: Pipeline, X: pd.DataFrame, y: pd.Series, folds) -> np.ndarray:
    oof = np.zeros(len(y))
    for tr, va in folds:
        model = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    return oof


@dataclass
class CrossVennAbersClassifier:
    """Cross Venn-Abers (CVAP): K models, each calibrated on its held-out fold.

    Returns a calibrated probability plus an interval [p0, p1] whose width shows the uncertainty.
    """
    estimator: Pipeline
    n_splits: int = 5
    models_: list = field(default_factory=list)
    calibrators_: list = field(default_factory=list)

    def fit(self, X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> "CrossVennAbersClassifier":
        self.models_, self.calibrators_ = [], []
        for tr, va in cv_folds(y, groups, self.n_splits):
            model = clone(self.estimator).fit(X.iloc[tr], y.iloc[tr])
            p_cal = model.predict_proba(X.iloc[va])
            self.models_.append(model)
            self.calibrators_.append(VennAbers().fit(p_cal, y.iloc[va].to_numpy()))
        return self

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p0s, p1s = [], []
        for model, cal in zip(self.models_, self.calibrators_):
            _, p01 = cal.predict_proba(model.predict_proba(X))
            p0s.append(p01[:, 0])
            p1s.append(p01[:, 1])
        p0, p1 = np.vstack(p0s), np.vstack(p1s)
        gm1 = np.exp(np.log(np.clip(p1, 1e-12, 1)).mean(axis=0))
        gm0 = np.exp(np.log(np.clip(1 - p0, 1e-12, 1)).mean(axis=0))
        prob = gm1 / (gm0 + gm1)
        return prob, p0.mean(axis=0), p1.mean(axis=0)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        prob = self.predict_interval(X)[0]
        return np.c_[1 - prob, prob]


def choose_threshold(y: np.ndarray, prob: np.ndarray, min_recall: float) -> float:
    """Highest threshold (best precision) that still keeps recall >= min_recall."""
    best = 0.0
    for thr in np.unique(np.round(prob, 4)):
        if recall_score(y, prob >= thr, zero_division=0) >= min_recall:
            best = max(best, float(thr))
    return best


def metrics(y: np.ndarray, prob: np.ndarray, threshold: float, prefix: str = "") -> dict[str, float]:
    pred = prob >= threshold
    prevalence = float(np.mean(y))
    out = {
        "pr_auc": average_precision_score(y, prob),
        "roc_auc": roc_auc_score(y, prob),
        "brier": brier_score_loss(y, prob),
        "brier_sem_habilidade": prevalence * (1 - prevalence),
        "log_loss": log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6)),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "taxa_sinalizados": float(np.mean(pred)),
        "prevalencia": prevalence,
        "n": float(len(y)),
    }
    return {f"{prefix}{k}": float(v) for k, v in out.items()}


def segment_metrics(frame: pd.DataFrame, segment: str, threshold: float) -> pd.DataFrame:
    rows = []
    for value, g in frame.groupby(segment):
        y, p = g["y"].to_numpy(), g["prob"].to_numpy()
        rows.append({
            "segmento": segment, "valor": str(value), "n": len(g), "positivos": int(y.sum()),
            "recall": recall_score(y, p >= threshold, zero_division=0) if y.sum() else np.nan,
            "precision": precision_score(y, p >= threshold, zero_division=0),
            "pr_auc": average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan,
        })
    return pd.DataFrame(rows)


def fase_group(fase: pd.Series) -> pd.Series:
    return pd.cut(fase, bins=[-1, 2, 4, 99], labels=["Alfa-2", "3-4", "5+"]).astype(str)
