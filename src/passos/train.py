"""Training orchestration: Optuna tuning with student-grouped CV, calibrated refit and out-of-time test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score

from passos import model as m
from passos.features import RAW_INPUT, TARGET

FAMILIES = ["baseline", "logreg", "lightgbm", "catboost"]
DEFAULT_TRIALS = {"baseline": 0, "logreg": 20, "lightgbm": 60, "catboost": 30}


@dataclass
class FamilyResult:
    family: str
    params: dict
    cv_pr_auc: float
    cv_pr_auc_se: float
    threshold: float
    thresholds: dict
    calibrated: m.CrossVennAbersClassifier
    oof_prob: np.ndarray
    test_prob: np.ndarray
    test_p0: np.ndarray
    test_p1: np.ndarray
    cv_metrics: dict
    test_metrics: dict
    study: optuna.Study | None


def split(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dev = pairs[pairs["ano"].isin([2022, 2023])].reset_index(drop=True)
    test = pairs[pairs["ano"] == 2024].reset_index(drop=True)
    return dev, test


def tune(family: str, X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_trials: int,
         on_trial: Callable[[int, dict, float], None] | None = None) -> tuple[dict, optuna.Study | None]:
    if n_trials == 0:
        return {}, None
    folds = m.cv_folds(y, groups)

    def objective(trial: optuna.Trial) -> float:
        params = m.search_space(family, trial)
        oof = m.oof_predict(m.make_estimator(family, params), X, y, folds)
        score = average_precision_score(y, oof)
        if on_trial:
            on_trial(trial.number, params, score)
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=m.SEED),
                                study_name=f"passos_{family}")
    study.optimize(objective, n_trials=n_trials)
    best = m.search_space(family, optuna.trial.FixedTrial(study.best_params))
    return best, study


def run_family(family: str, dev: pd.DataFrame, test: pd.DataFrame, min_recall: float, n_trials: int | None = None,
               on_trial: Callable[[int, dict, float], None] | None = None) -> FamilyResult:
    X, y, groups = dev[RAW_INPUT], dev[TARGET], dev["ra"]
    n_trials = DEFAULT_TRIALS[family] if n_trials is None else n_trials
    params, study = tune(family, X, y, groups, n_trials, on_trial)

    estimator = m.make_estimator(family, params)
    # Out-of-fold calibrated predictions on development data: used for CV metrics and the threshold.
    oof = np.zeros(len(y))
    folds = m.cv_folds(y, groups)
    for tr, va in folds:
        inner = m.CrossVennAbersClassifier(estimator).fit(X.iloc[tr], y.iloc[tr], groups.iloc[tr])
        oof[va] = inner.predict_interval(X.iloc[va])[0]
    fold_scores = [average_precision_score(y.iloc[va], oof[va]) for _, va in folds]
    cv_se = float(np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores)))
    threshold = m.choose_threshold(y.to_numpy(), oof, min_recall)
    # "media" keeps the recall target; "alta" marks the top 20% highest risks seen out-of-fold.
    thresholds = {"media": threshold, "alta": max(threshold, float(np.quantile(oof, 0.80)))}

    calibrated = m.CrossVennAbersClassifier(estimator).fit(X, y, groups)
    prob, p0, p1 = calibrated.predict_interval(test[RAW_INPUT])
    return FamilyResult(
        family=family, params=params, cv_pr_auc=average_precision_score(y, oof), cv_pr_auc_se=cv_se, threshold=threshold, thresholds=thresholds,
        calibrated=calibrated, oof_prob=oof, test_prob=prob, test_p0=p0, test_p1=p1,
        cv_metrics=m.metrics(y.to_numpy(), oof, threshold, "cv_"),
        test_metrics=m.metrics(test[TARGET].to_numpy(), prob, threshold, "test_"),
        study=study,
    )


def select_candidate(results: dict[str, FamilyResult], selection: dict | None = None) -> str:
    """Pre-registered selection rule. The test set plays no role here.

    one_standard_error (revision 2): simplest family whose CV PR-AUC is within one standard error of the best.
    best_cv (revision 1): highest CV PR-AUC.
    """
    candidates = [r for r in results.values() if r.family != "baseline"]
    best = max(candidates, key=lambda r: r.cv_pr_auc)
    if not selection or selection.get("rule") != "one_standard_error":
        return best.family
    order = selection["simplicity_order"]
    tied = [r for r in candidates if r.cv_pr_auc >= best.cv_pr_auc - best.cv_pr_auc_se]
    return min(tied, key=lambda r: order.index(r.family)).family


def evaluate_gate(cand_prob: np.ndarray, threshold: float, cand_cv_pr_auc: float, base_prob: np.ndarray,
                  test: pd.DataFrame, gate: dict) -> pd.DataFrame:
    """Apply the pre-registered criteria (config/quality_gate.yml) on the out-of-time test set."""
    crit = {c["name"]: c for c in gate["criteria"]}
    y = test[TARGET].to_numpy()
    tm = m.metrics(y, cand_prob, threshold)
    bm = m.metrics(y, base_prob, threshold)
    seg = test.assign(y=y, prob=cand_prob, grupo_fase=m.fase_group(test["fase"]))
    seg_tab = m.segment_metrics(seg, "grupo_fase", threshold)
    eligible = seg_tab[seg_tab["positivos"] >= 20]
    gain = tm["pr_auc"] - bm["pr_auc"]
    gap = abs(cand_cv_pr_auc - tm["pr_auc"])
    rows = [
        ("ganho_pr_auc_sobre_baseline", gain, f">= {crit['ganho_pr_auc_sobre_baseline']['min']}",
         gain >= crit["ganho_pr_auc_sobre_baseline"]["min"]),
        ("recall_teste", tm["recall"], f">= {crit['recall_teste']['min']}", tm["recall"] >= crit["recall_teste"]["min"]),
        ("brier_melhor_que_sem_habilidade", tm["brier"], f"< {tm['brier_sem_habilidade']:.4f}",
         tm["brier"] < tm["brier_sem_habilidade"]),
        ("recall_minimo_por_fase", float(eligible["recall"].min()), f">= {crit['recall_minimo_por_fase']['min']}",
         bool((eligible["recall"] >= crit["recall_minimo_por_fase"]["min"]).all())),
        ("diferenca_cv_teste", gap, f"<= {crit['diferenca_cv_teste']['max']}", gap <= crit["diferenca_cv_teste"]["max"]),
    ]
    out = pd.DataFrame(rows, columns=["criterio", "valor", "limite", "passou"])
    out["bloqueante"] = out["criterio"].map(lambda c: crit[c]["blocking"])
    return out
