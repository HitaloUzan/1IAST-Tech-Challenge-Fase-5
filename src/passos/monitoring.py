"""Monitoring metrics: input drift (PSI), prediction drift, data completeness and realized quality."""

from __future__ import annotations

import numpy as np
import pandas as pd

from passos import model as m

PSI_ALERT = 0.10
PSI_CRITICAL = 0.25


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index with quantile bins from the reference distribution."""
    ref, cur = reference.dropna().to_numpy(float), current.dropna().to_numpy(float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(ref, edges)[0] / len(ref)
    cur_pct = np.histogram(cur, edges)[0] / len(cur)
    ref_pct, cur_pct = np.clip(ref_pct, 1e-4, None), np.clip(cur_pct, 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_status(value: float) -> str:
    if np.isnan(value):
        return "sem_dados"
    if value >= PSI_CRITICAL:
        return "critico"
    if value >= PSI_ALERT:
        return "alerta"
    return "ok"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        value = psi(reference[col], current[col])
        rows.append({"metrica": f"psi_{col}", "grupo": "drift_entrada", "valor": value,
                     "limite": f"alerta >= {PSI_ALERT}, critico >= {PSI_CRITICAL}", "status": psi_status(value),
                     "ref_media": float(reference[col].mean()), "atual_media": float(current[col].mean()),
                     "ref_nulos_pct": float(reference[col].isna().mean()), "atual_nulos_pct": float(current[col].isna().mean())})
    return pd.DataFrame(rows)


def realized_quality(prob: np.ndarray, y: np.ndarray, threshold: float, reference_pr_auc: float,
                     max_drop: float = 0.10) -> pd.DataFrame:
    """Quality once the next PEDE is published and the true outcome is known."""
    met = m.metrics(y, prob, threshold)
    rows = [
        {"metrica": "pr_auc_realizado", "valor": met["pr_auc"], "limite": f">= {reference_pr_auc - max_drop:.3f}",
         "status": "ok" if met["pr_auc"] >= reference_pr_auc - max_drop else "critico"},
        {"metrica": "recall_realizado", "valor": met["recall"], "limite": ">= 0.65",
         "status": "ok" if met["recall"] >= 0.65 else "critico"},
        {"metrica": "brier_realizado", "valor": met["brier"], "limite": f"< {met['brier_sem_habilidade']:.3f}",
         "status": "ok" if met["brier"] < met["brier_sem_habilidade"] else "critico"},
        {"metrica": "prevalencia_realizada", "valor": met["prevalencia"], "limite": "informativo", "status": "ok"},
    ]
    out = pd.DataFrame(rows)
    out["grupo"] = "qualidade_realizada"
    return out
