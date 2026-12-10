"""Feature engineering and target construction.

Unit of analysis: student-year. Features use only what is known at the end of year t;
the target is whether the student's Pedra drops in year t+1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from passos.data import INDICATORS, PEDRA_CUTOFFS

TARGET = "cai_pedra"

NUMERIC_FEATURES = [
    "fase", "idade", "anos_programa", "inde",
    *[c.lower() for c in INDICATORS],
    "nota_mat", "nota_por", "nota_ing", "nota_ing_ausente", "defasagem",
    "pedra_rank", "dist_limite_inferior", "dist_limite_superior",
    "delta_inde", "caiu_pedra_antes", "subiu_pedra_antes", "primeiro_ano",
    "gap_autoavaliacao", "inde_z_fase", "inde_rank_fase", "min_indicador", "indicador_mais_fraco_ida",
]
CATEGORICAL_FEATURES = ["instituicao"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns that must never become features: identifiers, sensitive attributes, future info.
EXCLUDED = ["ra", "turma", "fase_raw", "genero", "ano", "ano_ingresso", "pedra", "casa_magica"]


def add_history(silver: pd.DataFrame) -> pd.DataFrame:
    """Previous-year INDE/Pedra from the student's own earlier record, falling back to the sheet column."""
    prev = silver[["ra", "ano", "inde", "pedra_rank"]].copy()
    prev["ano"] = prev["ano"] + 1
    prev = prev.rename(columns={"inde": "inde_prev_join", "pedra_rank": "pedra_rank_prev_join"})
    out = silver.merge(prev, on=["ra", "ano"], how="left")
    from passos.data import PEDRA_RANK
    sheet_prev_rank = out["pedra_ano_anterior"].map(PEDRA_RANK)
    out["inde_prev"] = out["inde_prev_join"].fillna(out["inde_ano_anterior"])
    out["pedra_rank_prev"] = out["pedra_rank_prev_join"].fillna(sheet_prev_rank)
    return out.drop(columns=["inde_prev_join", "pedra_rank_prev_join"])


def build_features(silver: pd.DataFrame) -> pd.DataFrame:
    df = add_history(silver)
    lower = np.array([-np.inf, *PEDRA_CUTOFFS])
    upper = np.array([*PEDRA_CUTOFFS, np.inf])
    rank = df["pedra_rank"].fillna(-1).astype(int)
    valid = rank >= 0
    df["dist_limite_inferior"] = np.where(valid & (rank > 0), df["inde"] - lower[rank.clip(0)], np.nan)
    df["dist_limite_superior"] = np.where(valid & (rank < 3), upper[rank.clip(0)] - df["inde"], np.nan)

    df["delta_inde"] = df["inde"] - df["inde_prev"]
    df["caiu_pedra_antes"] = (df["pedra_rank"] < df["pedra_rank_prev"]).astype(float).where(df["pedra_rank_prev"].notna())
    df["subiu_pedra_antes"] = (df["pedra_rank"] > df["pedra_rank_prev"]).astype(float).where(df["pedra_rank_prev"].notna())
    df["anos_programa"] = (df["ano"] - df["ano_ingresso"]).clip(lower=0)
    df["primeiro_ano"] = (df["anos_programa"] == 0).astype(float)
    df["nota_ing_ausente"] = df["nota_ing"].isna().astype(float)

    df["gap_autoavaliacao"] = df["iaa"] - df["ida"]
    grp = df.groupby(["ano", "fase"])["inde"]
    df["inde_z_fase"] = (df["inde"] - grp.transform("mean")) / grp.transform("std").replace(0, np.nan)
    df["inde_rank_fase"] = grp.rank(pct=True)
    ind_cols = [c.lower() for c in INDICATORS]
    df["min_indicador"] = df[ind_cols].min(axis=1)
    df["indicador_mais_fraco_ida"] = (df[ind_cols].idxmin(axis=1, skipna=True) == "ida").astype(float)
    return df


def build_training_pairs(features: pd.DataFrame) -> pd.DataFrame:
    """Join year t features with year t+1 Pedra. Students absent in t+1 have no label and are dropped."""
    nxt = features[["ra", "ano", "pedra_rank", "casa_magica"]].copy()
    nxt["ano"] = nxt["ano"] - 1
    nxt = nxt.rename(columns={"pedra_rank": "pedra_rank_t1", "casa_magica": "casa_magica_t1"})
    pairs = features.merge(nxt, on=["ra", "ano"], how="inner")
    pairs = pairs[pairs["pedra_rank"].notna() & pairs["pedra_rank_t1"].notna()]
    # Casa Magica (2025) uses a different INDE formula: its Pedra is not comparable, so no label.
    pairs = pairs[~pairs["casa_magica_t1"].astype(bool)]
    # Quartzo cannot drop further: the question does not apply to them.
    pairs = pairs[pairs["pedra_rank"] > 0]
    pairs[TARGET] = (pairs["pedra_rank_t1"] < pairs["pedra_rank"]).astype(int)
    pairs["ano_alvo"] = pairs["ano"] + 1
    return pairs.reset_index(drop=True)


def split_by_time(pairs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train on 2022->2023, validate on 2023->2024, test on 2024->2025 (never seen during tuning)."""
    return {
        "train": pairs[pairs["ano"] == 2022],
        "valid": pairs[pairs["ano"] == 2023],
        "test": pairs[pairs["ano"] == 2024],
    }
