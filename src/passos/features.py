"""Model inputs, feature engineering and target construction.

Unit of analysis: student-year. Inputs use only what is known at the end of year t;
the target is whether the student's Pedra drops in year t+1.

Feature engineering lives in a scikit-learn transformer (FeatureBuilder) that is part of the
model itself, so training and serving run exactly the same code on the same raw inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from passos.data import INDICATORS, PEDRA_CUTOFFS, PEDRA_RANK

TARGET = "cai_pedra"
IND = [c.lower() for c in INDICATORS]

# What a client sends to the model: raw facts about the student at the end of year t.
RAW_NUMERIC = ["fase", "idade", "anos_programa", "inde", *IND, "nota_mat", "nota_por", "nota_ing",
               "defasagem", "inde_ano_anterior", "pedra_rank_ano_anterior"]
RAW_CATEGORICAL = ["instituicao"]
RAW_INPUT = RAW_NUMERIC + RAW_CATEGORICAL

# What the classifier sees after FeatureBuilder.
ENGINEERED = ["pedra_rank", "dist_limite_inferior", "dist_limite_superior", "delta_inde", "caiu_pedra_antes",
              "subiu_pedra_antes", "primeiro_ano", "nota_ing_ausente", "gap_autoavaliacao", "inde_z_fase",
              "min_indicador", "indicador_mais_fraco_ida"]
MODEL_NUMERIC = [c for c in RAW_NUMERIC if c != "pedra_rank_ano_anterior"] + ENGINEERED
MODEL_CATEGORICAL = RAW_CATEGORICAL

# Never model inputs: identifiers, sensitive attributes, future information.
EXCLUDED = ["ra", "ra_original", "turma", "fase_raw", "genero", "ano", "ano_ingresso", "pedra", "casa_magica"]


def pedra_rank_from_inde(inde: pd.Series) -> pd.Series:
    rank = np.searchsorted(np.array(PEDRA_CUTOFFS), inde.to_numpy(dtype=float), side="right").astype(float)
    return pd.Series(np.where(inde.isna(), np.nan, rank), index=inde.index)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Derives the engineered features. Phase statistics are learned in fit (training data only)."""

    def fit(self, X: pd.DataFrame, y=None) -> "FeatureBuilder":
        stats = X.groupby("fase")["inde"].agg(["mean", "std"])
        self.global_mean_ = float(X["inde"].mean())
        self.global_std_ = float(X["inde"].std())
        self.fase_mean_ = stats["mean"].to_dict()
        self.fase_std_ = stats["std"].fillna(self.global_std_).replace(0, self.global_std_).to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        lower = np.array([-np.inf, *PEDRA_CUTOFFS])
        upper = np.array([*PEDRA_CUTOFFS, np.inf])
        df["pedra_rank"] = pedra_rank_from_inde(df["inde"])
        rank = df["pedra_rank"].fillna(-1).astype(int)
        df["dist_limite_inferior"] = np.where(rank > 0, df["inde"] - lower[rank.clip(0)], np.nan)
        df["dist_limite_superior"] = np.where((rank >= 0) & (rank < 3), upper[rank.clip(0)] - df["inde"], np.nan)
        df["delta_inde"] = df["inde"] - df["inde_ano_anterior"]
        prev = df["pedra_rank_ano_anterior"]
        df["caiu_pedra_antes"] = (df["pedra_rank"] < prev).astype(float).where(prev.notna())
        df["subiu_pedra_antes"] = (df["pedra_rank"] > prev).astype(float).where(prev.notna())
        df["primeiro_ano"] = (df["anos_programa"] == 0).astype(float).where(df["anos_programa"].notna())
        df["nota_ing_ausente"] = df["nota_ing"].isna().astype(float)
        df["gap_autoavaliacao"] = df["iaa"] - df["ida"]
        mean = df["fase"].map(self.fase_mean_).fillna(self.global_mean_)
        std = df["fase"].map(self.fase_std_).fillna(self.global_std_)
        df["inde_z_fase"] = (df["inde"] - mean) / std
        df["min_indicador"] = df[IND].min(axis=1)
        filled = df[IND].fillna(np.inf)
        df["indicador_mais_fraco_ida"] = (filled.idxmin(axis=1) == "ida").astype(float)
        return df[MODEL_NUMERIC + MODEL_CATEGORICAL]


def build_inputs(silver: pd.DataFrame) -> pd.DataFrame:
    """Raw model inputs for every student-year (the batch table a client looks students up in)."""
    prev = silver[["ra", "ano", "inde"]].copy()
    prev["ano"] = prev["ano"] + 1
    df = silver.merge(prev.rename(columns={"inde": "inde_prev_join"}), on=["ra", "ano"], how="left")
    df["inde_ano_anterior"] = df["inde_prev_join"].fillna(df["inde_ano_anterior"])
    sheet_prev_rank = df["pedra_ano_anterior"].map(PEDRA_RANK)
    df["pedra_rank_ano_anterior"] = pedra_rank_from_inde(df["inde_ano_anterior"]).fillna(sheet_prev_rank)
    df["anos_programa"] = (df["ano"] - df["ano_ingresso"]).clip(lower=0)
    df["pedra_rank"] = pedra_rank_from_inde(df["inde"])
    df[RAW_NUMERIC] = df[RAW_NUMERIC].astype("float64")  # same types as the model signature (all doubles)
    return df[["ra", "ano", "casa_magica", "pedra_rank", *RAW_INPUT]]


def build_training_pairs(inputs: pd.DataFrame) -> pd.DataFrame:
    """Join year t inputs with year t+1 Pedra. Students absent in t+1 have no label and are dropped."""
    nxt = inputs[["ra", "ano", "pedra_rank", "casa_magica"]].copy()
    nxt["ano"] = nxt["ano"] - 1
    nxt = nxt.rename(columns={"pedra_rank": "pedra_rank_t1", "casa_magica": "casa_magica_t1"})
    pairs = inputs.merge(nxt, on=["ra", "ano"], how="inner")
    pairs = pairs[pairs["pedra_rank"].notna() & pairs["pedra_rank_t1"].notna()]
    # Casa Magica (2025) uses a different INDE formula: its Pedra is not comparable, so no label.
    pairs = pairs[~pairs["casa_magica_t1"].astype(bool)]
    # Quartzo cannot drop further: the question does not apply to them.
    pairs = pairs[pairs["pedra_rank"] > 0]
    pairs[TARGET] = (pairs["pedra_rank_t1"] < pairs["pedra_rank"]).astype(int)
    pairs["ano_alvo"] = pairs["ano"] + 1
    return pairs.drop(columns=["casa_magica_t1"]).reset_index(drop=True)
