"""Inference contract: input validation, priority bands and the MLflow pyfunc served by the endpoint."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from passos.features import RAW_CATEGORICAL, RAW_INPUT, RAW_NUMERIC, FeatureBuilder

# (min, max, required). Optional fields may be null: the model imputes them and the response lists them
# in "campos_ausentes", so the team knows the score used incomplete data.
RULES: dict[str, tuple[float, float, bool]] = {
    "fase": (0, 9, True),
    "idade": (5, 30, True),
    "anos_programa": (0, 20, False),
    "inde": (0, 10, True),
    "ian": (0, 10, False), "ida": (0, 10, False), "ieg": (0, 10, False), "iaa": (0, 10, False),
    "ips": (0, 10, False), "ipp": (0, 10, False), "ipv": (0, 10, False),
    "nota_mat": (0, 10, False), "nota_por": (0, 10, False), "nota_ing": (0, 10, False),
    "defasagem": (-9, 9, False),
    "inde_ano_anterior": (0, 10, False),
    "pedra_rank_ano_anterior": (0, 3, False),
}
INSTITUICOES = {"publica", "privada", "concluiu", "outro"}
QUARTZO_MAX_INDE = 6.0
IMPORTANT = ["ian", "ida", "ieg", "iaa", "ips", "ipp", "ipv", "inde_ano_anterior"]

AVISO = ("Sinal de apoio à investigação pedagógica. Não é diagnóstico nem decisão sobre o estudante; "
         "deve ser lido junto com a avaliação da equipe.")

LABELS = {
    "inde": "INDE", "ian": "adequação ao nível (IAN)", "ida": "desempenho acadêmico (IDA)",
    "ieg": "engajamento (IEG)", "iaa": "autoavaliação (IAA)", "ips": "psicossocial (IPS)",
    "ipp": "psicopedagógico (IPP)", "ipv": "ponto de virada (IPV)", "dist_limite_inferior": "distância até a Pedra de baixo",
    "dist_limite_superior": "distância até a Pedra de cima", "delta_inde": "variação do INDE no ano",
    "inde_z_fase": "INDE comparado à fase", "gap_autoavaliacao": "autoavaliação acima do desempenho",
    "min_indicador": "indicador mais baixo", "defasagem": "defasagem", "fase": "fase", "idade": "idade",
    "anos_programa": "anos no programa", "pedra_rank": "Pedra atual", "nota_mat": "nota de matemática",
    "nota_por": "nota de português", "nota_ing": "nota de inglês", "caiu_pedra_antes": "já caiu de Pedra antes",
    "subiu_pedra_antes": "subiu de Pedra no ano", "primeiro_ano": "primeiro ano no programa",
}


def validate(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:
    """Coerce types and return per-row error lists. A row with errors is not scored."""
    missing = [c for c in RAW_INPUT if c not in frame.columns]
    df = frame.copy()
    for col in missing:
        df[col] = np.nan
    errors: list[list[str]] = [[f"campo ausente: {c}" for c in missing if RULES.get(c, (0, 0, False))[2]]
                               for _ in range(len(df))]
    for col in RAW_NUMERIC:
        raw = df[col]
        num = pd.to_numeric(raw, errors="coerce")
        lo, hi, required = RULES[col]
        for i, (r, v) in enumerate(zip(raw, num)):
            if pd.isna(v):
                if not (r is None or (isinstance(r, float) and np.isnan(r))):
                    errors[i].append(f"{col} não numérico: {r!r}")
                elif required and col not in missing:
                    errors[i].append(f"{col} obrigatório")
            elif not lo <= v <= hi:
                errors[i].append(f"{col} fora da faixa [{lo}, {hi}]: {v}")
        df[col] = num.astype(float)
    for col in RAW_CATEGORICAL:
        df[col] = df[col].map(lambda v: str(v).strip().lower() if v is not None and not pd.isna(v) else "outro")
        df.loc[~df[col].isin(INSTITUICOES), col] = "outro"
    for i, v in enumerate(df["inde"]):
        if not pd.isna(v) and v < QUARTZO_MAX_INDE and not any("inde" in e for e in errors[i]):
            errors[i].append("aluno em Quartzo (INDE < 6): fora do escopo, já é prioridade máxima")
    return df[RAW_INPUT], errors


def priority(prob: float, thresholds: dict) -> str:
    if prob >= thresholds["alta"]:
        return "alta"
    if prob >= thresholds["media"]:
        return "media"
    return "baixa"


def top_factors(contrib: pd.DataFrame, values: pd.DataFrame, reference: dict, k: int = 3) -> list[list[dict]]:
    """Features that pushed the risk up the most for each row, with the student's value and its direction."""
    out = []
    for idx, row in contrib.iterrows():
        pos = row[row > 0].sort_values(ascending=False).head(k)
        items = []
        for name, weight in pos.items():
            base = name.split("__")[0]
            value = values.at[idx, base] if base in values.columns else None
            item = {"fator": LABELS.get(base, base), "peso": round(float(weight), 3)}
            if isinstance(value, (int, float, np.floating)) and not pd.isna(value):
                item["valor"] = round(float(value), 2)
                if base in reference:
                    item["sentido"] = "acima da média" if value > reference[base] else "abaixo da média"
            items.append(item)
        out.append(items)
    return out


def contributions(calibrated, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Per-feature contribution to the risk score, averaged over the K cross-fitted models.

    Also returns the engineered values of each row and the training medians used to describe direction.
    """
    parts = []
    for pipe in calibrated.models_:
        feats = pipe.named_steps["features"].transform(X)
        Z = pipe.named_steps["prep"].transform(feats)
        names = pipe.named_steps["prep"].get_feature_names_out()
        clf = pipe.named_steps["clf"]
        if hasattr(clf, "coef_"):
            values = Z * clf.coef_[0]
        elif clf.__class__.__name__.startswith("LGBM"):
            values = clf.booster_.predict(Z, pred_contrib=True)[:, :-1]
        elif clf.__class__.__name__.startswith("CatBoost"):
            from catboost import Pool
            values = clf.get_feature_importance(Pool(Z), type="ShapValues")[:, :-1]
        else:
            values = np.zeros_like(Z)
        frame = pd.DataFrame(values, columns=names, index=X.index)
        parts.append(frame.T.groupby(lambda c: c.replace("missingindicator_", "")).sum().T)
    first = calibrated.models_[0]
    num = first.named_steps["prep"].named_transformers_["num"]
    medians = dict(zip(num.feature_names_in_, num.named_steps["impute"].statistics_))
    engineered = first.named_steps["features"].transform(X)
    return sum(parts) / len(parts), engineered, medians


def score(calibrated, thresholds: dict, frame: pd.DataFrame) -> pd.DataFrame:
    X, errors = validate(frame)
    ok = np.array([not e for e in errors])
    out = pd.DataFrame({
        "status": np.where(ok, "ok", "invalido"),
        "erros": [json.dumps(e, ensure_ascii=False) for e in errors],
        "prob_queda": np.nan, "prob_min": np.nan, "prob_max": np.nan,
        "prioridade": None, "fatores": "[]",
        "campos_ausentes": [json.dumps([c for c in IMPORTANT if pd.isna(X.at[i, c])]) for i in X.index],
        "aviso": AVISO,
    }, index=frame.index)
    if ok.any():
        Xok = X[ok]
        prob, p0, p1 = calibrated.predict_interval(Xok)
        out.loc[ok, "prob_queda"] = np.round(prob, 4)
        out.loc[ok, "prob_min"] = np.round(np.minimum(p0, p1), 4)
        out.loc[ok, "prob_max"] = np.round(np.maximum(p0, p1), 4)
        out.loc[ok, "prioridade"] = [priority(p, thresholds) for p in prob]
        contrib, values, medians = contributions(calibrated, Xok)
        out.loc[ok, "fatores"] = [json.dumps(f, ensure_ascii=False) for f in top_factors(contrib, values, medians)]
    return out.reset_index(drop=True)


try:
    import mlflow.pyfunc

    class PassosModel(mlflow.pyfunc.PythonModel):
        """Served model: validates the request, scores valid rows and explains the result."""

        def load_context(self, context):
            # The artifact is produced by our own training run and stored in MLflow; never load user-supplied files here.
            import joblib
            bundle = joblib.load(context.artifacts["model"])
            self.calibrated = bundle["calibrated"]
            self.thresholds = bundle["thresholds"]

        def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
            return score(self.calibrated, self.thresholds, model_input)
except ImportError:  # mlflow is optional for local unit tests
    PassosModel = None

__all__ = ["validate", "score", "priority", "PassosModel", "FeatureBuilder", "AVISO"]
