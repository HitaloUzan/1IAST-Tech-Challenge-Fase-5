import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from passos import predict  # noqa: E402
from passos.features import RAW_INPUT  # noqa: E402

VALID = {"fase": 3, "idade": 12, "anos_programa": 2, "inde": 7.2, "ian": 10, "ida": 6.5, "ieg": 8.0, "iaa": 8.5,
         "ips": 7.0, "ipp": 7.5, "ipv": 7.0, "nota_mat": 6.0, "nota_por": 7.0, "nota_ing": None, "defasagem": 0,
         "inde_ano_anterior": 7.6, "pedra_rank_ano_anterior": 2, "instituicao": "publica"}


def _validate(**changes):
    X, errors = predict.validate(pd.DataFrame([{**VALID, **changes}]))
    return X, errors[0]


def test_valid_row_passes_and_keeps_contract_columns():
    X, errors = _validate()
    assert errors == []
    assert list(X.columns) == RAW_INPUT


def test_out_of_range_value_is_reported():
    _, errors = _validate(ieg=12)
    assert any("ieg fora da faixa" in e for e in errors)


def test_non_numeric_value_is_reported():
    _, errors = _validate(ida="seis")
    assert any("ida não numérico" in e for e in errors)


def test_missing_required_field_is_reported():
    row = {k: v for k, v in VALID.items() if k != "inde"}
    _, errors = predict.validate(pd.DataFrame([row]))
    assert "campo ausente: inde" in errors[0]


def test_optional_field_may_be_null():
    _, errors = _validate(nota_ing=None, ipp=None, inde_ano_anterior=None)
    assert errors == []


def test_quartzo_student_is_out_of_scope():
    _, errors = _validate(inde=5.4)
    assert any("Quartzo" in e for e in errors)


def test_unknown_institution_becomes_outro():
    X, errors = _validate(instituicao="Escola X")
    assert errors == [] and X["instituicao"].iloc[0] == "outro"


def test_priority_bands():
    thr = {"alta": 0.6, "media": 0.3}
    assert [predict.priority(p, thr) for p in (0.7, 0.4, 0.1)] == ["alta", "media", "baixa"]


class _Dummy:
    def predict_interval(self, X):
        n = len(X)
        return np.full(n, 0.5), np.full(n, 0.4), np.full(n, 0.6)

    models_ = []


def test_score_mixes_valid_and_invalid_rows_without_failing(monkeypatch):
    monkeypatch.setattr(predict, "contributions", lambda cal, X: (pd.DataFrame({"inde": np.ones(len(X))}, index=X.index), X, {"inde": 7.0}))
    rows = pd.DataFrame([VALID, {**VALID, "inde": "abc"}])
    out = predict.score(_Dummy(), {"alta": 0.6, "media": 0.3}, rows)
    assert out["status"].tolist() == ["ok", "invalido"]
    assert out.loc[0, "prioridade"] == "media" and out.loc[0, "prob_min"] == 0.4
    assert np.isnan(out.loc[1, "prob_queda"]) and json.loads(out.loc[1, "erros"])


def test_factor_reports_value_and_direction():
    contrib = pd.DataFrame({"ipv": [0.8], "ida": [-0.3]})
    values = pd.DataFrame({"ipv": [9.1], "ida": [5.0]})
    factors = predict.top_factors(contrib, values, {"ipv": 7.2, "ida": 6.0})[0]
    assert factors == [{"fator": "ponto de virada (IPV)", "peso": 0.8, "valor": 9.1, "sentido": "acima da média"}]


def test_missing_indicator_is_scored_and_reported(monkeypatch):
    monkeypatch.setattr(predict, "contributions", lambda cal, X: (pd.DataFrame({"inde": np.ones(len(X))}, index=X.index), X, {"inde": 7.0}))
    out = predict.score(_Dummy(), {"alta": 0.6, "media": 0.3}, pd.DataFrame([{**VALID, "ips": None}]))
    assert out.loc[0, "status"] == "ok"
    assert "ips" in json.loads(out.loc[0, "campos_ausentes"])
