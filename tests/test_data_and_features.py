import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from passos import data, features  # noqa: E402


def test_pedra_from_inde_uses_fixed_cutoffs():
    inde = pd.Series([5.99, 6.0, 6.99, 7.0, 8.0, np.nan])
    assert data.pedra_from_inde(inde).tolist()[:5] == ["Quartzo", "Agata", "Agata", "Ametista", "Topazio"]
    assert pd.isna(data.pedra_from_inde(inde).iloc[5])


def test_normalize_pedra_handles_accents_and_garbage():
    assert data.normalize_pedra("Ágata") == "Agata"
    assert data.normalize_pedra("Topázio") == "Topazio"
    assert data.normalize_pedra("INCLUIR") is None
    assert data.normalize_pedra(np.nan) is None


def test_parse_age_fixes_excel_serial_dates():
    ages = data.parse_age(pd.Series([pd.Timestamp("1900-01-08"), "1900-01-11 00:00:00", 12, "x"]))
    assert ages.tolist()[:3] == [8.0, 11.0, 12.0]
    assert np.isnan(ages.iloc[3])


def test_parse_fase_maps_2025_back_to_old_scale():
    raw = pd.Series(["ALFA", "1A", "2B", "6C", "7D", "11A", "12"])
    assert data.parse_fase(raw, 2025).tolist() == [0, 0, 1, 5, 5, 7, 8]
    assert data.parse_fase(pd.Series(["ALFA", "7E", "FASE 3", "4"]), 2024).tolist() == [0, 7, 3, 4]


def _silver(rows):
    base = {c: np.nan for c in data.SILVER_COLUMNS}
    frame = pd.DataFrame([{**base, **r} for r in rows])
    frame["casa_magica"] = frame["casa_magica"].eq(True)
    return frame


def _row(ra, ano, inde, **extra):
    pedra = data.pedra_from_inde(pd.Series([inde])).iloc[0]
    return {"ra": ra, "ano": ano, "inde": inde, "pedra": pedra, "pedra_rank": data.PEDRA_RANK[pedra], "fase": 2,
            "ano_ingresso": 2020, "idade": 10, **{i.lower(): 7.0 for i in data.INDICATORS}, **extra}


def test_training_pairs_label_and_exclusions():
    rows = [_row("A", 2022, 7.5), _row("A", 2023, 6.5),   # Ametista -> Agata: drop
            _row("B", 2022, 6.5), _row("B", 2023, 7.2),   # Agata -> Ametista: no drop
            _row("C", 2022, 5.0), _row("C", 2023, 4.0),   # Quartzo: not eligible
            _row("D", 2022, 8.5)]                         # no next year: no label
    pairs = features.build_training_pairs(features.build_inputs(_silver(rows)))
    assert dict(zip(pairs["ra"], pairs[features.TARGET])) == {"A": 1, "B": 0}


def test_model_inputs_never_include_identifiers_or_sensitive_columns():
    assert not set(features.RAW_INPUT) & set(features.EXCLUDED)
    assert not set(features.MODEL_NUMERIC + features.MODEL_CATEGORICAL) & set(features.EXCLUDED)
    assert features.TARGET not in features.RAW_INPUT


def test_inputs_match_signature_types():
    inputs = features.build_inputs(_silver([_row("A", 2022, 6.8), _row("A", 2023, 7.3)]))
    assert all(inputs[c].dtype == "float64" for c in features.RAW_NUMERIC)


def test_feature_builder_distances_and_history():
    inputs = features.build_inputs(_silver([_row("A", 2022, 6.8), _row("A", 2023, 7.3)]))
    fb = features.FeatureBuilder().fit(inputs[features.RAW_INPUT])
    out = fb.transform(inputs[features.RAW_INPUT]).iloc[1]
    assert np.isclose(out["dist_limite_inferior"], 0.3)
    assert np.isclose(out["dist_limite_superior"], 0.7)
    assert np.isclose(out["delta_inde"], 0.5)
    assert out["subiu_pedra_antes"] == 1.0 and out["caiu_pedra_antes"] == 0.0


def test_2025_ids_are_relinked_by_inde_history():
    rows = [_row("RA-1", 2024, 7.123456), _row("RA-2", 2024, 6.654321),
            _row("RA-2", 2025, 6.2, inde_ano_anterior=7.123456),   # reissued code: really the RA-1 student
            _row("RA-9", 2025, 8.0, inde_ano_anterior=9.999999)]   # no match: must not link to anyone
    frames = {y: g.reset_index(drop=True) for y, g in _silver(rows).groupby("ano")}
    linked = data.link_student_ids(frames)[2025]
    assert linked["ra"].tolist() == ["RA-1", "2025|RA-9"]
    assert linked["ra_original"].tolist() == ["RA-2", "RA-9"]


def test_one_standard_error_rule_picks_simplest_tied_model():
    from types import SimpleNamespace
    from passos import train
    res = {f: SimpleNamespace(family=f, cv_pr_auc=cv, cv_pr_auc_se=0.02) for f, cv in
           [("baseline", 0.38), ("logreg", 0.471), ("lightgbm", 0.478), ("catboost", 0.482)]}
    rule = {"rule": "one_standard_error", "simplicity_order": ["logreg", "lightgbm", "catboost"]}
    assert train.select_candidate(res, rule) == "logreg"
    assert train.select_candidate(res, None) == "catboost"
    res["logreg"].cv_pr_auc = 0.45  # no longer tied
    assert train.select_candidate(res, rule) == "lightgbm"


def test_type_check_flags_unexpected_text_but_tolerates_incluir():
    from passos import quality
    sheet = pd.DataFrame({"RA": ["a", "b", "c"], "INDE 2024": ["7.1", "INCLUIR", "sete"], "IAN": [5, 10, None]})
    res = {r.check: r for r in quality.check_types({2024: sheet})}
    assert res["tipo_numerico_inde"].valor == 1 and not res["tipo_numerico_inde"].passou
    assert res["tipo_numerico_ian"].passou
