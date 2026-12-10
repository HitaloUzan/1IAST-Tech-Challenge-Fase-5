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


def test_training_pairs_label_and_exclusions():
    rows = []
    for ra, ano, inde in [("A", 2022, 7.5), ("A", 2023, 6.5),   # Ametista -> Agata: drop
                          ("B", 2022, 6.5), ("B", 2023, 7.2),   # Agata -> Ametista: no drop
                          ("C", 2022, 5.0), ("C", 2023, 4.0),   # Quartzo: not eligible
                          ("D", 2022, 8.5)]:                    # no next year: no label
        pedra = data.pedra_from_inde(pd.Series([inde])).iloc[0]
        rows.append({"ra": ra, "ano": ano, "inde": inde, "pedra": pedra, "pedra_rank": data.PEDRA_RANK[pedra],
                     "fase": 2, "ano_ingresso": 2020, **{i.lower(): 7.0 for i in data.INDICATORS}})
    pairs = features.build_training_pairs(features.build_features(_silver(rows)))
    assert dict(zip(pairs["ra"], pairs[features.TARGET])) == {"A": 1, "B": 0}


def test_features_never_include_identifiers_or_sensitive_columns():
    assert not set(features.FEATURES) & set(features.EXCLUDED)
    assert features.TARGET not in features.FEATURES


def test_distance_to_lower_cutoff():
    rows = [{"ra": "A", "ano": 2023, "inde": 7.3, "pedra": "Ametista", "pedra_rank": 2, "fase": 1,
             **{i.lower(): 7.0 for i in data.INDICATORS}}]
    feat = features.build_features(_silver(rows))
    assert np.isclose(feat["dist_limite_inferior"].iloc[0], 0.3)
    assert np.isclose(feat["dist_limite_superior"].iloc[0], 0.7)
