import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from passos import data, eda, features  # noqa: E402


def _silver():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(60):
        inde = {y: float(np.clip(rng.normal(7.2, 0.8), 3, 9.8)) for y in data.YEARS}
        for year in data.YEARS:
            pedra = data.pedra_from_inde(pd.Series([inde[year]])).iloc[0]
            rows.append({c: np.nan for c in data.SILVER_COLUMNS} | {
                "ra": f"RA-{i}", "ano": year, "inde": inde[year], "pedra": pedra, "pedra_rank": data.PEDRA_RANK[pedra],
                "fase": i % 8, "idade": 10 + i % 8, "ano_ingresso": 2020, "instituicao": "publica" if i % 3 else "privada",
                "genero": "F" if i % 2 else "M", "casa_magica": False, "defasagem": 0,
                **{ind.lower(): float(rng.uniform(4, 10)) for ind in data.INDICATORS}})
    return pd.DataFrame(rows)


def test_summary_and_figures_run_on_synthetic_data():
    silver = _silver()
    pairs = features.build_training_pairs(features.build_inputs(silver))
    tables = eda.summary(silver, pairs)
    assert set(tables) == {"alunos_por_ano", "nulos_por_ano_pct", "faixas_inde_por_pedra",
                           "indicadores_media_por_ano", "taxa_queda_por_segmento", "correlacao_com_alvo"}
    seg = tables["taxa_queda_por_segmento"]
    by_year = seg[seg["segmento"] == "ano"]
    assert by_year["pares"].sum() == len(pairs)
    assert set(eda.all_figures(silver, pairs)) == set(eda.FIGURES)


def test_distance_to_lower_cutoff():
    d = eda.dist_to_lower(pd.Series([6.1, 7.9, 8.0]), pd.Series([1, 2, 3]))
    assert np.allclose(d, [0.1, 0.9, 0.0])
