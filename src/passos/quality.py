"""Data quality checks. Each check returns rows for a results table: blocking checks stop the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from passos.data import INDICATORS, PEDRA_ORDER


@dataclass
class CheckResult:
    camada: str
    check: str
    ano: int | None
    valor: float
    limite: str
    passou: bool
    bloqueante: bool
    detalhe: str = ""


def _ratio(mask: pd.Series) -> float:
    return float(mask.mean()) if len(mask) else 0.0


def check_silver(silver: pd.DataFrame) -> list[CheckResult]:
    out: list[CheckResult] = []
    for ano, df in silver.groupby("ano"):
        ano = int(ano)
        dup = int(df["ra"].duplicated().sum())
        out.append(CheckResult("silver", "ra_unico_por_ano", ano, dup, "== 0", dup == 0, True))
        null_ra = int((df["ra"].isna() | (df["ra"] == "nan")).sum())
        out.append(CheckResult("silver", "ra_nao_nulo", ano, null_ra, "== 0", null_ra == 0, True))

        null_inde = _ratio(df["inde"].isna())
        out.append(CheckResult("silver", "inde_nulo_pct", ano, null_inde, "<= 0.10", null_inde <= 0.10, False,
                               "alunos sem avaliacao completa no ano"))
        for ind in [i.lower() for i in INDICATORS] + ["inde"]:
            s = df[ind].dropna()
            bad = int(((s < 0) | (s > 10)).sum())
            out.append(CheckResult("silver", f"faixa_0_10_{ind}", ano, bad, "== 0", bad == 0, True))
            null_pct = _ratio(df[ind].isna())
            out.append(CheckResult("silver", f"nulo_pct_{ind}", ano, null_pct, "<= 0.15", null_pct <= 0.15, False))

        idade = df["idade"].dropna()
        bad_age = int(((idade < 5) | (idade > 30)).sum())
        out.append(CheckResult("silver", "idade_plausivel_5_30", ano, bad_age, "== 0", bad_age == 0, True))
        miss_age = _ratio(df["idade"].isna())
        out.append(CheckResult("silver", "idade_nula_pct", ano, miss_age, "== 0", miss_age == 0, False))

        fase_null = _ratio(df["fase"].isna())
        out.append(CheckResult("silver", "fase_mapeada", ano, fase_null, "== 0", fase_null == 0, True))

        pedra_bad = int((~df["pedra"].isin(PEDRA_ORDER) & df["inde"].notna()).sum())
        out.append(CheckResult("silver", "pedra_valida_quando_ha_inde", ano, pedra_bad, "== 0", pedra_bad == 0, True))

        ida_calc = df[["nota_mat", "nota_por", "nota_ing"]].mean(axis=1)
        both = df["ida"].notna() & ida_calc.notna() & df["nota_ing"].notna()
        diff = float((df.loc[both, "ida"] - ida_calc[both]).abs().median()) if both.any() else 0.0
        out.append(CheckResult("silver", "ida_coerente_com_notas", ano, diff, "<= 0.5", diff <= 0.5, False,
                               "IDA = media das notas (dicionario)"))
    return out


def check_pairs(pairs: pd.DataFrame, target: str) -> list[CheckResult]:
    out: list[CheckResult] = []
    for ano, df in pairs.groupby("ano"):
        rate = float(df[target].mean())
        out.append(CheckResult("gold", "taxa_alvo", int(ano), rate, "0.05 a 0.60", 0.05 <= rate <= 0.60, True,
                               f"n={len(df)}"))
        out.append(CheckResult("gold", "n_exemplos", int(ano), len(df), ">= 300", len(df) >= 300, True))
    dup = int(pairs.duplicated(["ra", "ano"]).sum())
    out.append(CheckResult("gold", "par_aluno_ano_unico", None, dup, "== 0", dup == 0, True))
    return out


def to_frame(results: list[CheckResult]) -> pd.DataFrame:
    return pd.DataFrame([asdict(r) for r in results])


def blocking_failures(results: list[CheckResult]) -> list[CheckResult]:
    return [r for r in results if r.bloqueante and not r.passou]
