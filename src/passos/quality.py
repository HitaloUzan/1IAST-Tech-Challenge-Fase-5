"""Data quality checks. Each check returns rows for a results table: blocking checks stop the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from passos.data import INDICATORS, PEDRA_ORDER, numeric_sources, raw_column

# Known non-numeric placeholders in numeric fields (documented in the README); anything else blocks the pipeline.
ALLOWED_TEXT = {"INCLUIR"}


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


def check_types(sheets: dict[int, pd.DataFrame]) -> list[CheckResult]:
    """Numeric fields: count filled raw values that are not numbers (they would silently become null)."""
    out: list[CheckResult] = []
    for ano, df in sheets.items():
        for name, cands in numeric_sources(int(ano)).items():
            raw = raw_column(df, *cands)
            text = raw.astype(str).str.strip()
            filled = raw.notna() & text.ne("") & text.str.lower().ne("none")
            bad = filled & pd.to_numeric(raw, errors="coerce").isna()
            unexpected = bad & ~text.str.upper().isin(ALLOWED_TEXT)
            n_bad, n_unexp = int(bad.sum()), int(unexpected.sum())
            detail = f"{n_bad - n_unexp} placeholders conhecidos ({', '.join(sorted(ALLOWED_TEXT))}) viram nulo" if n_bad else ""
            out.append(CheckResult("bronze", f"tipo_numerico_{name}", int(ano), n_unexp, "== 0", n_unexp == 0, True, detail))
    return out


def check_silver_schema(silver: pd.DataFrame) -> list[CheckResult]:
    numeric = ["ano", "fase", "idade", "inde", *[i.lower() for i in INDICATORS], "nota_mat", "nota_por", "nota_ing",
               "defasagem", "inde_ano_anterior", "ano_ingresso"]
    wrong = [c for c in numeric if not pd.api.types.is_numeric_dtype(silver[c])]
    return [CheckResult("silver", "esquema_tipos_numericos", None, len(wrong), "== 0", not wrong, True, ", ".join(wrong))]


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


def check_linkage(silver: pd.DataFrame) -> list[CheckResult]:
    """The student id must point to the same person across years.

    Each sheet repeats the previous year's INDE; for a correct link it must equal the INDE
    recorded in the previous sheet. This is what revealed that 2025 reissued the RA codes.
    """
    out: list[CheckResult] = []
    prev = silver[["ra", "ano", "inde"]].assign(ano=lambda d: d["ano"] + 1).rename(columns={"inde": "inde_prev"})
    joined = silver.merge(prev, on=["ra", "ano"], how="inner")
    for ano, df in joined.groupby("ano"):
        both = df["inde_ano_anterior"].notna() & df["inde_prev"].notna()
        agree = float((df.loc[both, "inde_ano_anterior"] - df.loc[both, "inde_prev"]).abs().lt(1e-4).mean()) if both.any() else 1.0
        out.append(CheckResult("silver", "historico_inde_coerente_no_vinculo", int(ano), agree, ">= 0.98", agree >= 0.98, True,
                               f"n={int(both.sum())} alunos ligados ao ano anterior"))
    for ano, df in silver.groupby("ano"):
        has_hist = df["inde_ano_anterior"].notna()
        if not has_hist.any() or int(ano) == int(silver["ano"].min()):
            continue
        linked = df.loc[has_hist, "ra"].isin(silver.loc[silver["ano"] == ano - 1, "ra"])
        rate = float(linked.mean())
        out.append(CheckResult("silver", "vinculo_com_ano_anterior_pct", int(ano), rate, ">= 0.90", rate >= 0.90, False,
                               "alunos com INDE do ano anterior encontrados na aba anterior"))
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
