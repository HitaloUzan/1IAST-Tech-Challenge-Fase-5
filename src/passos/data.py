"""Load and harmonize the PEDE 2022-2025 sheets into one long table (one row per student-year)."""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

YEARS = (2022, 2023, 2024, 2025)
SHEETS = {year: f"PEDE{year}" for year in YEARS}

INDICATORS = ["IAN", "IDA", "IEG", "IAA", "IPS", "IPP", "IPV"]
PEDRA_ORDER = ["Quartzo", "Agata", "Ametista", "Topazio"]
PEDRA_RANK = {name: rank for rank, name in enumerate(PEDRA_ORDER)}
# Cutoffs observed in every year of the data (Quartzo < 6, Agata < 7, Ametista < 8, Topazio >= 8).
PEDRA_CUTOFFS = [6.0, 7.0, 8.0]

SILVER_COLUMNS = [
    "ra", "ra_original", "ano", "fase", "fase_raw", "turma", "idade", "genero", "instituicao",
    "ano_ingresso", "inde", "pedra", "pedra_rank", *[c.lower() for c in INDICATORS],
    "nota_mat", "nota_por", "nota_ing", "defasagem", "casa_magica",
    "inde_ano_anterior", "pedra_ano_anterior", "n_pedras_historico",
]


def strip_accents(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def normalize_column(name: object) -> str:
    text = strip_accents(str(name)).strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def normalize_pedra(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = strip_accents(str(value)).strip().capitalize()
    return text if text in PEDRA_RANK else None


def pedra_from_inde(inde: pd.Series) -> pd.Series:
    bins = [-np.inf, *PEDRA_CUTOFFS, np.inf]
    return pd.cut(inde, bins=bins, labels=PEDRA_ORDER, right=False).astype(object).where(inde.notna())


def to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def parse_age(series: pd.Series) -> pd.Series:
    """2023 ages were stored as Excel serial dates (1900-01-08 means 8 years old)."""
    def one(value: object) -> float:
        if isinstance(value, (pd.Timestamp,)) or hasattr(value, "year") and hasattr(value, "day"):
            return float(value.day) if value.year == 1900 else np.nan
        try:
            return float(value)
        except (TypeError, ValueError):
            text = str(value)
            match = re.match(r"1900-01-(\d{2})", text)
            return float(match.group(1)) if match else np.nan
    return series.map(one)


def parse_fase(raw: pd.Series, year: int) -> pd.Series:
    """Map the phase to the 2022-2024 scale (ALFA=0 ... 9) so years are comparable.

    2024 and 2025 mix phase and class code ("7E"); 2025 renumbered the phases
    (official equivalence table in "PEDE: Pontos importantes - 2025").
    """
    text = raw.astype(str).str.upper().str.strip()
    alfa = text.str.contains("ALFA")
    number = to_number(text.str.extract(r"(\d+)")[0])
    fase = number.where(~alfa, 0.0)
    if year == 2025:
        map_2025 = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 5, 8: 6, 9: 6, 10: 7, 11: 7, 12: 8, 13: 9}
        fase = fase.map(map_2025)
    return fase


def numeric_sources(year: int) -> dict[str, tuple[str, ...]]:
    """Silver numeric column -> candidate raw column names (normalized) in that year's sheet."""
    yy, prev_yy = str(year)[2:], str(year - 1)[2:]
    return {
        "inde": (f"inde_{year}", f"inde_{yy}"),
        "ano_ingresso": ("ano_ingresso",),
        **{ind.lower(): (ind.lower(),) for ind in INDICATORS},
        "nota_mat": ("matem", "mat"),
        "nota_por": ("portug", "por"),
        "nota_ing": ("ingles", "ing"),
        "defasagem": ("defasagem", "defas"),
        "inde_ano_anterior": (f"inde_{prev_yy}", f"inde_{year - 1}"),
    }


def raw_column(df: pd.DataFrame, *candidates: str) -> pd.Series:
    cols = {normalize_column(c): c for c in df.columns}
    for cand in candidates:
        if cand in cols:
            return df[cols[cand]]
    return pd.Series(np.nan, index=df.index)


def harmonize_year(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Turn one raw sheet into the common silver schema."""
    cols = {normalize_column(c): c for c in df.columns}
    yy = str(year)[2:]

    def col(*candidates: str) -> pd.Series:
        return raw_column(df, *candidates)

    numeric = {name: to_number(col(*cands)) for name, cands in numeric_sources(year).items()}
    pedra = col(f"pedra_{year}", f"pedra_{yy}").map(normalize_pedra)
    fase_raw = col("fase").astype(str)

    out = pd.DataFrame({
        "ra": col("ra").astype(str).str.strip(),
        "ano": year,
        "fase": parse_fase(col("fase"), year),
        "fase_raw": fase_raw,
        "turma": col("turma").astype(str),
        "idade": parse_age(col(f"idade_{yy}", "idade")),
        "genero": col("genero").map(lambda v: {"menina": "F", "feminino": "F", "menino": "M", "masculino": "M"}.get(str(v).strip().lower())),
        "instituicao": col("instituicao_de_ensino").astype(str).map(_instituicao),
        "pedra": pedra,
        **numeric,
    })
    out["casa_magica"] = (year == 2025) & fase_raw.str.upper().str.match(r"^11")

    prev_yy = str(year - 1)[2:]
    out["pedra_ano_anterior"] = col(f"pedra_{prev_yy}", f"pedra_{year - 1}").map(normalize_pedra)
    hist = [c for c in ("pedra_20", "pedra_21", "pedra_22", "pedra_23", "pedra_24") if c in cols and int("20" + c[-2:]) < year]
    out["n_pedras_historico"] = df[[cols[c] for c in hist]].notna().sum(axis=1) if hist else 0
    return out


def _instituicao(value: object) -> str:
    text = strip_accents(str(value)).lower()
    if "publica" in text:
        return "publica"
    if "privada" in text or "decisao" in text or "jp ii" in text or "bolsista" in text:
        return "privada"
    if "concluiu" in text or "formado" in text:
        return "concluiu"
    return "outro"


RENUMBERED_ID_YEARS = (2025,)


def link_student_ids(frames: dict[int, pd.DataFrame]) -> dict[int, pd.DataFrame]:
    """Give every row a student id that is stable across years.

    In 2025 the RA was reissued: the same code points to a different student (birth date and the
    INDE history columns do not match the 2024 sheet). Each 2025 row carries its own previous-year
    INDE ("INDE 24", many decimals), which works as a fingerprint to find the 2024 record. Rows that
    cannot be matched get an id that never collides with earlier years, so no false link is created.
    """
    out = {}
    for year, df in frames.items():
        df = df.copy()
        df["ra_original"] = df["ra"]
        if year in RENUMBERED_ID_YEARS and (year - 1) in frames:
            prev = frames[year - 1]
            key_prev = prev["inde"].round(6)
            unique_prev = prev.loc[key_prev.notna() & ~key_prev.duplicated(keep=False)]
            lookup = dict(zip(unique_prev["inde"].round(6), unique_prev["ra"]))
            matched = df["inde_ano_anterior"].round(6).map(lookup)
            matched = matched.where(~(matched.notna() & matched.duplicated(keep=False)))  # ambiguous: do not link
            df["ra"] = matched.where(matched.notna(), f"{year}|" + df["ra_original"].astype(str))
        out[year] = df
    return out


def build_silver(sheets: dict[int, pd.DataFrame]) -> pd.DataFrame:
    frames = link_student_ids({year: harmonize_year(df, year) for year, df in sheets.items()})
    silver = pd.concat(frames.values(), ignore_index=True)
    # Pedra is derived from INDE with fixed cutoffs; recompute where the sheet has gaps ("INCLUIR", blanks).
    derived = pedra_from_inde(silver["inde"])
    silver["pedra"] = silver["pedra"].where(silver["pedra"].notna(), derived)
    silver["pedra_rank"] = silver["pedra"].map(PEDRA_RANK)
    for ind in INDICATORS:
        silver[ind.lower()] = silver[ind.lower()].clip(0, 10)
    return silver[SILVER_COLUMNS]


def read_excel_sheets(path: str) -> dict[int, pd.DataFrame]:
    return {year: pd.read_excel(path, sheet_name=name) for year, name in SHEETS.items()}
