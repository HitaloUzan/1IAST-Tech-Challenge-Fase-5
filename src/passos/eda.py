"""Exploratory analysis: summary tables and figures shared by the Databricks notebook and the local script."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import INDICATORS, PEDRA_CUTOFFS, PEDRA_ORDER  # noqa: E402
from .features import RAW_NUMERIC, TARGET  # noqa: E402

IND = [c.lower() for c in INDICATORS]
PEDRA_LABEL = {0: "Quartzo", 1: "Ágata", 2: "Ametista", 3: "Topázio"}
FASE_GROUPS = [(0, 0, "ALFA"), (1, 2, "1-2"), (3, 4, "3-4"), (5, 9, "5+")]
MAGENTA, GRAY, TEAL, AMBER = "#ED145B", "#6B7280", "#0F766E", "#D97706"
YEAR_COLORS = {2022: "#CBD5E1", 2023: "#94A3B8", 2024: "#475569", 2025: MAGENTA}
# Old dictionary (PEDE 2020-2021) cutoffs, kept only to show they do not match 2022-2025.
OLD_DICT_CUTOFFS = [5.506, 6.868, 8.230]

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "font.size": 9})


def fase_group(fase: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=fase.index, dtype="object")
    for lo, hi, name in FASE_GROUPS:
        out[(fase >= lo) & (fase <= hi)] = name
    return out


def dist_to_lower(inde: pd.Series, rank: pd.Series) -> pd.Series:
    lower = rank.map({1: PEDRA_CUTOFFS[0], 2: PEDRA_CUTOFFS[1], 3: PEDRA_CUTOFFS[2]})
    return inde - lower


def missing_by_year(silver: pd.DataFrame) -> pd.DataFrame:
    cols = ["inde", *IND, "nota_mat", "nota_por", "nota_ing", "idade", "defasagem", "inde_ano_anterior"]
    return (silver.groupby("ano")[cols].apply(lambda d: d.isna().mean() * 100)).T.round(1)


def pedra_ranges(silver: pd.DataFrame) -> pd.DataFrame:
    df = silver.dropna(subset=["inde", "pedra"])
    out = df.groupby(["ano", "pedra"])["inde"].agg(minimo="min", maximo="max", alunos="count").reset_index()
    out["pedra"] = pd.Categorical(out["pedra"], PEDRA_ORDER, ordered=True)
    return out.sort_values(["ano", "pedra"]).round(3)


def target_by_segment(pairs: pd.DataFrame) -> pd.DataFrame:
    df = pairs.assign(
        pedra=pairs["pedra_rank"].map(PEDRA_LABEL),
        grupo_fase=fase_group(pairs["fase"]),
        distancia_limite=pd.cut(dist_to_lower(pairs["inde"], pairs["pedra_rank"]), [0, 0.25, 0.5, 1, 99],
                                right=False, labels=["< 0,25", "0,25-0,5", "0,5-1", ">= 1"]),
    )
    rows = []
    for seg in ["ano", "pedra", "grupo_fase", "instituicao", "distancia_limite"]:
        g = df.groupby(seg, observed=True)[TARGET].agg(pares="size", taxa_queda="mean").reset_index()
        rows.append(g.rename(columns={seg: "valor"}).assign(segmento=seg))
    out = pd.concat(rows)[["segmento", "valor", "pares", "taxa_queda"]]
    out["valor"] = out["valor"].astype(str)
    return out.round(3).reset_index(drop=True)


def target_correlations(pairs: pd.DataFrame) -> pd.Series:
    df = pairs.assign(dist_limite_inferior=dist_to_lower(pairs["inde"], pairs["pedra_rank"]))
    cols = [c for c in RAW_NUMERIC if c != "pedra_rank_ano_anterior"] + ["dist_limite_inferior"]
    return df[cols + [TARGET]].corr(method="spearman")[TARGET].drop(TARGET).sort_values()


def summary(silver: pd.DataFrame, pairs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "alunos_por_ano": silver.groupby("ano").agg(alunos=("ra", "size"), sem_inde=("inde", lambda s: s.isna().sum()),
                                                    inde_medio=("inde", "mean")).round(2).reset_index(),
        "nulos_por_ano_pct": missing_by_year(silver).rename_axis("coluna").reset_index(),
        "faixas_inde_por_pedra": pedra_ranges(silver),
        "indicadores_media_por_ano": silver.groupby("ano")[[*IND, "inde"]].mean().round(2).reset_index(),
        "taxa_queda_por_segmento": target_by_segment(pairs),
        "correlacao_com_alvo": target_correlations(pairs).round(3).rename_axis("feature").rename("spearman").reset_index(),
    }


def fig_volume_and_missing(silver: pd.DataFrame):
    miss = missing_by_year(silver)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    counts = silver.groupby("ano").size()
    no_inde = silver.groupby("ano")["inde"].apply(lambda s: s.isna().sum())
    a.bar(counts.index.astype(str), counts - no_inde, color=GRAY, label="com INDE")
    a.bar(counts.index.astype(str), no_inde, bottom=counts - no_inde, color=MAGENTA, label="sem INDE")
    for x, v in zip(counts.index.astype(str), counts):
        a.text(x, v + 15, str(v), ha="center")
    a.set_title("Alunos por ano"); a.legend(frameon=False, loc="lower right")
    im = b.imshow(miss.values, cmap="RdPu", vmin=0, vmax=100, aspect="auto")
    b.set_xticks(range(miss.shape[1]), miss.columns); b.set_yticks(range(miss.shape[0]), miss.index)
    for i in range(miss.shape[0]):
        for j in range(miss.shape[1]):
            v = miss.values[i, j]
            b.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 50 else "black")
    b.set_title("% de nulos por coluna e ano"); fig.colorbar(im, ax=b, shrink=0.8)
    fig.tight_layout()
    return fig


def fig_pedra_cutoffs(silver: pd.DataFrame):
    df = silver.dropna(subset=["inde", "pedra"])
    fig, ax = plt.subplots(figsize=(11, 4.2))
    colors = dict(zip(PEDRA_ORDER, ["#94A3B8", TEAL, "#7C3AED", AMBER]))
    rng = np.random.default_rng(0)
    for i, year in enumerate(sorted(df["ano"].unique())):
        d = df[df["ano"] == year]
        for pedra in PEDRA_ORDER:
            v = d.loc[d["pedra"] == pedra, "inde"]
            ax.scatter(i + rng.uniform(-0.3, 0.3, len(v)), v, s=4, alpha=0.5, color=colors[pedra],
                       label=PEDRA_LABEL[PEDRA_ORDER.index(pedra)] if i == 0 else None)
    for c in PEDRA_CUTOFFS:
        ax.axhline(c, color="black", lw=1)
    for c in OLD_DICT_CUTOFFS:
        ax.axhline(c, color=MAGENTA, lw=1, ls="--")
    ax.plot([], [], color="black", lw=1, label="régua usada (6 / 7 / 8)")
    ax.plot([], [], color=MAGENTA, lw=1, ls="--", label="faixas do dicionário 2020-21")
    ax.set_xticks(range(4), ["2022", "2023", "2024", "2025"]); ax.set_ylabel("INDE")
    ax.set_title("INDE de cada aluno colorido pela Pedra da planilha: a régua 6 / 7 / 8 separa as Pedras (99,3% de concordância)")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.3), markerscale=4)
    fig.tight_layout()
    return fig


def fig_indicators_by_year(silver: pd.DataFrame):
    cols = [*IND, "inde"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4), sharey=True)
    years = sorted(silver["ano"].unique())
    for ax, col in zip(axes.flat, cols):
        data = [silver.loc[silver["ano"] == y, col].dropna() for y in years]
        bp = ax.boxplot([d for d in data if len(d)], patch_artist=True, widths=0.6, showfliers=False,
                        medianprops={"color": "black"})
        present = [y for y, d in zip(years, data) if len(d)]
        for patch, y in zip(bp["boxes"], present):
            patch.set_facecolor(YEAR_COLORS[y])
        ax.set_xticks(range(1, len(present) + 1), [str(y)[2:] for y in present])
        ax.set_title(col.upper())
    fig.suptitle("Distribuição dos indicadores por ano (IPP não existe em 2022; 2025 em magenta)", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_correlation(silver: pd.DataFrame):
    cols = [*IND, "inde"]
    corr = silver[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(corr.values, cmap="RdPu", vmin=-0.2, vmax=1)
    labels = [c.upper() for c in cols]
    ax.set_xticks(range(len(cols)), labels); ax.set_yticks(range(len(cols)), labels)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "black")
    ax.set_title("Correlação (Spearman) entre indicadores")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def fig_transitions(pairs: pd.DataFrame):
    m = pd.crosstab(pairs["pedra_rank"], pairs["pedra_rank_t1"], normalize="index") * 100
    m = m.reindex(index=[1, 2, 3], columns=[0, 1, 2, 3], fill_value=0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    im = a.imshow(m.values, cmap="RdPu", vmin=0, vmax=70)
    a.set_xticks(range(4), [PEDRA_LABEL[c] for c in m.columns]); a.set_yticks(range(3), [PEDRA_LABEL[r] for r in m.index])
    a.set_xlabel("Pedra em t+1"); a.set_ylabel("Pedra em t")
    for i in range(3):
        for j in range(4):
            fall = j < i + 1
            a.text(j, i, f"{m.values[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                   fontweight="bold" if fall else "normal", color="white" if m.values[i, j] > 45 else "black")
    a.set_title("Transição de Pedra (linha = 100%); queda = à esquerda da diagonal")
    fig.colorbar(im, ax=a, shrink=0.8)
    rate = pairs.groupby("ano_alvo")[TARGET].agg(["mean", "size"])
    bars = b.bar([f"{y-1}→{y}" for y in rate.index], rate["mean"] * 100,
                 color=[GRAY, GRAY, MAGENTA][: len(rate)])
    for bar, (_, r) in zip(bars, rate.iterrows()):
        b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{r['mean']:.0%}\n(n={int(r['size'])})",
               ha="center", fontsize=8)
    b.set_ylim(0, 50); b.set_ylabel("% de pares com queda")
    b.set_title("Taxa de queda por par de anos (magenta = teste)")
    fig.tight_layout()
    return fig


def fig_target_segments(pairs: pd.DataFrame):
    seg = target_by_segment(pairs)
    order = {"pedra": ["Ágata", "Ametista", "Topázio"], "grupo_fase": ["ALFA", "1-2", "3-4", "5+"],
             "distancia_limite": ["< 0,25", "0,25-0,5", "0,5-1", ">= 1"], "instituicao": ["publica", "privada"]}
    titles = {"pedra": "por Pedra em t", "grupo_fase": "por grupo de fase", "distancia_limite":
              "por distância do INDE ao limite inferior da Pedra", "instituicao": "por instituição"}
    base = pairs[TARGET].mean() * 100
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True, gridspec_kw={"width_ratios": [3, 4, 4, 2]})
    for ax, key in zip(axes, order):
        d = seg[seg["segmento"] == key].set_index("valor").reindex(order[key]).dropna()
        bars = ax.bar(d.index, d["taxa_queda"] * 100, color=GRAY)
        for bar, (_, r) in zip(bars, d.iterrows()):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{r['taxa_queda']:.0%}\nn={int(r['pares'])}",
                    ha="center", fontsize=8)
        ax.axhline(base, color=MAGENTA, ls="--", lw=1)
        ax.set_title(titles[key], fontsize=9)
    axes[0].set_ylabel("% de queda de Pedra"); axes[0].set_ylim(0, 65)
    fig.suptitle(f"Taxa de queda por segmento (linha magenta = média geral, {base:.0f}%)", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_target_correlation(pairs: pd.DataFrame):
    corr = target_correlations(pairs)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    colors = [MAGENTA if c == "dist_limite_inferior" else (TEAL if v < 0 else AMBER) for c, v in corr.items()]
    ax.barh(corr.index, corr.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("correlação de Spearman com cai_pedra")
    ax.set_title("Relação de cada entrada com a queda\n(negativo = menos quedas; positivo = mais quedas; associação, não causa)")
    fig.tight_layout()
    return fig


FIGURES = {
    "01_volume_e_nulos": fig_volume_and_missing,
    "02_regua_pedra": fig_pedra_cutoffs,
    "03_indicadores_por_ano": fig_indicators_by_year,
    "04_correlacao_indicadores": fig_correlation,
    "05_transicoes_pedra": fig_transitions,
    "06_queda_por_segmento": fig_target_segments,
    "07_correlacao_com_alvo": fig_target_correlation,
}
USES_PAIRS = {"05_transicoes_pedra", "06_queda_por_segmento", "07_correlacao_com_alvo"}


def all_figures(silver: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    return {name: fn(pairs if name in USES_PAIRS else silver) for name, fn in FIGURES.items()}
