"""Generate the exploratory analysis figures and tables locally into docs/eda/.

Usage: python scripts/gerar_eda.py data/BASE_DE_DADOS_PEDE_DATATHON.xlsx
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from passos import data, eda, features  # noqa: E402


def main(path: str) -> None:
    out = os.path.join(ROOT, "docs", "eda")
    os.makedirs(out, exist_ok=True)
    silver = data.build_silver(data.read_excel_sheets(path))
    pairs = features.build_training_pairs(features.build_inputs(silver))
    for name, fig in eda.all_figures(silver, pairs).items():
        fig.savefig(os.path.join(out, f"{name}.png"), bbox_inches="tight")
    for name, table in eda.summary(silver, pairs).items():
        table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    print(f"figuras e tabelas em {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "BASE_DE_DADOS_PEDE_DATATHON.xlsx"))
