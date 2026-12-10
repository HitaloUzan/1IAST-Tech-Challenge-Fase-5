"""Client that calls the Model Serving endpoint over REST and explains the answer.

Usage (credentials only from environment variables, never in code):
    export DATABRICKS_HOST=https://<workspace>.cloud.databricks.com
    export DATABRICKS_TOKEN=<personal access token>
    python scripts/consultar_endpoint.py                 # example student
    python scripts/consultar_endpoint.py aluno.json      # your own JSON with the input fields
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

ENDPOINT = os.environ.get("PASSOS_ENDPOINT", "passos-risco-queda-pedra")

EXEMPLO = {
    "fase": 3, "idade": 12, "anos_programa": 2, "inde": 7.1, "ian": 10.0, "ida": 5.8, "ieg": 7.0, "iaa": 9.0,
    "ips": 6.5, "ipp": 7.0, "ipv": 6.8, "nota_mat": 5.5, "nota_por": 6.1, "nota_ing": None, "defasagem": 0,
    "inde_ano_anterior": 7.6, "pedra_rank_ano_anterior": 2, "instituicao": "publica",
}


def call(records: list[dict]) -> dict:
    host = os.environ["DATABRICKS_HOST"].rstrip("/")
    token = os.environ["DATABRICKS_TOKEN"]
    req = urllib.request.Request(
        f"{host}/serving-endpoints/{ENDPOINT}/invocations",
        data=json.dumps({"dataframe_records": records}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return {"erro_http": err.code, "detalhe": err.read().decode()[:500]}


def explain(pred: dict) -> str:
    if pred.get("status") != "ok":
        return f"Entrada recusada: {', '.join(json.loads(pred['erros']))}"
    fatores = json.loads(pred["fatores"])
    ausentes = json.loads(pred["campos_ausentes"])
    linhas = [
        f"Probabilidade estimada de cair de Pedra no próximo ano: {pred['prob_queda']:.0%} "
        f"(faixa plausível {pred['prob_min']:.0%} a {pred['prob_max']:.0%}).",
        f"Prioridade de acompanhamento sugerida: {pred['prioridade'].upper()}.",
    ]
    if fatores:
        linhas.append("O que mais pesou para o risco: " + "; ".join(
            f"{f['fator']} {f.get('sentido', '')} ({f.get('valor', '-')})" for f in fatores))
    if ausentes:
        linhas.append(f"Atenção: estimativa feita sem {', '.join(ausentes)} (dados ausentes foram imputados).")
    linhas.append(pred["aviso"])
    return "\n".join(linhas)


def main() -> None:
    records = [EXEMPLO]
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as fh:
            data = json.load(fh)
        records = data if isinstance(data, list) else [data]
    answer = call(records)
    if "predictions" not in answer:
        print("Falha na chamada:", json.dumps(answer, ensure_ascii=False, indent=2))
        sys.exit(1)
    for pred in answer["predictions"]:
        print(explain(pred))
        print("-" * 60)


if __name__ == "__main__":
    main()
