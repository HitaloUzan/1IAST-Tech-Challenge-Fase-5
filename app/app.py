"""Passos Mágicos · apoio ao acompanhamento pedagógico (Databricks App).

Two views:
- Prioridades: batch predictions for the latest PEDE (table `previsoes`).
- Simular: sends one student's data to the Model Serving endpoint and explains the answer.
"""

from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st
from databricks import sql
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config

ENDPOINT = os.environ.get("PASSOS_ENDPOINT", "passos-risco-queda-pedra")
TABLE = os.environ.get("PASSOS_TABELA_PREVISOES", "workspace.passos_magicos.previsoes")
WAREHOUSE = os.environ.get("DATABRICKS_WAREHOUSE_ID", "")

st.set_page_config(page_title="Passos Mágicos · acompanhamento", page_icon="📘", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      .aviso {background:#fff7e6;border-left:4px solid #f0a020;padding:.75rem 1rem;border-radius:4px;font-size:.92rem}
      .faixa {font-size:2.2rem;font-weight:700;letter-spacing:-.02em}
    </style>
    """,
    unsafe_allow_html=True,
)

AVISO = ("Sinal de apoio à investigação pedagógica. Não é diagnóstico nem decisão sobre o estudante: "
         "leia junto com a avaliação da equipe.")
COR = {"alta": "#c0392b", "media": "#d68910", "baixa": "#1e8449"}


@st.cache_resource
def workspace() -> WorkspaceClient:
    return WorkspaceClient()


@st.cache_data(ttl=600)
def load_predictions() -> pd.DataFrame:
    cfg = Config()
    with sql.connect(server_hostname=cfg.host.replace("https://", ""), http_path=f"/sql/1.0/warehouses/{WAREHOUSE}",
                     credentials_provider=lambda: cfg.authenticate) as conn:
        query = (f"SELECT * FROM {TABLE} WHERE executado_em = (SELECT max(executado_em) FROM {TABLE}) "
                 "AND status = 'ok' ORDER BY prob_queda DESC")
        return pd.read_sql(query, conn)


def explain(pred: dict) -> None:
    if pred.get("status") != "ok":
        st.error("Entrada recusada: " + "; ".join(json.loads(pred["erros"])))
        return
    prio = pred["prioridade"]
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div class='faixa' style='color:{COR[prio]}'>{prio.upper()}</div>prioridade sugerida", unsafe_allow_html=True)
    c2.metric("Chance estimada de cair de Pedra", f"{pred['prob_queda']:.0%}")
    c3.metric("Faixa plausível", f"{pred['prob_min']:.0%} a {pred['prob_max']:.0%}")
    fatores = json.loads(pred["fatores"])
    if fatores:
        st.markdown("**O que mais pesou para o risco**")
        for f in fatores:
            st.markdown(f"- {f['fator']} {f.get('sentido', '')} (valor do aluno: {f.get('valor', '-')})")
    ausentes = json.loads(pred["campos_ausentes"])
    if ausentes:
        st.warning(f"Estimativa feita sem: {', '.join(ausentes)}. Os valores ausentes foram imputados.")
    st.markdown(f"<div class='aviso'>{AVISO}</div>", unsafe_allow_html=True)


st.title("Passos Mágicos · apoio ao acompanhamento")
st.caption("Probabilidade de o aluno cair de Pedra no próximo ciclo do PEDE, para priorizar conversas pedagógicas.")
tab1, tab2, tab3 = st.tabs(["Prioridades do ciclo", "Simular um aluno", "Como ler"])

with tab1:
    try:
        df = load_predictions()
    except Exception as exc:  # the simulation still works if the warehouse is stopped or unreachable
        st.info(f"Lista indisponível no momento ({type(exc).__name__}). Use a aba Simular.")
        df = pd.DataFrame()
    if not df.empty:
        ano = int(df["ano_previsto"].iloc[0])
        st.subheader(f"Previsão para {ano} · modelo versão {df['modelo_versao'].iloc[0]}")
        cols = st.columns(3)
        for col, prio in zip(cols, ["alta", "media", "baixa"]):
            col.metric(f"Prioridade {prio}", int((df["prioridade"] == prio).sum()))
        escolha = st.multiselect("Filtrar prioridade", ["alta", "media", "baixa"], default=["alta"])
        fases = sorted(df["fase"].dropna().unique())
        fase = st.multiselect("Filtrar fase", fases, default=fases)
        view = df[df["prioridade"].isin(escolha) & df["fase"].isin(fase)]
        st.dataframe(
            view[["ra", "fase", "inde", "prob_queda", "prob_min", "prob_max", "prioridade"]].rename(columns={
                "ra": "aluno (código)", "prob_queda": "chance", "prob_min": "mín", "prob_max": "máx"}),
            hide_index=True, use_container_width=True,
            column_config={"chance": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=1)},
        )
        aluno = st.selectbox("Ver detalhes do aluno", view["ra"].tolist()) if len(view) else None
        if aluno:
            explain(view[view["ra"] == aluno].iloc[0].to_dict())

with tab2:
    st.markdown("Preencha os dados do fim do ano. Campos em branco são aceitos (o modelo imputa e avisa).")
    with st.form("simular"):
        a, b, c = st.columns(3)
        fase = a.number_input("Fase (escala 2022–2024: ALFA=0)", 0, 9, 3)
        idade = b.number_input("Idade", 5, 30, 12)
        anos = c.number_input("Anos no programa", 0, 20, 2)
        inde = a.number_input("INDE do ano", 0.0, 10.0, 7.1, 0.01)
        inde_ant = b.number_input("INDE do ano anterior (0 = não tem)", 0.0, 10.0, 7.6, 0.01)
        defas = c.number_input("Defasagem", -9, 9, 0)
        vals = {}
        cols = st.columns(4)
        for i, (k, label, default) in enumerate([("ian", "IAN", 10.0), ("ida", "IDA", 5.8), ("ieg", "IEG", 7.0),
                                                 ("iaa", "IAA", 9.0), ("ips", "IPS", 6.5), ("ipp", "IPP", 7.0),
                                                 ("ipv", "IPV", 6.8), ("nota_mat", "Matemática", 5.5)]):
            vals[k] = cols[i % 4].number_input(label, 0.0, 10.0, default, 0.1)
        inst = st.selectbox("Instituição", ["publica", "privada", "concluiu", "outro"])
        enviar = st.form_submit_button("Estimar")
    if enviar:
        record = {"fase": fase, "idade": idade, "anos_programa": anos, "inde": inde, "defasagem": defas,
                  "inde_ano_anterior": inde_ant or None,
                  "pedra_rank_ano_anterior": None if not inde_ant else float(sum(inde_ant >= x for x in (6, 7, 8))),
                  "nota_por": None, "nota_ing": None, "instituicao": inst, **vals}
        try:
            resp = workspace().serving_endpoints.query(name=ENDPOINT, dataframe_records=[record])
            explain(resp.predictions[0])
        except Exception as exc:
            st.error(f"O endpoint recusou ou não respondeu: {str(exc)[:300]}")

with tab3:
    st.markdown(
        """
        - **O que é estimado:** a chance de o aluno terminar o próximo ciclo numa Pedra abaixo da atual.
        - **Faixa plausível:** intervalo da calibração (Venn-Abers). Faixa larga = o modelo tem pouca evidência para casos parecidos.
        - **Prioridade:** *alta* = entre os 20% maiores riscos; *média* = acima do limiar que encontra cerca de 75% dos alunos que caem; *baixa* = abaixo dele.
        - **Erros possíveis:** o modelo sinaliza alunos que não cairiam (conversa extra, custo baixo) para perder menos alunos que cairiam (custo alto).
        - **Fora do escopo:** alunos em Quartzo (já são prioridade máxima) e a Casa Mágica (INDE com outra fórmula).
        - **Nunca use** a previsão sozinha para decidir bolsa, permanência ou qualquer medida sobre o aluno.
        """
    )
