"""Passos Mágicos · radar de acompanhamento (Databricks App).

- Radar do ciclo: batch predictions for the latest PEDE (table `previsoes`).
- Simular: sends one student's data to the Model Serving endpoint and explains the answer.
- Como ler: how to interpret and the limits of use.
"""

from __future__ import annotations

import html
import json
import os

import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient

ENDPOINT = os.environ.get("PASSOS_ENDPOINT", "passos-risco-queda-pedra")
TABLE = os.environ.get("PASSOS_TABELA_PREVISOES", "workspace.passos_magicos.previsoes")
WAREHOUSE = os.environ.get("DATABRICKS_WAREHOUSE_ID", "")

PRIO = {
    "alta": {"cor": "#ED145B", "nome": "Alta", "texto": "entre os 20% maiores riscos"},
    "media": {"cor": "#F5A524", "nome": "Média", "texto": "acima do limiar de atenção"},
    "baixa": {"cor": "#2DD4BF", "nome": "Baixa", "texto": "abaixo do limiar de atenção"},
}
AVISO = ("Sinal de apoio à investigação pedagógica. Não é diagnóstico nem decisão sobre o estudante: "
         "leia junto com a avaliação da equipe.")

st.set_page_config(page_title="Passos Mágicos · Radar", page_icon="◆", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(
    """
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root { --mag:#ED145B; --mag2:#FF4D8D; --bg:#0A0A0F; --s1:#13131A; --s2:#1B1B24; --line:#2A2A35; --mut:#9A9AAB; }
html, body, [class*="css"], .stMarkdown, .stText, input, textarea, button, label { font-family:'Inter',sans-serif !important; }
h1,h2,h3,h4,.disp { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.02em; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; height:0; }
.block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1240px; }
.stApp { background:
  radial-gradient(900px 420px at 88% -8%, rgba(237,20,91,.20), transparent 60%),
  radial-gradient(700px 380px at -10% 10%, rgba(255,77,141,.07), transparent 60%), var(--bg); }

.hero { border:1px solid var(--line); border-radius:22px; padding:34px 38px 30px; position:relative; overflow:hidden;
  background:linear-gradient(135deg, rgba(27,27,36,.92), rgba(13,13,19,.92)); }
.hero:before { content:""; position:absolute; right:-80px; top:-80px; width:300px; height:300px; border-radius:50%;
  border:46px solid rgba(237,20,91,.13); }
.hero:after { content:""; position:absolute; left:38px; bottom:0; width:120px; height:4px; background:var(--mag); border-radius:4px 4px 0 0; }
.eyebrow { font-size:.72rem; font-weight:600; letter-spacing:.22em; text-transform:uppercase; color:var(--mag2); }
.hero h1 { font-size:3.1rem; line-height:1.02; margin:.45rem 0 .55rem; font-weight:700; color:#fff; }
.hero h1 span { color:var(--mag); }
.hero p { color:#C9C9D6; max-width:700px; font-size:1.02rem; margin:0; }
.pills { margin-top:20px; display:flex; gap:10px; flex-wrap:wrap; }
.pill { font-size:.78rem; padding:6px 12px; border-radius:999px; border:1px solid var(--line); color:#D9D9E3; background:rgba(255,255,255,.03); }
.pill b { color:#fff; font-weight:600; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:7px; vertical-align:middle; }

.kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:6px 0 18px; }
.kpi { background:var(--s1); border:1px solid var(--line); border-radius:16px; padding:18px 20px; position:relative; }
.kpi .lab { color:var(--mut); font-size:.78rem; text-transform:uppercase; letter-spacing:.12em; font-weight:600; }
.kpi .val { font-family:'Space Grotesk'; font-size:2.3rem; font-weight:700; color:#fff; margin-top:4px; }
.kpi .sub { color:var(--mut); font-size:.82rem; }
.kpi .bar { position:absolute; left:20px; right:20px; bottom:0; height:3px; border-radius:3px 3px 0 0; }

.sec { font-family:'Space Grotesk'; font-size:1.25rem; font-weight:600; color:#fff; margin:26px 0 4px; }
.sec small { color:var(--mut); font-family:'Inter'; font-size:.85rem; font-weight:400; margin-left:8px; }

.card { background:var(--s1); border:1px solid var(--line); border-radius:18px; padding:24px 26px; }
.big { font-family:'Space Grotesk'; font-size:4rem; font-weight:700; line-height:1; color:#fff; }
.badge { display:inline-block; padding:5px 12px; border-radius:999px; font-size:.78rem; font-weight:700;
  letter-spacing:.12em; text-transform:uppercase; }
.track { position:relative; height:12px; background:#24242F; border-radius:99px; margin:22px 0 8px; }
.range { position:absolute; top:0; bottom:0; border-radius:99px; background:linear-gradient(90deg, rgba(237,20,91,.35), rgba(255,77,141,.55)); }
.point { position:absolute; top:-5px; width:22px; height:22px; margin-left:-11px; border-radius:50%; background:#fff;
  border:5px solid var(--mag); box-shadow:0 0 0 6px rgba(237,20,91,.18); }
.thr { position:absolute; top:-8px; bottom:-8px; width:2px; background:#F5A524; opacity:.85; }
.scale { display:flex; justify-content:space-between; color:var(--mut); font-size:.75rem; }
.factor { display:flex; align-items:center; gap:14px; padding:12px 0; border-bottom:1px dashed var(--line); }
.factor:last-child { border-bottom:none; }
.fnum { font-family:'Space Grotesk'; color:var(--mag); font-weight:700; font-size:1.1rem; width:26px; }
.fname { color:#fff; font-weight:600; }
.fdet { color:var(--mut); font-size:.85rem; }
.note { border-left:3px solid var(--mag); background:rgba(237,20,91,.07); padding:12px 16px; border-radius:0 12px 12px 0;
  color:#E3E3EC; font-size:.9rem; margin-top:16px; }
.warn { border-left:3px solid #F5A524; background:rgba(245,165,36,.08); padding:10px 16px; border-radius:0 12px 12px 0;
  color:#F3E3C3; font-size:.88rem; margin-top:12px; }
.err { border-left:3px solid #FF5C5C; background:rgba(255,92,92,.08); padding:14px 18px; border-radius:0 12px 12px 0; color:#FFD9D9; }

.grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }
.info h4 { margin:0 0 6px; color:#fff; font-size:1.02rem; }
.info p { color:#BDBDCB; font-size:.9rem; margin:0; }
.info .n { font-family:'Space Grotesk'; color:var(--mag); font-weight:700; font-size:.8rem; letter-spacing:.18em; }

.stTabs [data-baseweb="tab-list"] { gap:6px; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height:46px; padding:0 18px; color:var(--mut); font-weight:600; }
.stTabs [aria-selected="true"] { color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--mag); height:3px; }
div[data-testid="stForm"] { background:var(--s1); border:1px solid var(--line); border-radius:18px; padding:22px 24px; }
.stButton button, .stFormSubmitButton button { background:var(--mag); color:#fff; border:none; border-radius:10px;
  font-weight:700; padding:.6rem 1.4rem; letter-spacing:.02em; }
.stButton button:hover, .stFormSubmitButton button:hover { background:var(--mag2); color:#fff; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
.foot { color:#6E6E80; font-size:.78rem; margin-top:40px; border-top:1px solid var(--line); padding-top:14px; }
@media (max-width: 900px) { .kpis, .grid3 { grid-template-columns:1fr 1fr; } .hero h1 { font-size:2.2rem; } }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def workspace() -> WorkspaceClient:
    return WorkspaceClient()


@st.cache_data(ttl=600, show_spinner="Carregando a previsão do ciclo...")
def load_predictions() -> pd.DataFrame:
    query = (f"SELECT ra, fase, idade, inde, inde_ano_anterior, ano, ano_previsto, prob_queda, prob_min, prob_max, "
             f"prioridade, fatores, campos_ausentes, modelo_versao, executado_em FROM {TABLE} "
             f"WHERE status = 'ok' AND executado_em = (SELECT max(executado_em) FROM {TABLE})")
    w = workspace()
    res = w.statement_execution.execute_statement(warehouse_id=WAREHOUSE, statement=query, wait_timeout="50s")
    cols = [c.name for c in res.manifest.schema.columns]
    rows = list(res.result.data_array or [])
    chunk = res.result.next_chunk_index
    while chunk:
        part = w.statement_execution.get_statement_result_chunk_n(res.statement_id, chunk)
        rows += part.data_array or []
        chunk = part.next_chunk_index
    df = pd.DataFrame(rows, columns=cols)
    for c in ["fase", "idade", "inde", "inde_ano_anterior", "ano", "ano_previsto", "prob_queda", "prob_min", "prob_max"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("prob_queda", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=600)
def endpoint_status() -> tuple[str, str]:
    try:
        ep = workspace().serving_endpoints.get(ENDPOINT)
        version = ep.config.served_entities[0].entity_version if ep.config and ep.config.served_entities else "?"
        return ("online" if ep.state and ep.state.ready and ep.state.ready.value == "READY" else "indisponível"), version
    except Exception:
        return "indisponível", "?"


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def esc(x) -> str:
    return html.escape(str(x))


def result_card(pred: dict, thresholds_hint: float | None = None) -> None:
    if pred.get("status") not in (None, "ok"):
        errs = json.loads(pred.get("erros") or "[]")
        st.markdown("<div class='err'><b>Entrada recusada pelo modelo</b><br>" +
                    "<br>".join(f"• {esc(e)}" for e in errs) + "</div>", unsafe_allow_html=True)
        return
    prob, lo, hi = float(pred["prob_queda"]), float(pred["prob_min"]), float(pred["prob_max"])
    p = PRIO.get(pred["prioridade"], PRIO["baixa"])
    fatores = json.loads(pred.get("fatores") or "[]")
    ausentes = json.loads(pred.get("campos_ausentes") or "[]")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        thr = f"<div class='thr' style='left:{thresholds_hint * 100:.1f}%'></div>" if thresholds_hint else ""
        st.markdown(
            f"""<div class='card'>
              <span class='badge' style='background:{p['cor']}22;color:{p['cor']};border:1px solid {p['cor']}55'>
                Prioridade {p['nome']}</span>
              <div style='color:var(--mut);margin:16px 0 6px;font-size:.88rem'>Chance estimada de cair de Pedra no próximo ciclo</div>
              <div class='big'>{pct(prob)}</div>
              <div class='track'>
                <div class='range' style='left:{lo * 100:.1f}%;width:{max(hi - lo, 0.005) * 100:.1f}%'></div>
                {thr}<div class='point' style='left:{prob * 100:.1f}%'></div>
              </div>
              <div class='scale'><span>0%</span><span>faixa plausível {pct(lo)} a {pct(hi)}</span><span>100%</span></div>
            </div>""",
            unsafe_allow_html=True,
        )
    with right:
        items = "".join(
            f"<div class='factor'><div class='fnum'>0{i}</div><div><div class='fname'>{esc(f['fator'])}</div>"
            f"<div class='fdet'>{esc(f.get('sentido', ''))}{' · valor ' + esc(f['valor']) if 'valor' in f else ''}</div></div></div>"
            for i, f in enumerate(fatores, 1)
        ) or "<div class='fdet'>Nenhum fator elevou o risco de forma relevante.</div>"
        st.markdown(f"<div class='card'><div class='sec' style='margin-top:0'>O que mais pesou</div>{items}</div>",
                    unsafe_allow_html=True)
    if ausentes:
        st.markdown(f"<div class='warn'>Estimativa feita sem <b>{esc(', '.join(ausentes))}</b>. "
                    "Os valores ausentes foram imputados; trate o resultado com mais cautela.</div>",
                    unsafe_allow_html=True)
    st.markdown(f"<div class='note'>{AVISO}</div>", unsafe_allow_html=True)


status, served = endpoint_status()
dot = "#2DD4BF" if status == "online" else "#F5A524"
st.markdown(
    f"""<div class='hero'>
      <div class='eyebrow'>Datathon · Fase 5 · MLOps na Databricks</div>
      <h1>Radar <span>Passos Mágicos</span></h1>
      <p>Quem pode cair de Pedra no próximo ciclo do PEDE? Uma estimativa calibrada, com faixa de incerteza e
      os fatores que mais pesaram, para a equipe priorizar conversas e acompanhamento.</p>
      <div class='pills'>
        <span class='pill'><span class='dot' style='background:{dot}'></span>Endpoint <b>{status}</b></span>
        <span class='pill'>Modelo <b>v{esc(served)}</b> · @champion</span>
        <span class='pill'>Calibração <b>Venn-Abers</b></span>
        <span class='pill'>Validação <b>fora do tempo</b> 2024→2025</span>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["Radar do ciclo", "Simular um aluno", "Como ler"])

with tab1:
    try:
        df = load_predictions()
    except Exception as exc:  # simulation still works if the warehouse is stopped or unreachable
        st.markdown(f"<div class='warn'>Lista indisponível no momento ({esc(type(exc).__name__)}). "
                    "A aba <b>Simular</b> continua funcionando.</div>", unsafe_allow_html=True)
        df = pd.DataFrame()
    if not df.empty:
        ano = int(df["ano_previsto"].iloc[0])
        counts = df["prioridade"].value_counts()
        st.markdown(
            "<div class='kpis'>"
            f"<div class='kpi'><div class='lab'>Alunos avaliados</div><div class='val'>{len(df)}</div>"
            f"<div class='sub'>previsão para {ano}</div><div class='bar' style='background:#55556A'></div></div>"
            + "".join(
                f"<div class='kpi'><div class='lab'>Prioridade {p['nome']}</div><div class='val'>{int(counts.get(k, 0))}</div>"
                f"<div class='sub'>{p['texto']}</div><div class='bar' style='background:{p['cor']}'></div></div>"
                for k, p in PRIO.items())
            + "</div>",
            unsafe_allow_html=True,
        )
        f1, f2, f3 = st.columns([1.2, 1.4, 1])
        escolha = f1.multiselect("Prioridade", list(PRIO), default=["alta"], format_func=lambda k: PRIO[k]["nome"])
        fases = sorted(int(x) for x in df["fase"].dropna().unique())
        fase = f2.multiselect("Fase", fases, default=fases, format_func=lambda x: "ALFA" if x == 0 else f"Fase {x}")
        busca = f3.text_input("Buscar código do aluno", placeholder="ex.: RA-123")
        view = df[df["prioridade"].isin(escolha) & df["fase"].isin(fase)]
        if busca:
            view = view[view["ra"].str.contains(busca.strip(), case=False, na=False)]
        st.markdown(f"<div class='sec'>Lista priorizada <small>{len(view)} alunos · modelo v{esc(df['modelo_versao'].iloc[0])}</small></div>",
                    unsafe_allow_html=True)
        table = view[["ra", "fase", "inde", "inde_ano_anterior", "prob_queda", "prob_min", "prob_max", "prioridade"]].copy()
        table["prioridade"] = table["prioridade"].map(lambda k: PRIO[k]["nome"])
        st.dataframe(
            table, hide_index=True, use_container_width=True, height=380,
            column_config={
                "ra": "Aluno (código)",
                "fase": st.column_config.NumberColumn("Fase", format="%d"),
                "inde": st.column_config.NumberColumn("INDE", format="%.2f"),
                "inde_ano_anterior": st.column_config.NumberColumn("INDE ano anterior", format="%.2f"),
                "prob_queda": st.column_config.ProgressColumn("Chance de queda", format="%.2f", min_value=0, max_value=1),
                "prob_min": st.column_config.NumberColumn("Mín.", format="%.2f"),
                "prob_max": st.column_config.NumberColumn("Máx.", format="%.2f"),
                "prioridade": "Prioridade",
            },
        )
        if len(view):
            st.markdown("<div class='sec'>Detalhe do aluno</div>", unsafe_allow_html=True)
            aluno = st.selectbox("Aluno", view["ra"].tolist(), label_visibility="collapsed")
            result_card(view[view["ra"] == aluno].iloc[0].to_dict())

with tab2:
    st.markdown("<div class='sec'>Simular um aluno <small>os dados vão para o endpoint em tempo real</small></div>",
                unsafe_allow_html=True)
    with st.form("simular"):
        a, b, c, d = st.columns(4)
        fase_s = a.selectbox("Fase (escala 2022–2024)", list(range(0, 10)), index=3,
                             format_func=lambda x: "ALFA" if x == 0 else f"Fase {x}")
        idade = b.number_input("Idade", 5, 30, 12)
        anos = c.number_input("Anos no programa", 0, 20, 2)
        defas = d.number_input("Defasagem (anos)", -9, 9, 0)
        a, b, c = st.columns(3)
        inde = a.number_input("INDE do ano", 6.0, 10.0, 7.1, 0.01, help="Abaixo de 6 é Quartzo: fora do escopo.")
        tem_ant = b.toggle("Tem INDE do ano anterior", value=True)
        inde_ant = c.number_input("INDE do ano anterior", 0.0, 10.0, 7.6, 0.01, disabled=not tem_ant)
        st.markdown("<div style='color:var(--mut);font-size:.85rem;margin:8px 0 2px'>Indicadores (0 a 10)</div>",
                    unsafe_allow_html=True)
        vals: dict[str, float | None] = {}
        cols = st.columns(4)
        spec = [("ian", "IAN · adequação", 10.0), ("ida", "IDA · desempenho", 5.8), ("ieg", "IEG · engajamento", 7.0),
                ("iaa", "IAA · autoavaliação", 9.0), ("ips", "IPS · psicossocial", 6.5), ("ipp", "IPP · psicopedagógico", 7.0),
                ("ipv", "IPV · ponto de virada", 6.8), ("nota_mat", "Nota de matemática", 5.5)]
        for i, (k, label, default) in enumerate(spec):
            vals[k] = cols[i % 4].slider(label, 0.0, 10.0, default, 0.1)
        a, b = st.columns([1, 3])
        inst = a.selectbox("Instituição", ["publica", "privada", "concluiu", "outro"],
                           format_func=lambda x: {"publica": "Pública", "privada": "Privada", "concluiu": "Concluiu", "outro": "Outro"}[x])
        enviar = st.form_submit_button("Estimar risco")
    if enviar:
        rank_ant = float(sum(inde_ant >= x for x in (6, 7, 8))) if tem_ant else None
        record = {"fase": float(fase_s), "idade": float(idade), "anos_programa": float(anos), "inde": float(inde),
                  "defasagem": float(defas), "inde_ano_anterior": float(inde_ant) if tem_ant else None,
                  "pedra_rank_ano_anterior": rank_ant, "nota_por": None, "nota_ing": None, "instituicao": inst,
                  **{k: float(v) for k, v in vals.items()}}
        with st.spinner("Consultando o endpoint... (a primeira chamada pode levar alguns minutos se ele estiver em repouso)"):
            try:
                resp = workspace().serving_endpoints.query(name=ENDPOINT, dataframe_records=[record])
                result_card(resp.predictions[0])
                with st.expander("Ver a chamada e a resposta em JSON"):
                    st.json({"entrada": record, "saida": resp.predictions[0]})
            except Exception as exc:
                st.markdown(f"<div class='err'>O endpoint recusou ou não respondeu: {esc(str(exc)[:300])}</div>",
                            unsafe_allow_html=True)

with tab3:
    st.markdown(
        """
<div class='sec'>Como ler o resultado</div>
<div class='grid3'>
  <div class='card info'><div class='n'>01 · O QUE É</div><h4>Chance de cair de Pedra</h4>
    <p>Probabilidade de o aluno terminar o próximo ciclo numa Pedra abaixo da atual (régua fixa do INDE: 6, 7 e 8).</p></div>
  <div class='card info'><div class='n'>02 · INCERTEZA</div><h4>Faixa plausível</h4>
    <p>Intervalo da calibração Venn-Abers. Faixa larga significa pouca evidência para alunos parecidos.</p></div>
  <div class='card info'><div class='n'>03 · PRIORIDADE</div><h4>Alta, média, baixa</h4>
    <p>Alta: entre os 20% maiores riscos. Média: acima do limiar que encontra cerca de 75% dos alunos que caem.</p></div>
  <div class='card info'><div class='n'>04 · ERROS</div><h4>Escolha consciente</h4>
    <p>O modelo sinaliza alguns alunos que não cairiam (uma conversa a mais) para perder menos os que cairiam.</p></div>
  <div class='card info'><div class='n'>05 · ESCOPO</div><h4>Quem fica de fora</h4>
    <p>Alunos em Quartzo (já são prioridade máxima) e da Casa Mágica (INDE com outra fórmula).</p></div>
  <div class='card info'><div class='n'>06 · LIMITE</div><h4>Nunca sozinho</h4>
    <p>Não use a previsão para decidir bolsa, permanência ou qualquer medida sobre o aluno.</p></div>
</div>
""",
        unsafe_allow_html=True,
    )

st.markdown(
    "<div class='foot'>Datathon Fase 5 · Pós-Tech · pipeline Databricks: Delta → MLflow → Unity Catalog → "
    "Model Serving → Databricks App. Dados PEDE 2022–2025 anonimizados.</div>",
    unsafe_allow_html=True,
)
