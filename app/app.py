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
CAMPOS = {"inde_ano_anterior": "o INDE do ano anterior", "pedra_rank_ano_anterior": "a Pedra do ano anterior",
          "nota_por": "a nota de português", "nota_ing": "a nota de inglês", "nota_mat": "a nota de matemática",
          "ipp": "o IPP", "instituicao": "a instituição"}
AVISO = ("Sinal de apoio à investigação pedagógica. Não é diagnóstico nem decisão sobre o estudante: "
         "leia junto com a avaliação da equipe.")

st.set_page_config(page_title="Passos Mágicos · Radar", page_icon="◆", layout="wide",
                   initial_sidebar_state="collapsed")


def ui(markup: str) -> None:
    """Render raw HTML. A blank or indented line would end the HTML block and print the rest as text."""
    lines = [line.strip() for line in markup.splitlines() if line.strip()]
    st.markdown("\n".join(lines), unsafe_allow_html=True)


ui("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');
:root { --mag:#ED145B; --mag2:#FF4D8D; --bg:#0A0A0F; --s1:#13131A; --s2:#1B1B24; --line:#2A2A35; --mut:#9A9AAB; }
html, body, .stMarkdown, .stText, input, textarea, button, label, p { font-family:'Inter',sans-serif; }
h1,h2,h3,h4 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.02em; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; height:0; }
.block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1240px; }
.stApp { background: radial-gradient(900px 420px at 88% -8%, rgba(237,20,91,.20), transparent 60%), radial-gradient(700px 380px at -10% 10%, rgba(255,77,141,.07), transparent 60%), var(--bg); }
.hero { border:1px solid var(--line); border-radius:22px; padding:34px 38px 30px; position:relative; overflow:hidden; background:linear-gradient(135deg, rgba(27,27,36,.92), rgba(13,13,19,.92)); margin-bottom:8px; }
.hero:before { content:""; position:absolute; right:-80px; top:-80px; width:300px; height:300px; border-radius:50%; border:46px solid rgba(237,20,91,.13); }
.hero:after { content:""; position:absolute; left:38px; bottom:0; width:120px; height:4px; background:var(--mag); border-radius:4px 4px 0 0; }
.eyebrow { font-size:.72rem; font-weight:600; letter-spacing:.22em; text-transform:uppercase; color:var(--mag2); }
.hero h1 { font-size:3.1rem; line-height:1.02; margin:.45rem 0 .55rem; font-weight:700; color:#fff; padding:0; }
.hero h1 span { color:var(--mag); }
.hero p { color:#C9C9D6; max-width:700px; font-size:1.02rem; margin:0; }
.pills { margin-top:20px; display:flex; gap:10px; flex-wrap:wrap; }
.pill { font-size:.78rem; padding:6px 12px; border-radius:999px; border:1px solid var(--line); color:#D9D9E3; background:rgba(255,255,255,.03); }
.pill b { color:#fff; font-weight:600; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:7px; vertical-align:middle; }
.kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:18px 0 8px; }
.kpi { background:var(--s1); border:1px solid var(--line); border-radius:16px; padding:18px 20px 20px; position:relative; overflow:hidden; }
.kpi .lab { color:var(--mut); font-size:.74rem; text-transform:uppercase; letter-spacing:.14em; font-weight:600; }
.kpi .val { font-family:'Space Grotesk'; font-size:2.4rem; font-weight:700; color:#fff; margin-top:6px; line-height:1.1; }
.kpi .val small { font-family:'Inter'; font-size:.9rem; color:var(--mut); font-weight:500; margin-left:6px; }
.kpi .sub { color:var(--mut); font-size:.82rem; margin-top:2px; }
.kpi .bar { position:absolute; left:0; right:0; bottom:0; height:3px; }
.sec { font-family:'Space Grotesk'; font-size:1.25rem; font-weight:600; color:#fff; margin:26px 0 10px; }
.sec small { color:var(--mut); font-family:'Inter'; font-size:.85rem; font-weight:400; margin-left:8px; }
.card { background:var(--s1); border:1px solid var(--line); border-radius:18px; padding:24px 26px; height:100%; }
.big { font-family:'Space Grotesk'; font-size:4rem; font-weight:700; line-height:1; color:#fff; }
.badge { display:inline-block; padding:5px 12px; border-radius:999px; font-size:.74rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
.who { color:#fff; font-family:'Space Grotesk'; font-size:1.1rem; font-weight:600; margin-left:10px; }
.lbl { color:var(--mut); margin:18px 0 8px; font-size:.88rem; }
.track { position:relative; height:12px; background:#24242F; border-radius:99px; margin:26px 0 10px; }
.range { position:absolute; top:0; bottom:0; border-radius:99px; background:linear-gradient(90deg, rgba(237,20,91,.35), rgba(255,77,141,.6)); }
.point { position:absolute; top:-5px; width:22px; height:22px; margin-left:-11px; border-radius:50%; background:#fff; border:5px solid var(--mag); box-shadow:0 0 0 6px rgba(237,20,91,.18); }
.scale { display:flex; justify-content:space-between; color:var(--mut); font-size:.75rem; }
.scale b { color:#E3E3EC; font-weight:600; }
.facts { display:flex; gap:18px; margin-top:18px; padding-top:14px; border-top:1px solid var(--line); flex-wrap:wrap; }
.facts div { color:var(--mut); font-size:.8rem; }
.facts b { display:block; color:#fff; font-family:'Space Grotesk'; font-size:1.05rem; }
.factor { display:flex; align-items:center; gap:14px; padding:12px 0; border-bottom:1px dashed var(--line); }
.factor:last-child { border-bottom:none; }
.fnum { font-family:'Space Grotesk'; color:var(--mag); font-weight:700; font-size:1.1rem; min-width:28px; }
.fname { color:#fff; font-weight:600; }
.fdet { color:var(--mut); font-size:.85rem; }
.note { border-left:3px solid var(--mag); background:rgba(237,20,91,.07); padding:12px 16px; border-radius:0 12px 12px 0; color:#E3E3EC; font-size:.9rem; margin-top:16px; }
.warn { border-left:3px solid #F5A524; background:rgba(245,165,36,.08); padding:10px 16px; border-radius:0 12px 12px 0; color:#F3E3C3; font-size:.88rem; margin-top:14px; }
.err { border-left:3px solid #FF5C5C; background:rgba(255,92,92,.08); padding:14px 18px; border-radius:0 12px 12px 0; color:#FFD9D9; }
.phases { display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr)); gap:10px; }
.ph { background:var(--s1); border:1px solid var(--line); border-radius:14px; padding:12px 14px; }
.ph .t { color:var(--mut); font-size:.74rem; letter-spacing:.12em; text-transform:uppercase; font-weight:600; }
.ph .n { font-family:'Space Grotesk'; color:#fff; font-size:1.35rem; font-weight:700; margin:2px 0 8px; }
.ph .n small { font-family:'Inter'; color:var(--mut); font-size:.75rem; font-weight:500; }
.stack { display:flex; height:6px; border-radius:99px; overflow:hidden; background:#24242F; }
.grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }
.info h4 { margin:6px 0 6px; color:#fff; font-size:1.05rem; padding:0; }
.info p { color:#BDBDCB; font-size:.9rem; margin:0; line-height:1.5; }
.info .n { font-family:'Space Grotesk'; color:var(--mag); font-weight:700; font-size:.78rem; letter-spacing:.18em; }
.pipe { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:6px; }
.pipe span { padding:7px 12px; border-radius:10px; background:var(--s2); border:1px solid var(--line); color:#E3E3EC; font-size:.82rem; }
.pipe i { color:var(--mag); font-style:normal; font-weight:700; }
.stTabs [data-baseweb="tab-list"] { gap:6px; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height:46px; padding:0 18px; color:var(--mut); font-weight:600; }
.stTabs [aria-selected="true"] { color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--mag); height:3px; }
div[data-testid="stForm"] { background:var(--s1); border:1px solid var(--line); border-radius:18px; padding:22px 24px; }
.stButton button, .stFormSubmitButton button, .stDownloadButton button { background:var(--mag); color:#fff; border:none; border-radius:10px; font-weight:700; padding:.55rem 1.3rem; }
.stButton button:hover, .stFormSubmitButton button:hover, .stDownloadButton button:hover { background:var(--mag2); color:#fff; }
.stButton button p, .stFormSubmitButton button p, .stDownloadButton button p { color:#fff !important; }
.stButton button:disabled, .stFormSubmitButton button:disabled { background:#5A1530; }
div[data-testid="stSliderThumbValue"], div[data-testid="stSliderTickBarMin"], div[data-testid="stSliderTickBarMax"] { font-family:'Inter',sans-serif !important; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
.foot { color:#6E6E80; font-size:.78rem; margin-top:40px; border-top:1px solid var(--line); padding-top:14px; }
@media (max-width: 900px) { .kpis, .grid3 { grid-template-columns:1fr 1fr; } .hero h1 { font-size:2.2rem; } }
</style>
""")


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
    # Students the linkage could not match to the previous year keep that year's own code with a "<year>|"
    # prefix: the 2025 sheet numbers students differently, so "2025|RA-164" and "RA-164" are different people.
    parts = df["ra"].str.split("|", n=1, expand=True).reindex(columns=[0, 1])
    df["codigo"] = [f"{c} (cadastro {y})" if pd.notna(c) else y for y, c in zip(parts[0], parts[1])]
    df["historico"] = df["inde_ano_anterior"].notna().map({True: "Com ano anterior", False: "Novo ou sem vínculo"})
    df["fase_nome"] = df["fase"].map(fase_nome)
    return df.sort_values("prob_queda", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=600)
def endpoint_status() -> tuple[str, str]:
    try:
        ep = workspace().serving_endpoints.get(ENDPOINT)
        version = ep.config.served_entities[0].entity_version if ep.config and ep.config.served_entities else "?"
        return ("online" if ep.state and ep.state.ready and ep.state.ready.value == "READY" else "indisponível"), version
    except Exception:
        return "indisponível", "?"


def fase_nome(x) -> str:
    return "—" if pd.isna(x) else ("ALFA" if int(x) == 0 else f"Fase {int(x)}")


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def esc(x) -> str:
    return html.escape(str(x))


def result_card(pred: dict, quem: str = "", contexto: dict | None = None) -> None:
    if pred.get("status") not in (None, "ok"):
        errs = json.loads(pred.get("erros") or "[]")
        ui("<div class='err'><b>Entrada recusada pelo modelo</b><br>" + "<br>".join(f"• {esc(e)}" for e in errs)
           + "<br><span style='opacity:.8'>Nada foi estimado: corrija os campos e envie de novo.</span></div>")
        return
    prob, lo, hi = float(pred["prob_queda"]), float(pred["prob_min"]), float(pred["prob_max"])
    p = PRIO.get(pred["prioridade"], PRIO["baixa"])
    fatores = json.loads(pred.get("fatores") or "[]")
    ausentes = json.loads(pred.get("campos_ausentes") or "[]")
    facts = "".join(f"<div>{esc(k)}<b>{esc(v)}</b></div>" for k, v in (contexto or {}).items())

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        ui(f"""<div class='card'>
            <span class='badge' style='background:{p['cor']}22;color:{p['cor']};border:1px solid {p['cor']}66'>Prioridade {p['nome']}</span>
            <span class='who'>{esc(quem)}</span>
            <div class='lbl'>Chance estimada de cair de Pedra no próximo ciclo</div>
            <div class='big'>{pct(prob)}</div>
            <div class='track'>
            <div class='range' style='left:{lo * 100:.1f}%;width:{max(hi - lo, 0.005) * 100:.1f}%'></div>
            <div class='point' style='left:{prob * 100:.1f}%'></div>
            </div>
            <div class='scale'><span>0%</span><span>faixa plausível <b>{pct(lo)} a {pct(hi)}</b></span><span>100%</span></div>
            {f"<div class='facts'>{facts}</div>" if facts else ""}
            </div>""")
    with right:
        items = "".join(
            f"<div class='factor'><div class='fnum'>0{i}</div><div><div class='fname'>{esc(f['fator'])}</div>"
            f"<div class='fdet'>{esc(f.get('sentido', ''))}{' · valor ' + esc(f['valor']) if 'valor' in f else ''}</div></div></div>"
            for i, f in enumerate(fatores, 1)
        ) or "<div class='fdet'>Nenhum fator elevou o risco de forma relevante.</div>"
        ui(f"<div class='card'><div class='sec' style='margin-top:0'>O que mais pesou</div>{items}"
           "<div class='fdet' style='margin-top:10px'>Associação estatística no modelo, não causa.</div></div>")
    if ausentes:
        ui(f"<div class='warn'>Estimativa feita sem <b>{esc(', '.join(CAMPOS.get(c, c) for c in ausentes))}</b>. "
           "O valor ausente foi imputado; trate o resultado com mais cautela.</div>")
    ui(f"<div class='note'>{AVISO}</div>")


status, served = endpoint_status()
dot = "#2DD4BF" if status == "online" else "#F5A524"
ui(f"""<div class='hero'>
    <div class='eyebrow'>Datathon · Fase 5 · MLOps na Databricks</div>
    <h1>Radar <span>Passos Mágicos</span></h1>
    <p>Quem pode cair de Pedra no próximo ciclo do PEDE? Uma estimativa calibrada, com faixa de incerteza e os fatores que mais pesaram, para a equipe priorizar conversas e acompanhamento.</p>
    <div class='pills'>
    <span class='pill'><span class='dot' style='background:{dot}'></span>Endpoint <b>{status}</b></span>
    <span class='pill'>Modelo <b>v{esc(served)}</b> · @champion</span>
    <span class='pill'>Calibração <b>Venn-Abers</b></span>
    <span class='pill'>Validação <b>fora do tempo</b> 2024→2025</span>
    </div>
    </div>""")

tab1, tab2, tab3 = st.tabs(["Radar do ciclo", "Simular um aluno", "Como ler"])

with tab1:
    try:
        df = load_predictions()
    except Exception as exc:  # simulation still works if the warehouse is stopped or unreachable
        ui(f"<div class='warn'>Lista indisponível no momento ({esc(type(exc).__name__)}). "
           "A aba <b>Simular um aluno</b> continua funcionando.</div>")
        df = pd.DataFrame()
    if not df.empty:
        ano = int(df["ano_previsto"].iloc[0])
        counts = df["prioridade"].value_counts()
        kpis = (f"<div class='kpi'><div class='lab'>Alunos avaliados</div><div class='val'>{len(df)}</div>"
                f"<div class='sub'>previsão para o ciclo {ano}</div><div class='bar' style='background:#55556A'></div></div>")
        for k, p in PRIO.items():
            n = int(counts.get(k, 0))
            kpis += (f"<div class='kpi'><div class='lab'>Prioridade {p['nome']}</div>"
                     f"<div class='val'>{n}<small>{n / len(df):.0%}</small></div>"
                     f"<div class='sub'>{p['texto']}</div><div class='bar' style='background:{p['cor']}'></div></div>")
        ui(f"<div class='kpis'>{kpis}</div>")

        ui("<div class='sec'>Onde está a atenção <small>alunos em prioridade alta e média, por fase</small></div>")
        cards = ""
        for f, g in df.groupby("fase"):
            n_alta, n_media, total = (g["prioridade"] == "alta").sum(), (g["prioridade"] == "media").sum(), len(g)
            cards += (f"<div class='ph'><div class='t'>{fase_nome(f)}</div>"
                      f"<div class='n'>{n_alta + n_media}<small> de {total}</small></div><div class='stack'>"
                      f"<div style='width:{n_alta / total:.1%};background:{PRIO['alta']['cor']}'></div>"
                      f"<div style='width:{n_media / total:.1%};background:{PRIO['media']['cor']}'></div></div></div>")
        ui(f"<div class='phases'>{cards}</div>")

        ui("<div class='sec'>Lista priorizada</div>")
        f1, f2, f3 = st.columns([1, 1.6, 1], gap="medium")
        escolha = f1.pills("Prioridade", list(PRIO), selection_mode="multi", default=["alta"],
                           format_func=lambda k: PRIO[k]["nome"])
        fases = sorted(int(x) for x in df["fase"].dropna().unique())
        fase = f2.pills("Fase", fases, selection_mode="multi", default=fases, format_func=fase_nome)
        busca = f3.text_input("Buscar código do aluno", placeholder="ex.: RA-123")
        view = df[df["prioridade"].isin(escolha or list(PRIO)) & df["fase"].isin(fase or fases)]
        if busca:
            view = view[view["codigo"].str.contains(busca.strip(), case=False, na=False, regex=False)]

        table = view[["codigo", "fase_nome", "historico", "inde", "inde_ano_anterior", "prob_queda", "prob_min",
                      "prob_max", "prioridade"]].copy()
        table["inde_ano_anterior"] = table["inde_ano_anterior"].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
        table["faixa"] = [f"{a:.0%} – {b:.0%}" for a, b in zip(table.pop("prob_min"), table.pop("prob_max"))]
        table["prioridade"] = table["prioridade"].map(lambda k: PRIO[k]["nome"])
        table["prob_queda"] = (table["prob_queda"] * 100).round()
        st.caption(f"{len(view)} alunos · modelo v{df['modelo_versao'].iloc[0]} · ordenados pela chance de queda")
        st.dataframe(
            table, hide_index=True, use_container_width=True, height=380,
            column_order=["codigo", "fase_nome", "historico", "inde", "inde_ano_anterior", "prob_queda", "faixa",
                          "prioridade"],
            column_config={
                "codigo": "Aluno (código)",
                "fase_nome": "Fase",
                "historico": "Histórico",
                "inde": st.column_config.NumberColumn("INDE", format="%.2f"),
                "inde_ano_anterior": "INDE ano anterior",
                "prob_queda": st.column_config.ProgressColumn("Chance de queda", format="%d%%", min_value=0,
                                                              max_value=100),
                "faixa": "Faixa plausível",
                "prioridade": "Prioridade",
            },
        )
        st.download_button("Baixar lista filtrada (CSV)", table.rename(columns={"codigo": "Aluno (código)", "fase_nome": "Fase", "historico": "Histórico",
                                        "inde": "INDE", "inde_ano_anterior": "INDE ano anterior",
                                        "prob_queda": "Chance de queda (%)", "faixa": "Faixa plausível",
                                        "prioridade": "Prioridade"})
                           .to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                           file_name=f"radar_passos_{ano}.csv", mime="text/csv")

        if len(view):
            ui("<div class='sec'>Detalhe do aluno</div>")
            keys = view["ra"].tolist()
            labels = dict(zip(view["ra"], view["codigo"] + " · " + view["fase_nome"]))
            aluno = st.selectbox("Aluno", keys, format_func=labels.get, label_visibility="collapsed")
            row = view[view["ra"] == aluno].iloc[0]
            result_card(row.to_dict(), quem=row["codigo"], contexto={
                "Fase": row["fase_nome"], "INDE": f"{row['inde']:.2f}",
                "INDE ano anterior": "—" if pd.isna(row["inde_ano_anterior"]) else f"{row['inde_ano_anterior']:.2f}",
                "Histórico": row["historico"]})

with tab2:
    ui("<div class='sec'>Simular um aluno <small>os dados vão para o endpoint de Model Serving em tempo real</small></div>")
    with st.form("simular"):
        a, b, c, d = st.columns(4)
        fase_s = a.selectbox("Fase (escala 2022–2024)", list(range(0, 10)), index=3, format_func=fase_nome)
        idade = b.number_input("Idade", 5, 30, 12)
        anos = c.number_input("Anos no programa", 0, 20, 2)
        defas = d.number_input("Defasagem (anos)", -9, 9, 0)
        a, b, c, d = st.columns(4)
        inde = a.number_input("INDE do ano", 6.0, 10.0, 7.1, 0.01, help="Abaixo de 6 é Quartzo: fora do escopo.")
        tem_ant = b.toggle("Tem INDE do ano anterior", value=True)
        inde_ant = c.number_input("INDE do ano anterior", 0.0, 10.0, 7.6, 0.01, disabled=not tem_ant)
        inst = d.selectbox("Instituição", ["publica", "privada", "concluiu", "outro"],
                           format_func=lambda x: {"publica": "Pública", "privada": "Privada", "concluiu": "Concluiu",
                                                  "outro": "Outro"}[x])
        st.caption("Indicadores do PEDE (0 a 10)")
        vals: dict[str, float] = {}
        cols = st.columns(4)
        spec = [("ian", "IAN · adequação", 10.0), ("ida", "IDA · desempenho", 5.8), ("ieg", "IEG · engajamento", 7.0),
                ("iaa", "IAA · autoavaliação", 9.0), ("ips", "IPS · psicossocial", 6.5), ("ipp", "IPP · psicopedagógico", 7.0),
                ("ipv", "IPV · ponto de virada", 6.8), ("nota_mat", "Nota de matemática", 5.5)]
        for i, (k, label, default) in enumerate(spec):
            vals[k] = cols[i % 4].slider(label, 0.0, 10.0, default, 0.1)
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
                result_card(resp.predictions[0], quem="aluno simulado")
                with st.expander("Ver a chamada e a resposta em JSON"):
                    st.json({"entrada": record, "saida": resp.predictions[0]})
            except Exception as exc:
                ui(f"<div class='err'>O endpoint recusou ou não respondeu: {esc(str(exc)[:300])}</div>")

with tab3:
    ui("""
<div class='sec'>Por que olhar para a Pedra</div>
<p style='color:#9A9AAB;margin:-4px 0 14px'>Todo ano a ONG calcula o <b>INDE</b> (nota geral de 0 a 10 que junta IAN, IDA, IEG, IAA, IPS, IPP e IPV) e classifica o aluno numa Pedra:
<b>Quartzo</b> abaixo de 6 · <b>Ágata</b> de 6 a 7 · <b>Ametista</b> de 7 a 8 · <b>Topázio</b> 8 ou mais. É a faixa que a própria equipe usa para acompanhar o aluno.</p>
<div class='grid3'>
<div class='card info'><div class='n'>POR QUE NÃO O PONTO DE VIRADA</div><h4>Só existe em 2022</h4>
<p>"Atingiu PV" só está preenchido em 2022 (113 sim, 747 não). Com um ano só não dá para aprender com o passado e testar no ano seguinte.</p></div>
<div class='card info'><div class='n'>POR QUE NÃO A PEDRA DO ANO</div><h4>Seria refazer uma conta</h4>
<p>A Pedra vem do INDE, que é a ponderação dos indicadores do mesmo ano. Prever a Pedra do ano com esses indicadores seria vazamento: métrica perfeita, utilidade zero.</p></div>
<div class='card info'><div class='n'>POR QUE O ANO SEGUINTE</div><h4>Agir antes da queda</h4>
<p>Com o que se sabe no fim do ano, qual a chance de o aluno cair de Pedra no próximo? É observável todo ano, sem vazamento, e diz com quem conversar antes. Quem está colado no limite cai em 46% dos casos; a 1 ponto ou mais, em 3%.</p></div>
</div>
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
<p>Alunos em Quartzo (já são prioridade máxima) e da Casa Mágica (INDE com outra fórmula). Nas fases 5 ou mais o modelo erra mais: prioridade baixa ali não dispensa acompanhamento.</p></div>
<div class='card info'><div class='n'>06 · LIMITE</div><h4>Nunca sozinho</h4>
<p>Não use a previsão para decidir bolsa, permanência ou qualquer medida sobre o aluno. Os fatores mostram associação, não causa.</p></div>
</div>
<div class='sec'>De onde vem a resposta</div>
<div class='pipe'><span>PEDE 2022–2025</span><i>→</i><span>Delta bronze · silver · gold</span><i>→</i><span>Análise exploratória</span><i>→</i><span>Treino + Optuna</span><i>→</i><span>MLflow</span><i>→</i><span>Quality gate</span><i>→</i><span>Unity Catalog @champion</span><i>→</i><span>Model Serving</span><i>→</i><span>Este app</span></div>
""")

ui("<div class='foot'>Datathon Fase 5 · Pós-Tech · pipeline Databricks: Delta → MLflow → Unity Catalog → "
   "Model Serving → Databricks App. Dados PEDE 2022–2025 anonimizados.</div>")
