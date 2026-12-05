"""
Radar de Demanda · Data League 2026 · Reto 2
Ejecutar:  streamlit run app.py
Necesita la carpeta artefactos/ (se crea con: python generar_artefactos.py)
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Radar de Demanda · Data League 2026", page_icon="📡", layout="wide")

A = "artefactos"
AV = ["< 25 %", "25–45 %", "45–65 %", "≥ 65 %"]
SWL = ["0–25 %", "25–50 %", "50–75 %", "75–<100 %", "100 %"]
SWMID = [0.125, 0.375, 0.625, 0.875, 1.0]
AVD = ["recién empieza a pagar", "va por un tercio de sus cuotas", "va a mitad de camino", "está por terminar de pagar"]
SWD = ["tiene casi toda su deuda en otras entidades", "tiene la mayor parte de su deuda fuera",
       "reparte su deuda con otras entidades", "tiene casi toda su deuda en el banco", "tiene toda su deuda en el banco"]
MES = {"2025-05": "May", "2025-06": "Jun", "2025-07": "Jul", "2025-08": "Ago"}
ESCALA = [[0, "#14254a"], [0.33, "#1d4fd8"], [0.66, "#22b8e6"], [1, "#f7b84b"]]

# ------------------------------------------------------------------ estilo
st.markdown("""
<style>
.stApp{background:radial-gradient(1100px 550px at 85% -10%,rgba(59,130,255,.20),transparent 60%),
 radial-gradient(800px 450px at -10% 10%,rgba(34,211,238,.09),transparent 60%),#060d1d}
.block-container{padding-top:1.6rem;max-width:1380px}
header[data-testid="stHeader"]{background:transparent}
.stApp,.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp h6,[data-testid="stMarkdownContainer"]{color:#eaf1ff}
[data-testid="stCaptionContainer"],.stApp small{color:#8ea3c8!important}
div[data-testid="stTabs"] button p{color:#8ea3c8;font-size:15px}
div[data-testid="stTabs"] button[aria-selected="true"] p{color:#22d3ee}
[data-testid="stMetricValue"]{color:#eaf1ff;font-size:24px}
[data-testid="stMetric"]{background:#0a1630;border:1px solid #1f3563;border-radius:12px;padding:8px 12px}
[data-testid="stSidebar"],section.main{background:transparent}
h1,h2,h3,h4,p,li,span,label,div{font-family:"Segoe UI",Inter,system-ui,sans-serif}
.hero{background:linear-gradient(135deg,#132b5e,#0e1d3f 55%,#0b1631);border:1px solid #2a4580;border-radius:20px;padding:26px 28px;position:relative;overflow:hidden}
.hero:after{content:"";position:absolute;right:-80px;top:-80px;width:280px;height:280px;border-radius:50%;background:radial-gradient(circle,rgba(34,211,238,.25),transparent 65%)}
.eye{color:#22d3ee;font-size:12px;font-weight:700;letter-spacing:1.6px;text-transform:uppercase}
.big{font-size:62px;font-weight:900;letter-spacing:-2px;line-height:1.05;background:linear-gradient(90deg,#fff,#9cc2ff 60%,#22d3ee);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{color:#c3d3f3;line-height:1.55;font-size:15px}
.chip{display:inline-block;background:rgba(59,130,255,.14);border:1px solid rgba(59,130,255,.35);color:#cfe0ff;padding:5px 12px;border-radius:30px;font-size:12.5px;font-weight:600;margin:4px 6px 0 0}
.chip.g{background:rgba(247,184,75,.12);border-color:rgba(247,184,75,.4);color:#ffe2a8}
.chip.k{background:rgba(52,211,153,.12);border-color:rgba(52,211,153,.4);color:#b9f5dc}
.kpi{position:relative;background:linear-gradient(160deg,#13254a,#0f1d3a);border:1px solid #1f3563;border-radius:16px;padding:16px 18px;height:100%;overflow:hidden}
.kpi:before{content:"";position:absolute;inset:0 0 auto 0;height:3px;background:linear-gradient(90deg,#3b82ff,#22d3ee)}
.kpi.gold:before{background:linear-gradient(90deg,#f7b84b,#ff8a3d)}.kpi.ok:before{background:linear-gradient(90deg,#34d399,#22d3ee)}.kpi.bad:before{background:linear-gradient(90deg,#fb7185,#f7b84b)}
.kpi .v{font-size:29px;font-weight:800;color:#eaf1ff;letter-spacing:-.5px}
.kpi .l{color:#8ea3c8;font-size:12.8px;margin-top:3px;line-height:1.4}
.card{background:linear-gradient(180deg,#0f1d3a,#0c1932);border:1px solid #1f3563;border-radius:16px;padding:18px 20px;height:100%}
.card b{color:#eaf1ff}.card span,.card p{color:#8ea3c8;font-size:13.5px;line-height:1.5}
.note{background:rgba(247,184,75,.08);border:1px solid rgba(247,184,75,.28);border-left:4px solid #f7b84b;color:#f3dfb8;padding:12px 14px;border-radius:10px;font-size:13.5px;line-height:1.5}
.note.b{background:rgba(59,130,255,.08);border-color:rgba(59,130,255,.3);border-left-color:#3b82ff;color:#cddcff}
.note.k{background:rgba(52,211,153,.07);border-color:rgba(52,211,153,.3);border-left-color:#34d399;color:#c4f2df}
.step{background:#0a1630;border:1px solid #2a4580;border-radius:14px;padding:14px;height:100%}
.step .n{width:28px;height:28px;border-radius:50%;display:grid;place-items:center;background:linear-gradient(135deg,#3b82ff,#22d3ee);font-weight:900;font-size:13px;color:#fff;margin-bottom:8px}
.step b{color:#eaf1ff;font-size:14px}.step span{color:#8ea3c8;font-size:12.5px}
.tag{display:inline-block;padding:3px 10px;border-radius:20px;font-size:12px;font-weight:800}
.t1{background:rgba(247,184,75,.16);color:#f7b84b}.t2{background:rgba(59,130,255,.16);color:#9cc2ff}.t3{background:rgba(142,163,200,.12);color:#8ea3c8}.t4{background:rgba(251,113,133,.14);color:#fb7185}
div[data-testid="stTabs"] button{font-weight:700}
div[data-testid="stTabs"] button[aria-selected="true"]{color:#22d3ee}
.titulo{display:flex;align-items:center;gap:14px;margin-bottom:6px}
.radar{width:44px;height:44px;border-radius:50%;border:2px solid #3b82ff;position:relative;overflow:hidden;background:radial-gradient(circle,rgba(34,211,238,.3) 0 28%,transparent 30%)}
.radar:after{content:"";position:absolute;inset:0;background:conic-gradient(from 0deg,rgba(34,211,238,.8),transparent 28%);animation:sp 3s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
</style>""", unsafe_allow_html=True)


def kpi(v, l, cls=""):
    return f'<div class="kpi {cls}"><div class="v">{v}</div><div class="l">{l}</div></div>'


def fmt(x):
    return f"{x:,.0f}".replace(",", " ")


def pc(x, d=1):
    return f"{x * 100:.{d}f} %"


def sol(x):
    return "S/ " + fmt(x)


def layout(fig, h=330, **kw):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=30, b=10), font=dict(family="Segoe UI, Inter, sans-serif", color="#c3d3f3"),
                      legend=dict(orientation="h", y=1.12, x=0), **kw)
    fig.update_xaxes(gridcolor="#1f3563", zeroline=False)
    fig.update_yaxes(gridcolor="#1f3563", zeroline=False)
    return fig


# ------------------------------------------------------------------ datos
@st.cache_data
def cargar():
    if not os.path.exists(f"{A}/tasas_finales.csv"):
        return None
    tasas = pd.read_csv(f"{A}/tasas_finales.csv")
    cli = pd.read_csv(f"{A}/clientes_mvp.csv")
    hist = pd.read_csv(f"{A}/historico_perfiles.csv")
    val = pd.read_csv(f"{A}/validacion_agosto.csv")
    gan = pd.read_csv(f"{A}/curva_ganancia_agosto.csv")
    der = pd.read_csv(f"{A}/deriva_ago_sep.csv")
    res = json.load(open(f"{A}/resumen.json"))
    info = cli.groupby("ID_PERFIL").agg(N=("ID_REGISTRO", "size"), EDAD=("EDAD", "median"), INGRESO=("INGRESO", "median"),
                                        DEUDA=("SALCAP_TOT_RCC", "median"), NROENT=("NROENT_TOT_RCC", "mean"),
                                        PEND=("MESES_PENDIENTES_MAX", "median")).reset_index()
    p = tasas.merge(info, on="ID_PERFIL").merge(hist, on="ID_PERFIL")
    p["K"] = p["ID_PERFIL"].str[1:].astype(int) - 1
    p["FILA"], p["COL"] = p["K"] // 5, p["K"] % 5
    p["CRED"] = p["N"] * p["TASA_ESTIMADA"]
    p["FUGA"] = p["CRED"] * (1 - p["COL"].map(lambda c: SWMID[c]))
    p = p.sort_values("TASA_ESTIMADA", ascending=False).reset_index(drop=True)
    p["RANK"] = np.arange(1, 21)
    p = p.sort_values("K").reset_index(drop=True)
    cli = cli.sort_values("PROBABILIDAD", ascending=False).reset_index(drop=True)
    cli["RANKING"] = np.arange(1, len(cli) + 1)
    return p, cli, val, gan, der, res


data = cargar()
if data is None:
    st.error("No encuentro la carpeta **artefactos/**. Ejecuta primero:  `python generar_artefactos.py`")
    st.stop()
P, CLI, VAL, GAN, DER, RES = data
N = int(P["N"].sum())
CRED = float(P["CRED"].sum())
TG = CRED / N
GM = RES["tasa_global_mes"]
BYT = P.sort_values("RANK")


def prio(r):
    if r["TASA_ESTIMADA"] < 0.15:
        return "No llamar", "t4"
    return ("Prioridad 1", "t1") if int(r["RANK"]) <= 5 else ("Prioridad 2", "t2") if int(r["RANK"]) <= 12 else ("Prioridad 3", "t3")


def accion(r):
    if r["TASA_ESTIMADA"] < 0.15:
        return "Baja demanda: no gastar llamadas comerciales; mantener la relación por canales digitales."
    if r["COL"] <= 1 and r["FILA"] >= 2:
        return "Llamar primero con oferta de **compra de deuda / consolidación**: alta demanda y casi toda su deuda está en la competencia."
    if r["FILA"] == 3:
        return "Llamar con oferta de **renovación**: están por terminar su crédito."
    if r["COL"] <= 1:
        return "Oferta de **consolidación** para traer al banco la deuda de otras entidades."
    return "Oferta estándar de crédito de consumo, después de cubrir la prioridad 1."


def desc(r):
    return f"Clientes que **{AVD[int(r['FILA'])]}** (avance {AV[int(r['FILA'])]}) y **{SWD[int(r['COL'])]}** ({SWL[int(r['COL'])]} de su deuda en el banco)."


def heatmap(valores, texto, h=430, escala=ESCALA, zmid=None):
    z = np.array(valores).reshape(4, 5)
    t = np.array(texto).reshape(4, 5)
    fig = go.Figure(go.Heatmap(z=z, x=SWL, y=AV, text=t, texttemplate="%{text}", textfont=dict(size=14, color="white"),
                               colorscale=escala, zmid=zmid, showscale=False, xgap=6, ygap=6,
                               hovertemplate="%{text}<extra></extra>"))
    layout(fig, h)
    fig.update_xaxes(title="% de la deuda del cliente en el banco →", side="top", showgrid=False)
    fig.update_yaxes(title="Avance en el pago de cuotas", showgrid=False)
    return fig


# ------------------------------------------------------------------ encabezado
st.markdown('<div class="titulo"><div class="radar"></div><div><h2 style="margin:0">Radar de Demanda</h2>'
            '<span style="color:#8ea3c8">Data League 2026 · Reto 2 · Perfiles con mayor demanda de crédito de consumo</span></div></div>',
            unsafe_allow_html=True)

tabs = st.tabs(["📊 Resumen", "🗺️ Mapa de demanda", "📞 Planificador", "🧪 Simulador", "🤖 Copiloto", "✅ Validación", "🚀 Producción"])

# ================================================================== 1 RESUMEN
with tabs[0]:
    c1, c2 = st.columns([1.35, 1])
    with c1:
        st.markdown(f"""<div class="hero"><div class="eye">Campaña de crédito de consumo · octubre 2025</div>
        <div class="big">{fmt(CRED)}</div>
        <p style="font-size:17px;margin:8px 0 4px"><b>créditos esperados en octubre</b> entre los <b>{fmt(N)}</b> clientes del corte de septiembre.</p>
        <p>El banco no puede llamar a todos. El Radar estima qué proporción de cada uno de los 20 perfiles tomará un crédito y lo convierte en
        decisiones: <b>a quién llamar primero, cuántas llamadas hacer y cuántos créditos esperar</b>.</p>
        <span class="chip k">MAE Kaggle privado 0.004711 · Top 10</span><span class="chip">Validación fuera de tiempo</span><span class="chip g">Ensamble de 7 modelos</span>
        </div>""", unsafe_allow_html=True)
    with c2:
        top, low = BYT.iloc[0], BYT.iloc[-1]
        a, b = st.columns(2)
        a.markdown(kpi(pc(TG), "tasa de demanda esperada (ponderada)"), unsafe_allow_html=True)
        b.markdown(kpi(f"{top.ID_PERFIL} · {pc(top.TASA_ESTIMADA)}", f"mayor demanda ({AV[int(top.FILA)]} avance, {SWL[int(top.COL)]} en banco)", "gold"), unsafe_allow_html=True)
        st.write("")
        a, b = st.columns(2)
        a.markdown(kpi(f"{top.TASA_ESTIMADA / low.TASA_ESTIMADA:.1f}×", "más demanda en el mejor perfil que en el peor", "ok"), unsafe_allow_html=True)
        b.markdown(kpi(fmt(P.loc[P.COL <= 1, "CRED"].sum()), "créditos esperados en clientes con poca deuda en el banco (riesgo de fuga)", "bad"), unsafe_allow_html=True)
    st.write("")
    m = lambda d: (d["CRED"].sum() / d["N"].sum())
    i1, i2, i3 = st.columns(3)
    i1.markdown(f'<div class="card"><b>📈 A más avance, más demanda</b><p>La demanda sube de <b>{pc(m(P[(P.FILA == 0) & (P.COL < 4)]))}</b> (avance &lt; 25 %) a '
                f'<b>{pc(m(P[(P.FILA == 3) & (P.COL < 4)]))}</b> (avance ≥ 65 %). Quien está por terminar su crédito busca uno nuevo.</p></div>', unsafe_allow_html=True)
    i2.markdown(f'<div class="card"><b>🏦 Clientes 100 % del banco casi no demandan</b><p>Tienen <b>{pc(m(P[P.COL == 4]))}</b> de demanda frente a '
                f'<b>{pc(m(P[P.COL < 4]))}</b> del resto: <b>{fmt(P[P.COL == 4].N.sum())}</b> clientes donde no conviene gastar llamadas.</p></div>', unsafe_allow_html=True)
    i3.markdown('<div class="card"><b>⚠️ El riesgo es la competencia</b><p>El TARGET cuenta desembolsos en <b>cualquier entidad</b>. Los perfiles con alta demanda y poca '
                'deuda en el banco tomarán su crédito con o sin nosotros: hay que llamarlos primero.</p></div>', unsafe_allow_html=True)
    st.write("")
    g1, g2 = st.columns([1.4, 1])
    with g1:
        st.markdown("#### La demanda cambia mes a mes")
        meses = [MES[k] for k in GM] + ["Oct (est.)"]
        vals = list(GM.values()) + [TG]
        colores = ["#3b82ff" if k != "2025-07" else "#f7b84b" for k in GM] + ["#22d3ee"]
        fig = go.Figure(go.Bar(x=meses, y=vals, marker_color=colores, text=[pc(v) for v in vals], textposition="outside"))
        st.plotly_chart(layout(fig, 320, yaxis_tickformat=".0%", showlegend=False), use_container_width=True)
        st.caption("Julio es un pico (28.4 %): el modelo le da menos peso (0.35) para no sobreestimar octubre.")
    with g2:
        st.markdown("#### Ranking de perfiles")
        r = BYT.iloc[::-1]
        fig = go.Figure(go.Bar(y=r.ID_PERFIL, x=r.TASA_ESTIMADA, orientation="h", text=[pc(v) for v in r.TASA_ESTIMADA], textposition="outside",
                               marker=dict(color=r.TASA_ESTIMADA, colorscale=ESCALA)))
        st.plotly_chart(layout(fig, 520, xaxis_tickformat=".0%", showlegend=False, xaxis_range=[0, r.TASA_ESTIMADA.max() * 1.18]), use_container_width=True)

# ================================================================== 2 MAPA
with tabs[1]:
    st.markdown('<div class="eye">Mapa de demanda</div>', unsafe_allow_html=True)
    st.markdown("### ¿Dónde está la demanda de octubre?")
    met = st.radio("Métrica", ["Tasa de demanda", "Créditos esperados", "Clientes", "Riesgo de fuga"], horizontal=True, label_visibility="collapsed")
    col = {"Tasa de demanda": "TASA_ESTIMADA", "Créditos esperados": "CRED", "Clientes": "N", "Riesgo de fuga": "FUGA"}[met]
    fm = (lambda v: pc(v)) if col == "TASA_ESTIMADA" else fmt
    c1, c2 = st.columns([1.5, 1])
    with c1:
        txt = [f"<b>{r.ID_PERFIL}</b><br>{fm(r[col])}<br><span style='font-size:11px'>#{int(r.RANK)}</span>" for _, r in P.iterrows()]
        st.plotly_chart(heatmap(P[col], txt, 470), use_container_width=True)
    with c2:
        sel = st.selectbox("Perfil", BYT.ID_PERFIL, format_func=lambda x: f"{x} · {pc(P.set_index('ID_PERFIL').loc[x, 'TASA_ESTIMADA'])}")
        r = P.set_index("ID_PERFIL").loc[sel]
        pt, pcl = prio(r)
        st.markdown(f'<h3 style="margin:0">{sel} <span class="tag {pcl}">{pt}</span></h3>', unsafe_allow_html=True)
        st.markdown(desc(r))
        a, b, c = st.columns(3)
        a.metric("Demanda oct.", pc(r.TASA_ESTIMADA))
        b.metric("Créditos esperados", fmt(r.CRED))
        c.metric("Ranking", f"#{int(r.RANK)} de 20")
        a, b, c = st.columns(3)
        a.metric("Clientes", fmt(r.N))
        b.metric("Edad mediana", f"{r.EDAD:.0f}")
        c.metric("Ingreso mediano", sol(r.INGRESO))
        a, b, c = st.columns(3)
        a.metric("Deuda total med.", sol(r.DEUDA))
        b.metric("Entidades con deuda", f"{r.NROENT:.1f}")
        c.metric("Meses pendientes", f"{r.PEND:.0f}")
        hm = [r[k] for k in MES] + [r.TASA_ESTIMADA]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(MES.values()), y=hm[:4], mode="lines+markers", line=dict(color="#3b82ff", width=3), fill="tozeroy",
                                 fillcolor="rgba(59,130,255,.12)", name="real"))
        fig.add_trace(go.Scatter(x=["Ago", "Oct"], y=[hm[3], hm[4]], mode="lines+markers", line=dict(color="#f7b84b", width=3, dash="dash"), name="estimado"))
        st.plotly_chart(layout(fig, 200, yaxis_tickformat=".0%"), use_container_width=True)
        st.markdown(f'<div class="note k"><b>Acción recomendada:</b> {accion(r)}</div>', unsafe_allow_html=True)

# ================================================================== 3 PLANIFICADOR
with tabs[2]:
    st.markdown('<div class="eye">Planificador de campaña</div>', unsafe_allow_html=True)
    st.markdown("### ¿A quién llamar y cuántas llamadas hacer?")
    c1, c2 = st.columns([1, 3])
    with c1:
        esc = {"Modelo (octubre)": 1.0, "Conservador: como mayo–junio": GM["2025-06"] / TG, "Como agosto": GM["2025-08"] / TG, "Pico: como julio": GM["2025-07"] / TG}
        llamadas = st.slider("Llamadas disponibles", 0, N, 15000, 500)
        costo = st.slider("Costo por llamada (S/)", 1.0, 30.0, 8.0, 0.5)
        margen = st.slider("Margen por crédito colocado (S/)", 50, 2000, 350, 25)
        capt = st.slider("% de interesados que el banco capta", 5, 80, 20) / 100
        f = esc[st.selectbox("Escenario de demanda", list(esc))]
        filtro = st.multiselect("Excluir perfiles", P.ID_PERFIL, default=[])
    p = np.minimum(1, CLI["PROBABILIDAD"].values * f)
    keep = ~CLI["ID_PERFIL"].isin(filtro).values
    pk = p[keep]
    cs = np.concatenate([[0], np.cumsum(pk)])
    n = len(pk)
    k = min(llamadas, n)
    esperado, total = cs[k], cs[-1]
    azar = k * p.sum() / len(p)
    ret = capt * margen * cs - costo * np.arange(n + 1)
    opt = int(ret.argmax())
    with c2:
        a, b, c, d = st.columns(4)
        a.markdown(kpi(fmt(esperado), f"créditos esperados entre los {fmt(k)} contactados"), unsafe_allow_html=True)
        b.markdown(kpi(f"{esperado / azar:.2f}×" if azar else "–", f"más créditos que llamar al azar ({fmt(azar)})", "ok"), unsafe_allow_html=True)
        c.markdown(kpi(sol(capt * margen * esperado - costo * k), f"retorno neto · {fmt(capt * esperado)} créditos captados", "gold"), unsafe_allow_html=True)
        d.markdown(kpi(fmt(opt), f"llamadas óptimas (retorno máx. {sol(ret[opt])})", "bad"), unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        paso = max(1, n // 400)
        xs = np.arange(0, n + 1, paso)
        fig = go.Figure(go.Scatter(x=xs, y=ret[xs], fill="tozeroy", line=dict(color="#22d3ee", width=3), fillcolor="rgba(34,211,238,.12)", name="retorno"))
        fig.add_trace(go.Scatter(x=[opt], y=[ret[opt]], mode="markers+text", marker=dict(size=14, color="#f7b84b"), text=[f"óptimo {fmt(opt)}"], textposition="bottom right", name="óptimo"))
        fig.add_vline(x=k, line_dash="dash", line_color="#3b82ff")
        g1.markdown("##### Retorno neto según número de llamadas")
        g1.plotly_chart(layout(fig, 300, showlegend=False, xaxis_title="llamadas", yaxis_title="S/"), use_container_width=True)
        gx = np.linspace(0, 1, 101)
        gy = cs[(gx * n).astype(int)] / total
        fig = go.Figure(go.Scatter(x=gx, y=gy, fill="tozeroy", line=dict(color="#34d399", width=3), fillcolor="rgba(52,211,153,.12)", name="Radar"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="#5d719b", dash="dash"), name="Azar"))
        g2.markdown("##### Créditos captados vs llamar al azar")
        g2.plotly_chart(layout(fig, 300, xaxis_tickformat=".0%", yaxis_tickformat=".0%", xaxis_title="% de clientes llamados"), use_container_width=True)
    lista = CLI[keep].head(k).copy()
    lista["PRIORIDAD"] = np.where(lista["RANKING"] <= 0.1 * len(CLI), "Prioridad 1", np.where(lista["RANKING"] <= 0.3 * len(CLI), "Prioridad 2", "Prioridad 3"))
    resumen_p = lista.groupby("ID_PERFIL").agg(A_LLAMAR=("ID_REGISTRO", "size"), CREDITOS_ESP=("PROBABILIDAD", "sum")).reset_index()
    tab = P[["ID_PERFIL", "RANK", "TASA_ESTIMADA", "N"]].merge(resumen_p, on="ID_PERFIL", how="left").fillna(0).sort_values("RANK")
    tab["DESCRIPCION"] = [f"{AV[(int(x[1:]) - 1) // 5]} avance · {SWL[(int(x[1:]) - 1) % 5]} en banco" for x in tab.ID_PERFIL]
    tab["COBERTURA"] = tab["A_LLAMAR"] / tab["N"]
    st.markdown("##### Plan por perfil")
    st.dataframe(tab[["RANK", "ID_PERFIL", "DESCRIPCION", "TASA_ESTIMADA", "N", "A_LLAMAR", "COBERTURA", "CREDITOS_ESP"]], hide_index=True, use_container_width=True,
                 column_config={"RANK": "Orden", "ID_PERFIL": "Perfil", "DESCRIPCION": "Descripción",
                                "TASA_ESTIMADA": st.column_config.NumberColumn("Demanda", format="%.3f"), "N": "Clientes",
                                "A_LLAMAR": st.column_config.NumberColumn("A llamar", format="%d"),
                                "COBERTURA": st.column_config.ProgressColumn("Cobertura", min_value=0, max_value=1, format="percent"),
                                "CREDITOS_ESP": st.column_config.NumberColumn("Créditos esp.", format="%.0f")})
    st.download_button("⬇ Descargar lista de llamadas (CSV para el CRM)",
                       lista[["RANKING", "ID_REGISTRO", "ID_PERFIL", "PROBABILIDAD", "PRIORIDAD"]].to_csv(index=False).encode("utf-8-sig"),
                       "lista_llamadas_radar.csv", "text/csv", type="primary")

# ================================================================== 4 SIMULADOR
with tabs[3]:
    st.markdown('<div class="eye">Simulador de escenarios</div>', unsafe_allow_html=True)
    st.markdown("### ¿Y si octubre se parece a julio?")
    c1, c2 = st.columns([1, 3])
    with c1:
        preset = st.radio("Punto de partida", ["Modelo", "May–Jun", "Agosto", "Julio (pico)"], horizontal=False)
        base_lvl = {"Modelo": TG, "May–Jun": GM["2025-06"], "Agosto": GM["2025-08"], "Julio (pico)": GM["2025-07"]}[preset]
        lvl = st.slider("Tasa global de octubre (%)", 12.0, 32.0, round(base_lvl * 100, 1), 0.1) / 100
        mig = st.slider("% de clientes que sube de fila de avance", 0, 40, 0) / 100
        dsw = st.slider("Cambio en la deuda concentrada en el banco (%)", -20, 20, 0) / 100
        st.markdown('<div class="note b">Supuesto: el escenario escala las tasas de todos los perfiles en la misma proporción y mueve clientes entre perfiles. '
                    'Es una herramienta de planificación, no una predicción nueva.</div>', unsafe_allow_html=True)
    nn = P.set_index("K")["N"].astype(float).to_dict()
    n2 = {k: 0.0 for k in range(20)}
    for kk in range(20):
        up = nn[kk] * mig if kk // 5 < 3 else 0
        n2[kk] += nn[kk] - up
        if up:
            n2[kk + 5] += up
    n3 = {k: 0.0 for k in range(20)}
    for kk in range(20):
        c = kk % 5
        mv, to = 0.0, kk
        if dsw > 0 and c < 3:
            mv, to = n2[kk] * dsw, kk + 1
        elif dsw < 0 and 0 < c < 4:
            mv, to = n2[kk] * -dsw, kk - 1
        n3[kk] += n2[kk] - mv
        n3[to] += mv
    fs = 1.0 if abs(lvl - TG) < 0.0006 else lvl / TG
    sim = np.array([n3[kk] * min(1, P.set_index("K").loc[kk, "TASA_ESTIMADA"] * fs) for kk in range(20)])
    tot = sim.sum()
    dif = sim - P.sort_values("K")["CRED"].values
    with c2:
        a, b, c, d = st.columns(4)
        a.markdown(kpi(fmt(tot), "créditos esperados en el escenario"), unsafe_allow_html=True)
        b.markdown(kpi(("+" if tot >= CRED else "") + fmt(tot - CRED), f"vs. modelo base ({fmt(CRED)})", "ok" if tot >= CRED else "bad"), unsafe_allow_html=True)
        c.markdown(kpi(pc(tot / N), "tasa global simulada", "gold"), unsafe_allow_html=True)
        llam = tot / max(0.05, BYT.head(8).TASA_ESTIMADA.mean() * fs)
        d.markdown(kpi(f"{int(np.ceil(llam / (60 * 22)))}", f"asesores necesarios ({fmt(llam)} llamadas, 60/día, 22 días)"), unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        xs = [MES[k] for k in GM] + ["Modelo", "Simulado"]
        ys = [v * N for v in GM.values()] + [CRED, tot]
        fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=["#2a4580"] * 4 + ["#3b82ff", "#f7b84b"], text=[fmt(v) for v in ys], textposition="outside"))
        g1.markdown("##### Créditos esperados por escenario")
        g1.plotly_chart(layout(fig, 340, showlegend=False), use_container_width=True)
        g2.markdown("##### Cambio por perfil (simulado − modelo)")
        txt = [f"<b>P{k + 1:02d}</b><br>{'+' if v >= 0 else ''}{v:,.0f}" for k, v in enumerate(dif)]
        mx = max(abs(dif).max(), 1)
        g2.plotly_chart(heatmap(dif, txt, 340, [[0, "#fb7185"], [0.5, "#13254a"], [1, "#34d399"]], 0).update_traces(zmin=-mx, zmax=mx), use_container_width=True)

# ================================================================== 5 COPILOTO
with tabs[4]:
    st.markdown('<div class="eye">Copiloto del gestor</div>', unsafe_allow_html=True)
    st.markdown("### Pregúntale al Radar")
    st.caption("Respuestas generadas automáticamente a partir de las predicciones del modelo (reglas locales, sin API ni internet).")

    def responder(q):
        s = q.lower()
        import re
        m_id = re.search(r"DL\d{5,}", q.upper())
        if m_id:
            i = CLI.index[CLI.ID_REGISTRO == m_id.group(0)]
            if len(i) == 0:
                return f"No encontré **{m_id.group(0)}**.", None
            return None, CLI.loc[i[0]]
        m_p = re.search(r"\bP\s?(\d{1,2})\b", q.upper())
        if m_p and 1 <= int(m_p.group(1)) <= 20:
            r = P[P.K == int(m_p.group(1)) - 1].iloc[0]
            return (f"**P{int(r.K) + 1:02d}** · {desc(r)} Demanda estimada **{pc(r.TASA_ESTIMADA)}** (#{int(r.RANK)} de 20): de sus **{fmt(r.N)}** clientes esperamos "
                    f"**{fmt(r.CRED)}** créditos. En agosto su tasa real fue {pc(r['2025-08'])}.\n\n**Qué hacer:** {accion(r)}"), None
        if any(w in s for w in ["no debo", "no llam", "evitar"]):
            b = P[P.TASA_ESTIMADA < 0.15]
            return (f"No gastes llamadas en **{', '.join(b.ID_PERFIL)}**: clientes con el 100 % de su deuda en el banco, con {pc(b.TASA_ESTIMADA.min())}–"
                    f"{pc(b.TASA_ESTIMADA.max())} de demanda. Son **{fmt(b.N.sum())}** clientes ({pc(b.N.sum() / N, 0)} de la base)."), None
        if any(w in s for w in ["primero", "priori", "quién", "quien"]):
            t = BYT.head(5)
            return (f"Empieza por **{', '.join(t.ID_PERFIL)}**: entre {pc(t.TASA_ESTIMADA.min())} y {pc(t.TASA_ESTIMADA.max())} de demanda, "
                    f"**{fmt(t.N.sum())}** clientes y **{fmt(t.CRED.sum())}** créditos esperados. Tienen avance alto en sus cuotas y poca deuda en el banco."), None
        if any(w in s for w in ["fuga", "compet", "riesgo"]):
            t = P.sort_values("FUGA", ascending=False).head(4)
            return (f"El mayor riesgo de que el crédito se vaya a otra entidad está en **{', '.join(t.ID_PERFIL)}** (~**{fmt(t.FUGA.sum())}** créditos). "
                    "Recomendación: oferta de **compra de deuda** antes de que la competencia los llame."), None
        if any(w in s for w in ["julio", "pico", "escenario"]):
            fx = GM["2025-07"] / TG
            return f"Si octubre se comporta como julio, los créditos pasarían de **{fmt(CRED)}** a **~{fmt(CRED * fx)}** (+{fmt(CRED * (fx - 1))}). Pruébalo en el Simulador.", None
        if any(w in s for w in ["confia", "valid", "error", "mae"]):
            mm = RES["mae_oot_agosto"]
            return (f"En Kaggle (octubre real) el MAE fue **0.004711**. En la validación fuera de tiempo de agosto: **{mm['TASA_MODELO']:.4f}** frente a "
                    f"{mm['BASE_TASA_GLOBAL']:.4f} (tasa global) y {mm['BASE_HIST_PERFIL']:.4f} (histórico por perfil), con AUC **{RES['auc_oot_agosto']:.3f}**."), None
        if any(w in s for w in ["crédito", "credito", "cuánt", "cuant", "esper"]):
            return f"Esperamos **{fmt(CRED)}** créditos en octubre entre {fmt(N)} clientes (tasa {pc(TG)}).", None
        return "Puedo responder sobre **prioridades**, **créditos esperados**, **riesgo de fuga**, **escenarios**, **confiabilidad**, un perfil (ej. **P16**) o un cliente (ej. **DL1000226**).", None

    if "chat" not in st.session_state:
        st.session_state.chat = []
    c1, c2 = st.columns([1.5, 1])
    with c1:
        sugeridas = ["¿Qué perfiles llamo primero?", "¿A quiénes no debo llamar?", "¿Dónde está el riesgo de fuga?", "Explica P16",
                     "¿Qué pasa si octubre es como julio?", "¿Qué tan confiable es el modelo?", CLI.ID_REGISTRO.iloc[0]]
        cols = st.columns(4)
        for i, q in enumerate(sugeridas):
            if cols[i % 4].button(q, key=f"q{i}", use_container_width=True):
                st.session_state.pend = q
        q = st.chat_input("Pregunta algo o escribe un ID de cliente…")
        q = q or st.session_state.pop("pend", None)
        if q:
            txt, cli_row = responder(q)
            st.session_state.chat.append(("user", q))
            if cli_row is not None:
                st.session_state.cliente = cli_row
                txt = (f"**{cli_row.ID_REGISTRO}** está en el puesto **#{fmt(cli_row.RANKING)}** (top {max(1, int(np.ceil(cli_row.RANKING / len(CLI) * 100)))} %) "
                       f"con **{pc(cli_row.PROBABILIDAD)}** de probabilidad · perfil {cli_row.ID_PERFIL}. Te dejé su ficha a la derecha.")
            st.session_state.chat.append(("assistant", txt))
        for rol, t in st.session_state.chat[-12:]:
            with st.chat_message(rol, avatar="🧑‍💼" if rol == "user" else "📡"):
                st.markdown(t)
    with c2:
        st.markdown("##### Ficha de cliente")
        cr = st.session_state.get("cliente")
        if cr is None:
            st.markdown('<div class="note b">Escribe un ID_REGISTRO en el chat para ver su ficha, prioridad y guion sugerido.</div>', unsafe_allow_html=True)
        else:
            top = cr.RANKING / len(CLI)
            lv = ("Prioridad 1", "t1") if top <= .1 else ("Prioridad 2", "t2") if top <= .3 else ("Prioridad 3", "t3") if top <= .6 else ("No llamar", "t4")
            st.markdown(f'<h3 style="margin:0">{cr.ID_REGISTRO} <span class="tag {lv[1]}">{lv[0]}</span></h3>', unsafe_allow_html=True)
            a, b, c = st.columns(3)
            a.metric("Probabilidad", pc(cr.PROBABILIDAD))
            b.metric("Ranking", f"#{fmt(cr.RANKING)}")
            c.metric("Perfil", cr.ID_PERFIL)
            g = CLI.PROBABILIDAD.mean()
            av, sw = cr.AVANCE_CUO_TOT, cr.SOW_ENT
            why = [f"Ya pagó {av:.0f} % de sus cuotas: está por terminar su crédito." if av >= 65 else
                   f"Va a mitad de camino ({av:.0f} % de avance)." if av >= 45 else f"Recién empieza a pagar ({av:.0f} % de avance).",
                   "Toda su deuda está en el banco." if sw >= 100 else f"{sw:.0f} % de su deuda está en el banco." if sw >= 50 else
                   f"Solo {sw:.0f} % de su deuda está en el banco: trabaja con la competencia.",
                   f"Su probabilidad es {cr.PROBABILIDAD / g:.1f}× el promedio ({pc(g)}); trabaja con {cr.NROENT_TOT_RCC:.0f} entidades."]
            st.markdown("**Por qué**\n" + "\n".join(f"- {w}" for w in why))
            guion = ("Cliente de baja prioridad: sin llamada comercial." if cr.PROBABILIDAD < 0.12 else
                     "Buenos días, le llamamos del banco. Vemos que ha avanzado muy bien con sus pagos; tenemos una opción para unificar sus deudas con mejores condiciones. ¿Le cuento?"
                     if sw < 50 and av >= 45 else
                     "Buenos días, le llamamos del banco. Está por terminar su crédito y tenemos una renovación pensada para usted. ¿Le interesa conocerla?"
                     if av >= 65 else "Buenos días, le llamamos del banco para contarle sobre las opciones de crédito que tenemos para usted. ¿Tiene un minuto?")
            st.markdown(f'<div class="note b"><b>Guion sugerido:</b> “{guion}”</div>', unsafe_allow_html=True)
            st.caption("Generado automáticamente por reglas a partir del modelo. La decisión final es del asesor.")

# ================================================================== 6 VALIDACIÓN
with tabs[5]:
    st.markdown('<div class="eye">Validación del modelo</div>', unsafe_allow_html=True)
    st.markdown("### ¿Qué tan bien funciona frente a una línea base?")
    st.caption("Validación fuera de tiempo: entrena mayo–julio y predice agosto, igual que en producción. Sin fuga: se excluyen ID, FECHA y TARGET.")
    mm = RES["mae_oot_agosto"]
    g20 = float(np.interp(0.2, GAN.PCT_CONTACTADOS, GAN.PCT_CREDITOS_CAPTADOS))
    a, b, c, d = st.columns(4)
    a.markdown(kpi("0.004711", "MAE Kaggle (octubre real, 70 % privado) · Top 10", "ok"), unsafe_allow_html=True)
    b.markdown(kpi(f"{mm['TASA_MODELO']:.4f}", "MAE fuera de tiempo en agosto (20 perfiles)"), unsafe_allow_html=True)
    c.markdown(kpi(f"{RES['auc_oot_agosto']:.3f}", "AUC en agosto: ordena clientes mejor que el azar (0.5)", "gold"), unsafe_allow_html=True)
    d.markdown(kpi(pc(g20, 0), "de los créditos reales de agosto estaban en el 20 % de clientes con mayor probabilidad", "bad"), unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    nombres = {"TASA_MODELO": "Radar (ensamble)", "BASE_HIST_SIN_JULIO": "Histórico sin julio (may–jun)", "BASE_HIST_PERFIL": "Histórico por perfil (may–jul)",
               "BASE_TASA_GLOBAL": "Tasa global constante", "BASE_ULTIMO_MES": "Repetir el último mes (julio)", "BASE_PLANTILLA_05": "Plantilla 0.5"}
    dfm = pd.DataFrame([(nombres[k], v) for k, v in mm.items() if k in nombres]).rename(columns={0: "Método", 1: "MAE"}).sort_values("MAE", ascending=False)
    colr = ["#34d399" if m == "Radar (ensamble)" else "#a78bfa" if "sin julio" in m else "#3b4f7a" for m in dfm["Método"]]
    fig = go.Figure(go.Bar(y=dfm["Método"], x=dfm["MAE"], orientation="h", marker_color=colr, text=[f"{v:.4f}" for v in dfm["MAE"]], textposition="outside"))
    g1.markdown("##### MAE en agosto: modelo vs líneas base")
    g1.plotly_chart(layout(fig, 340, showlegend=False, xaxis_type="log", xaxis_title="MAE (escala log)"), use_container_width=True)
    fig = go.Figure(go.Scatter(x=VAL.TASA_REAL, y=VAL.TASA_MODELO, mode="markers+text", text=VAL.ID_PERFIL, textposition="top center",
                               marker=dict(size=13, color="#22d3ee", line=dict(color="#060d1d", width=2))))
    lo, hi = VAL[["TASA_REAL", "TASA_MODELO"]].min().min() * .9, VAL[["TASA_REAL", "TASA_MODELO"]].max().max() * 1.05
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#5d719b", dash="dash")))
    g2.markdown("##### Real vs estimado por perfil (agosto)")
    g2.plotly_chart(layout(fig, 340, showlegend=False, xaxis_tickformat=".0%", yaxis_tickformat=".0%", xaxis_title="real", yaxis_title="estimado"), use_container_width=True)
    g1, g2 = st.columns(2)
    fig = go.Figure(go.Scatter(x=GAN.PCT_CONTACTADOS, y=GAN.PCT_CREDITOS_CAPTADOS, fill="tozeroy", line=dict(color="#34d399", width=3), fillcolor="rgba(52,211,153,.12)", name="Modelo"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="#5d719b", dash="dash"), name="Azar"))
    g1.markdown("##### Curva de ganancia real (agosto)")
    g1.plotly_chart(layout(fig, 320, xaxis_tickformat=".0%", yaxis_tickformat=".0%", xaxis_title="% de clientes llamados"), use_container_width=True)
    with g2:
        st.markdown("##### Lectura honesta de los resultados")
        st.markdown(f"""
- El modelo mejora **{pc(1 - mm['TASA_MODELO'] / mm['BASE_TASA_GLOBAL'], 0)}** frente a una tasa global y **{pc(1 - mm['TASA_MODELO'] / mm['BASE_HIST_PERFIL'], 0)}** frente al histórico por perfil (may–jul).
- En Kaggle, sobre octubre real, el error bajó a **0.0047** (menos de medio punto porcentual por perfil).
- ⚠️ Agosto volvió al nivel de mayo–junio, por eso un promedio **sin julio** es una base exigente ({mm['BASE_HIST_SIN_JULIO']:.4f}). La ventaja del modelo es que **ordena a cada cliente** (AUC {RES['auc_oot_agosto']:.2f}): eso permite decidir a quién llamar, algo que un promedio por perfil no puede hacer.
- Límite: predice si el cliente tomará un crédito **en cualquier entidad**, no si aceptará nuestra oferta (la captación es un supuesto editable).
- ⚠️ SBS_ORDINAL quedó constante (formato «0.NORMAL»); la calificación igual entra como variable categórica. Mejora pendiente.""")

# ================================================================== 7 PRODUCCIÓN
with tabs[6]:
    st.markdown('<div class="eye">Escalabilidad e implementación</div>', unsafe_allow_html=True)
    st.markdown("### Del datathon a producción")
    pasos = [("Nuevo corte", "Cierre de mes: datos del banco + RCC de la SBS."), ("Calidad y deriva", "Faltantes, valores raros y cambio de distribución."),
             ("Reentrenar", "Ventana móvil de 4 meses, pesos por mes, validación fuera de tiempo."), ("Puntuar", "Probabilidad por cliente y tasa por perfil."),
             ("Radar", "Mapa, plan de llamadas y escenarios para el gestor."), ("CRM / call center", "Lista priorizada; el resultado de cada llamada vuelve al modelo.")]
    cols = st.columns(6)
    for i, (t, s) in enumerate(pasos):
        cols[i].markdown(f'<div class="step"><div class="n">{i + 1}</div><b>{t}</b><br><span>{s}</span></div>', unsafe_allow_html=True)
    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### 📦 Volumen e integración")
        st.markdown(f"""- Hoy: **{fmt(272730 + N)}** registros; el ciclo completo corre en minutos en una laptop.
- Escala a **millones de clientes**: puntaje por lotes y modelos paralelizables.
- Salida **CSV / API** (ID, perfil, probabilidad, prioridad) lista para el CRM.
- Reentrenamiento mensual con ventana móvil y validación fuera de tiempo antes de publicar.
- El resultado de cada llamada se guarda para un futuro **modelo de aceptación**.""")
    with c2:
        st.markdown("##### 🛡️ Uso responsable")
        gen = CLI.groupby("GENERO").PROBABILIDAD.mean()
        st.markdown(f"""- **Sesgos:** probabilidad promedio por género F {pc(gen.get('F', np.nan))} vs M {pc(gen.get('M', np.nan))}; se monitorea cada mes y se evalúa retirar GÉNERO, EDAD y ESTADO_CIVIL.
- **Privacidad:** Ley N.° 29733; IDs anonimizados; el Radar corre localmente, los datos no salen del banco.
- **Uso declarado de IA:** asistente de código y redacción; las decisiones de modelado y validación son del equipo.
- **Decisión humana:** el Radar prioriza, el asesor decide; lista de exclusión para quien no quiere ser contactado.""")
    with c3:
        st.markdown("##### 📡 Deriva ago → sep")
        d = DER.copy()
        d["CAMBIO_PCT"] = d["CAMBIO_PCT"].round(1)
        st.dataframe(d, hide_index=True, use_container_width=True,
                     column_config={"AGOSTO": st.column_config.NumberColumn(format="%.1f"), "SEPTIEMBRE": st.column_config.NumberColumn(format="%.1f"),
                                    "CAMBIO_PCT": st.column_config.NumberColumn("Cambio %", format="%.1f")})
        st.caption("Todas las variables cambian menos de 5 %: septiembre es comparable con agosto.")
    c1, c2 = st.columns(2)
    c1.markdown("##### Riesgos y mitigación")
    c1.dataframe(pd.DataFrame({"Riesgo": ["Meses atípicos (julio 28.4 %)", "Deriva de datos", "Datos faltantes o raros", "Sobre-contacto al cliente"],
                               "Mitigación": ["Pesos por mes + simulador + alerta de rango", "Reentrenar si una variable clave cambia > 10 %",
                                              "Banderas (sin ingreso, avance negativo, sin historial)", "Tope de llamadas por cliente y lista de exclusión"]}),
                 hide_index=True, use_container_width=True)
    c2.markdown("##### Hoja de ruta")
    c2.dataframe(pd.DataFrame({"Etapa": ["Mes 1", "Mes 2–3", "Mes 4+"],
                               "Qué agrega": ["Piloto con un equipo del call center y grupo de control para medir el lift real",
                                              "Integración con el CRM y carga automática del corte mensual",
                                              "Modelo de aceptación de oferta y oferta personalizada por perfil"]}), hide_index=True, use_container_width=True)

st.markdown('<p style="text-align:center;color:#5d719b;font-size:12px;margin-top:30px">Radar de Demanda · Data League 2026 · Reto 2 · '
            'Las cifras de octubre son estimaciones del modelo (version_codigo_final.csv, MAE privado 0.004711).</p>', unsafe_allow_html=True)
