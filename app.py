"""
app.py — CraneSwayMonitor · Dashboard Streamlit  (Liquid Glass Edition)
Uso: streamlit run app.py
"""
from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
import sys

import torch

_torch_load_orig = torch.load
def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load_orig(*args, **kwargs)
torch.load = _torch_load_compat

import cv2
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from calibration import load_camera_params, undistort_frame, HomographyResult
from tracker import build_tracker
from pendulum import build_pendulum
from alerts import build_alert_system, RiskLevel

# ─────────────────────────────────────────────────────────────────────────────
# PÁGINA
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="CraneSwayMonitor", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
:root{--c-safe:#00e676;--c-warn:#ffaa00;--c-crit:#ff4b4b;--c-neutral:rgba(255,255,255,0.82);--glass-bg:rgba(17,25,40,0.65);--glass-bd:rgba(255,255,255,0.125);--glass-sh:0 8px 32px 0 rgba(0,0,0,0.37);--blur:blur(12px) saturate(180%)}
*,*::before,*::after{font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif!important}
.stApp{background:radial-gradient(ellipse at 15% 60%,rgba(37,64,115,.25) 0%,transparent 55%),radial-gradient(ellipse at 85% 15%,rgba(20,40,80,.20) 0%,transparent 55%),linear-gradient(170deg,#020817 0%,#050d1a 100%);min-height:100vh;color:#e2e8f0}
div[data-testid="stSidebar"]{background:rgba(8,14,28,.82)!important;backdrop-filter:blur(24px) saturate(160%)!important;-webkit-backdrop-filter:blur(24px) saturate(160%)!important;border-right:1px solid rgba(255,255,255,.06)!important}
section[data-testid="stSidebar"]>div{padding:1.2rem 1rem!important}
div[data-testid="stSidebar"] label{color:rgba(255,255,255,.45)!important;font-size:.70rem!important;font-weight:500!important}
div[data-testid="stSidebar"] .stTextInput>div>div>input{background:rgba(255,255,255,.04)!important;border:1px solid rgba(255,255,255,.09)!important;border-radius:8px!important;color:#e2e8f0!important;font-size:.78rem!important}
div[data-testid="stSidebar"] .stCaption p{color:rgba(255,255,255,.18)!important;font-size:.62rem!important}
div[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.06)!important}
.block-container{padding-top:1.2rem!important;max-width:100%!important}
.main-header{text-align:center;padding:.6rem 0 1rem;border-bottom:1px solid rgba(255,255,255,.06);margin-bottom:1rem}
.main-header .brand{font-size:1.45rem;font-weight:900;letter-spacing:-.03em;color:#fff;line-height:1}
.main-header .sub{font-size:.62rem;font-weight:500;letter-spacing:.22em;color:rgba(255,255,255,.28);text-transform:uppercase;margin-top:.35rem}
.sec-title{display:flex;align-items:center;gap:.45rem;font-size:.62rem;font-weight:600;letter-spacing:.16em;text-transform:uppercase;color:rgba(255,255,255,.35);padding:.55rem 0 .45rem;border-bottom:1px solid rgba(255,255,255,.06);margin-bottom:.55rem}
.sec-title svg{opacity:.5;flex-shrink:0}
.met-grid{display:grid;grid-template-columns:1fr 1fr;gap:.45rem}
.met-cell{background:var(--glass-bg);backdrop-filter:var(--blur);-webkit-backdrop-filter:var(--blur);border:1px solid var(--glass-bd);border-radius:12px;box-shadow:var(--glass-sh);padding:.85rem .55rem .75rem;text-align:center}
.met-label{font-size:.56rem;font-weight:600;color:rgba(255,255,255,.35);text-transform:uppercase;letter-spacing:.1em;margin-bottom:.4rem}
.met-val{font-size:1.80rem;font-weight:800;line-height:1;letter-spacing:-.02em}
.c-safe{color:var(--c-safe)}.c-warn{color:var(--c-warn)}.c-crit{color:var(--c-crit);animation:pulse-val 1.2s ease-in-out infinite}.c-neutral{color:var(--c-neutral)}
@keyframes pulse-val{0%,100%{opacity:1}50%{opacity:.5}}
.banner{border-radius:12px;padding:1.05rem 1rem;text-align:center;backdrop-filter:var(--blur);-webkit-backdrop-filter:var(--blur);border:1px solid rgba(255,255,255,.125);box-shadow:var(--glass-sh)}
.banner-dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:.35rem;vertical-align:middle}
.banner-title{font-size:.95rem;font-weight:800;letter-spacing:.08em;text-transform:uppercase}
.banner-sub{font-size:.72rem;font-weight:400;opacity:.7;margin-top:.25rem}
.b-safe{background:rgba(0,230,118,.09);border-color:rgba(0,230,118,.30);color:var(--c-safe)}
.b-safe .banner-dot{background:var(--c-safe);box-shadow:0 0 6px var(--c-safe)}
.b-warn{background:rgba(255,170,0,.09);border-color:rgba(255,170,0,.30);color:var(--c-warn)}
.b-warn .banner-dot{background:var(--c-warn);box-shadow:0 0 6px var(--c-warn)}
.b-crit{background:rgba(255,75,75,.12);border-color:rgba(255,75,75,.45);color:var(--c-crit);animation:pulse-crit-glow 1.2s ease-in-out infinite}
.b-crit .banner-dot{background:var(--c-crit);animation:pulse-crit-dot 1.2s ease-in-out infinite}
.b-none{background:rgba(148,163,184,.06);border-color:rgba(148,163,184,.15);color:rgba(148,163,184,.55)}
.b-none .banner-dot{background:rgba(148,163,184,.4)}
@keyframes pulse-crit-glow{0%,100%{box-shadow:var(--glass-sh)}50%{box-shadow:var(--glass-sh),0 0 24px 4px rgba(255,75,75,.18)}}
@keyframes pulse-crit-dot{0%,100%{box-shadow:0 0 4px var(--c-crit)}50%{box-shadow:0 0 12px var(--c-crit)}}
.status-live{display:flex;align-items:center;justify-content:center;gap:.38rem;font-size:.68rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:var(--c-safe);margin:.45rem 0}
.status-pulse{width:6px;height:6px;border-radius:50%;background:var(--c-safe);animation:live-pulse 1.5s ease-in-out infinite}
@keyframes live-pulse{0%,100%{box-shadow:0 0 0 0 rgba(0,230,118,.5)}50%{box-shadow:0 0 0 5px rgba(0,230,118,0)}}
.sidebar-brand{font-size:.68rem;font-weight:700;letter-spacing:.18em;text-transform:uppercase;color:rgba(255,255,255,.28);margin-bottom:1rem;display:flex;align-items:center;gap:.4rem}
div[data-testid="stDataFrame"]>div{background:rgba(17,25,40,.60)!important;border-radius:10px!important;border:1px solid rgba(255,255,255,.08)!important;overflow:hidden}
#MainMenu,footer,header{visibility:hidden}
</style>
""", unsafe_allow_html=True)

_MODELO_DEFAULT = "runs/detect/models/crane_yolo_mvp_v2-2/weights/best.pt"

# ─────────────────────────────────────────────────────────────────────────────
# ESTADO COMPARTIDO
# ─────────────────────────────────────────────────────────────────────────────
class Estado:
    def __init__(self) -> None:
        self.lock          = threading.Lock()
        self.frame_rgb     : np.ndarray | None = None
        self.frame_id      : int       = 0
        self.angle_deg     : float     = 0.0
        self.omega_rad_s   : float     = 0.0
        self.length_m      : float     = 0.0
        self.fps           : float     = 0.0
        self.nivel         : RiskLevel = RiskLevel.SAFE
        self.hay_deteccion : bool      = False
        self.historial     : deque     = deque(maxlen=900)
        self.eventos       : list      = []
        self.activo        : bool      = False
        self.error         : str       = ""
        self.t0            : float     = 0.0

# ─────────────────────────────────────────────────────────────────────────────
# HILO DE PROCESAMIENTO
# ─────────────────────────────────────────────────────────────────────────────
def _hilo(estado: Estado, fuente, modelo: str, conf: float,
          aw: float, ac: float, ow: float, oc: float) -> None:
    try:
        cam  = load_camera_params(Path("config/camera_params.yaml"))
        data = np.load("config/homography.npz")
        hom  = HomographyResult(H=data["H"],H_inv=data["H_inv"],rms_error=float(data["rms_error"]),gravity_vector_px=data["gravity_vector_px"])
        trk  = build_tracker(Path(modelo), Path("config/rois.yaml"), "cpu", conf)
        phys = build_pendulum(homography=hom, smoothing_window=5)
        alrt = build_alert_system(angle_warning_deg=aw, angle_critical_deg=ac,
                                  omega_warning_rads=ow, omega_critical_rads=oc)
        cap = cv2.VideoCapture(fuente)
        if not cap.isOpened():
            with estado.lock: estado.error = f"No se pudo abrir la fuente: {fuente}"
            estado.activo = False; return

        prev = time.perf_counter(); estado.t0 = prev
        while estado.activo:
            ok, raw = cap.read()
            if not ok: break
            now = time.perf_counter(); dt = max(now - prev, 1e-4); prev = now
            t_r = now - estado.t0
            frame  = undistort_frame(raw, cam)
            result = trk.track(frame)
            frame  = trk.draw(frame, result)
            ang = om = lon = 0.0; niv = RiskLevel.SAFE
            det = bool(result.jib and result.payload)
            if det:
                try:
                    ps  = phys.update(result.jib.centroid_px, result.payload.centroid_px, dt)
                    alr = alrt.evaluate(ps)
                    ang, om, lon = ps.angle_deg, ps.omega_rad_s, ps.length_m; niv = alr.level
                    p1 = tuple(result.jib.centroid_px.astype(int))
                    p2 = tuple(result.payload.centroid_px.astype(int))
                    cv2.line(frame, p1, p2, alr.color_bgr, 2, cv2.LINE_AA)
                    cv2.circle(frame, p1, 7, (255,255,0), -1)
                    cv2.circle(frame, p2, 7, alr.color_bgr, -1)
                except ValueError: det = False
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            with estado.lock:
                estado.frame_rgb = frame_rgb; estado.frame_id += 1
                estado.angle_deg = ang; estado.omega_rad_s = om; estado.length_m = lon
                estado.fps = 1.0/dt; estado.nivel = niv; estado.hay_deteccion = det
                if det:
                    estado.historial.append((t_r, ang))
                    if niv != RiskLevel.SAFE:
                        estado.eventos.insert(0,{"Hora":datetime.now().strftime("%H:%M:%S"),"Tipo":niv.name,"Detalles":f"θ={ang:+.2f}°  ω={om:.3f} rad/s"})
                        if len(estado.eventos) > 200: estado.eventos.pop()
        cap.release()
    except Exception as exc:
        with estado.lock: estado.error = str(exc)
    finally: estado.activo = False

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
_ICO_CAM  = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>'
_ICO_WAVE = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
_ICO_GRID = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>'
_ICO_SHLD = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
_ICO_LIST = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/></svg>'
_ICO_GEAR = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>'

def _sec(i,t): return f'<div class="sec-title">{i} {t}</div>'
def _css_n(n): return {RiskLevel.SAFE:"c-safe",RiskLevel.WARNING:"c-warn",RiskLevel.CRITICAL:"c-crit"}[n]
def _met(l,v,c): return f'<div class="met-cell"><div class="met-label">{l}</div><div class="met-val {c}">{v}</div></div>'

def _banner(niv, det):
    if not det: return '<div class="banner b-none"><span class="banner-dot"></span><div class="banner-title">SIN SEÑAL</div><div class="banner-sub">Esperando deteccion de objetos</div></div>'
    cfg={RiskLevel.SAFE:("b-safe","SEGURO","Riesgo de oscilacion bajo"),RiskLevel.WARNING:("b-warn","ADVERTENCIA","Oscilacion elevada — Precaucion"),RiskLevel.CRITICAL:("b-crit","CRITICO","Detener operacion de inmediato")}
    c,t,s=cfg[niv]; return f'<div class="banner {c}"><span class="banner-dot"></span><div class="banner-title">{t}</div><div class="banner-sub">{s}</div></div>'

def _build_fig(hist, aw, ac):
    fig = go.Figure()
    if hist:
        fig.add_trace(go.Scatter(x=[h[0] for h in hist],y=[h[1] for h in hist],mode="lines",line=dict(color="rgba(96,165,250,.9)",width=2),fill="tozeroy",fillcolor="rgba(96,165,250,.05)",name="θ (grados)",hovertemplate="t=%{x:.1f}s  θ=%{y:.2f}°<extra></extra>"))
    for y_v,col,nom in [(aw,"rgba(255,170,0,.7)",f"Advertencia +{aw}°"),(-aw,"rgba(255,170,0,.7)",f"Advertencia -{aw}°"),(ac,"rgba(255,75,75,.7)",f"Critico +{ac}°"),(-ac,"rgba(255,75,75,.7)",f"Critico -{ac}°")]:
        fig.add_hline(y=y_v,line_dash="dash",line_color=col,line_width=1.2,annotation_text=nom,annotation_position="right",annotation_font_size=9,annotation_font_color=col)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(family="Inter,sans-serif",color="rgba(255,255,255,.5)"),margin=dict(l=0,r=85,t=8,b=28),xaxis=dict(title=dict(text="Tiempo (segundos)",font_size=10),gridcolor="rgba(255,255,255,.05)",color="rgba(255,255,255,.35)",showgrid=True,zeroline=False),yaxis=dict(title=dict(text="Angulo (grados)",font_size=10),range=[-ac*1.5,ac*1.5],gridcolor="rgba(255,255,255,.05)",color="rgba(255,255,255,.35)",zeroline=True,zerolinecolor="rgba(255,255,255,.12)"),legend=dict(bgcolor="rgba(0,0,0,0)",bordercolor="rgba(255,255,255,.08)",font_size=10),height=230)
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# SESIÓN
# ─────────────────────────────────────────────────────────────────────────────
if "estado" not in st.session_state:
    st.session_state.estado    = Estado()
    st.session_state.corriendo = False

estado: Estado = st.session_state.estado

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f'<div class="sidebar-brand">{_ICO_GEAR} Configuracion</div>',unsafe_allow_html=True)
    fuente_raw = st.text_input("Fuente de video","0",disabled=st.session_state.corriendo)
    modelo_p   = st.text_input("Modelo (.pt)",_MODELO_DEFAULT,disabled=st.session_state.corriendo)
    conf_v     = st.slider("Confianza minima",0.10,0.90,0.30,0.05,disabled=st.session_state.corriendo)
    st.markdown("---")
    st.markdown('<p style="font-size:.62rem;font-weight:600;letter-spacing:.14em;text-transform:uppercase;color:rgba(255,255,255,.28);margin:.2rem 0 .6rem">Umbrales de alerta</p>',unsafe_allow_html=True)
    ca,cb = st.columns(2)
    with ca:
        aw_v = st.number_input("Advert. θ (°)",1.0,30.0,10.0,1.0,disabled=st.session_state.corriendo)
        ow_v = st.number_input("Advert. ω",0.01,2.0,0.30,0.05,disabled=st.session_state.corriendo)
    with cb:
        ac_v = st.number_input("Critico θ (°)",5.0,60.0,20.0,1.0,disabled=st.session_state.corriendo)
        oc_v = st.number_input("Critico ω",0.01,5.0,0.60,0.05,disabled=st.session_state.corriendo)
    st.markdown("---")
    if not st.session_state.corriendo:
        if st.button("Iniciar monitoreo",type="primary",use_container_width=True):
            fuente_v = int(fuente_raw.strip()) if fuente_raw.strip().isdigit() else fuente_raw.strip()
            nuevo = Estado(); nuevo.activo = True
            st.session_state.estado = nuevo; st.session_state.corriendo = True
            threading.Thread(target=_hilo,args=(nuevo,fuente_v,modelo_p,conf_v,aw_v,ac_v,ow_v,oc_v),daemon=True).start()
            st.rerun()
    else:
        if st.button("Detener",use_container_width=True):
            estado.activo = False; st.session_state.corriendo = False
        st.markdown('<div class="status-live"><span class="status-pulse"></span>EN VIVO</div>',unsafe_allow_html=True)
    st.markdown("---")
    st.caption("CraneSwayMonitor  ·  MVP V2  ·  2026")

# ─────────────────────────────────────────────────────────────────────────────
# ENCABEZADO
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header"><div class="brand">CRANE SWAY MONITOR</div><div class="sub">Sistema de Monitoreo de Oscilacion Industrial</div></div>',unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
col_izq, col_der = st.columns([5, 3], gap="medium")

with col_izq:
    st.markdown(_sec(_ICO_CAM,  "Panel de monitoreo en vivo"), unsafe_allow_html=True)
    ph_video   = st.empty()
    st.markdown(_sec(_ICO_WAVE, "Angulo de oscilacion historico  (θ)"), unsafe_allow_html=True)
    ph_grafico = st.empty()

with col_der:
    st.markdown(_sec(_ICO_GRID, "Telemetria critica  —  MVP V2"), unsafe_allow_html=True)
    ph_metricas = st.empty()
    st.markdown(_sec(_ICO_SHLD, "Evaluacion de riesgo"), unsafe_allow_html=True)
    ph_riesgo   = st.empty()
    st.markdown(_sec(_ICO_LIST, "Historial de eventos"), unsafe_allow_html=True)
    ph_log      = st.empty()

# ─────────────────────────────────────────────────────────────────────────────
# ESTADO INICIAL
# ─────────────────────────────────────────────────────────────────────────────
ph_video.info("Configura los parametros en el panel lateral y presiona Iniciar monitoreo.")
if not st.session_state.corriendo:
    ph_grafico.plotly_chart(_build_fig([], aw_v, ac_v), key="chart_main")
ph_metricas.markdown('<div class="met-grid">'+_met("Angulo (θ)","—","c-neutral")+_met("Vel. angular (ω)","—","c-neutral")+_met("Longitud (L)","—","c-neutral")+_met("FPS","—","c-neutral")+'</div>',unsafe_allow_html=True)
ph_riesgo.markdown(_banner(RiskLevel.SAFE, False), unsafe_allow_html=True)
ph_log.caption("Sin eventos registrados.")

# ─────────────────────────────────────────────────────────────────────────────
# BUCLE — while loop para máxima tasa de refresco
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.corriendo:
    estado = st.session_state.estado
    last_id = -1; err = ""; tick = 0; chart_n = 0

    while estado.activo:
        with estado.lock:
            fid  = estado.frame_id
            frm  = estado.frame_rgb.copy() if (fid != last_id and estado.frame_rgb is not None) else None
            ang  = estado.angle_deg; om = estado.omega_rad_s; lon = estado.length_m
            fps  = estado.fps; niv = estado.nivel; det = estado.hay_deteccion
            err  = estado.error
            hist    = list(estado.historial)    if tick % 20 == 0 else None
            eventos = list(estado.eventos[:40]) if tick % 40 == 0 else None

        # Video — numpy RGB, use_container_width es el parámetro correcto para st.image
        if frm is not None:
            last_id = fid
            ph_video.image(frm, channels="RGB", use_container_width=True)

        # Métricas y riesgo — cada 3 ticks
        if tick % 3 == 0:
            cls = _css_n(niv) if det else "c-neutral"
            ph_metricas.markdown('<div class="met-grid">'+_met("Angulo de oscilacion (θ)",f"{ang:+.2f}°" if det else "—",cls)+_met("Velocidad angular (ω)",f"{om:.3f} rad/s" if det else "—",cls)+_met("Longitud del pendulo (L)",f"{lon:.3f} m" if det else "—","c-neutral")+_met("FPS en vivo",f"{fps:.1f}" if fps else "—","c-neutral")+'</div>',unsafe_allow_html=True)
            ph_riesgo.markdown(_banner(niv, det), unsafe_allow_html=True)

        # Gráfico — cada 20 ticks
        if hist is not None:
            ph_grafico.plotly_chart(_build_fig(hist, aw_v, ac_v), key=f"chart_{chart_n}")
            chart_n += 1

        # Log — cada 40 ticks
        if eventos is not None:
            if eventos: ph_log.dataframe(pd.DataFrame(eventos,columns=["Hora","Tipo","Detalles"]),use_container_width=True,hide_index=True)
            else: ph_log.caption("Sin eventos registrados.")

        if err: break
        tick += 1
        time.sleep(0.01)

    st.session_state.corriendo = False
    if err: st.error(f"Error en el pipeline: {err}")
    else: st.warning("El monitoreo se detuvo. Revisa la fuente de video.")
    st.rerun()
