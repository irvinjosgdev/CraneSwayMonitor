"""
main.py
CraneSwayMonitor — Pipeline principal MVP.
Integra Fases 1-4: calibración, tracking YOLOv8, física del péndulo y alertas.
"""

from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

import cv2
import numpy as np

# Añadir src/ al path para imports relativos
sys.path.insert(0, str(Path(__file__).parent / "src"))

from calibration import (
    load_camera_params,
    load_rois,
    compute_homography,
    undistort_frame,
    pixels_to_meters,
    CameraParams,
    HomographyResult,
)
from tracker  import build_tracker,  CraneTracker,      TrackingResult
from pendulum import build_pendulum, PendulumDynamics,   PendulumState
from alerts   import build_alert_system, SwayAlertSystem, AlertResult, RiskLevel, RISK_COLOR

# ---------------------------------------------------------------------------
# Constantes de visualización
# ---------------------------------------------------------------------------

_FONT       = cv2.FONT_HERSHEY_SIMPLEX
_HUD_X      = 18            # Margen izquierdo del HUD (px)
_HUD_Y0     = 36            # Fila inicial del HUD (px)
_HUD_DY     = 28            # Separación entre líneas (px)
_PANEL_ALPHA= 0.45          # Opacidad del panel de fondo del HUD


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CraneSwayMonitor MVP")
    p.add_argument("--video",       type=str, required=True,
                   help="Ruta al archivo de video de entrada o índice de webcam (0, 1).")
    p.add_argument("--camera-yaml", type=Path, default=Path("config/camera_params.yaml"),
                   help="Parámetros intrínsecos de cámara (Fase 1).")
    p.add_argument("--rois-yaml",   type=Path, default=Path("config/rois.yaml"),
                   help="Definición de ROIs (Fase 1).")
    p.add_argument("--model",       type=Path, default=Path("runs/detect/models/crane_yolo_mvp_v2-2/weights/best.pt"),
                   help="Weights YOLOv8.")
    p.add_argument("--device",      type=str,  default="cpu",
                   help="'cuda:0' | 'cpu' | 'mps'.")
    p.add_argument("--conf",        type=float, default=0.35,
                   help="Umbral de confianza YOLO.")
    p.add_argument("--angle-warn",  type=float, default=10.0,
                   help="Ángulo WARNING (grados).")
    p.add_argument("--angle-crit",  type=float, default=20.0,
                   help="Ángulo CRITICAL (grados).")
    p.add_argument("--omega-warn",  type=float, default=0.30,
                   help="ω WARNING (rad/s).")
    p.add_argument("--omega-crit",  type=float, default=0.60,
                   help="ω CRITICAL (rad/s).")
    p.add_argument("--smooth",      type=int,   default=5,
                   help="Ventana de suavizado del péndulo (frames).")
    p.add_argument("--output",      type=Path,  default=None,
                   help="Si se especifica, guarda el video anotado aquí.")
    p.add_argument("--no-display",  action="store_true",
                   help="Desactiva ventana OpenCV (útil en servidores headless).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Overlay / HUD
# ---------------------------------------------------------------------------

def _draw_hud(
    frame: np.ndarray,
    state: PendulumState,
    alert: AlertResult,
    fps: float,
) -> np.ndarray:
    h, w = frame.shape[:2]
    color = alert.color_bgr

    # --- Panel de fondo semitransparente ---
    panel_h = _HUD_Y0 + _HUD_DY * 6 + 10
    overlay  = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, _PANEL_ALPHA, frame, 1 - _PANEL_ALPHA, 0, frame)

    # --- Líneas de telemetría ---
    lines: list[tuple[str, str, tuple[int,int,int]]] = [
        ("ESTADO",  alert.label,                        color),
        ("θ (ang)", f"{state.angle_deg:+.2f} °",        color),
        ("ω (vel)", f"{state.omega_rad_s:+.3f} rad/s",  color),
        ("T (per)", f"{state.period_s:.3f} s",          (200, 200, 200)),
        ("L (cab)", f"{state.length_m:.3f} m",          (200, 200, 200)),
        ("FPS",     f"{fps:.1f}",                       (160, 160, 160)),
    ]

    for i, (key, val, col) in enumerate(lines):
        y = _HUD_Y0 + i * _HUD_DY
        cv2.putText(frame, f"{key}:", (_HUD_X, y),
                    _FONT, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(frame, val, (_HUD_X + 90, y),
                    _FONT, 0.58, col, 2, cv2.LINE_AA)

    # --- Borde lateral de color según nivel ---
    bar_w = 6
    cv2.rectangle(frame, (0, 0), (bar_w, h), color, -1)
    return frame


def _draw_cable(
    frame: np.ndarray,
    jib_px: np.ndarray,
    payload_px: np.ndarray,
    alert: AlertResult,
) -> np.ndarray:
    """Dibuja el cable virtual entre jib y payload con color de alerta."""
    color = alert.color_bgr
    p1 = tuple(jib_px.astype(int))
    p2 = tuple(payload_px.astype(int))

    cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)
    cv2.circle(frame, p1, 7, (255, 255,   0), -1)   # Jib: amarillo
    cv2.circle(frame, p2, 7, color,           -1)   # Payload: color de alerta
    return frame


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    # ------------------------------------------------------------------
    # 1. Cargar parámetros de Fase 1
    # ------------------------------------------------------------------
    print("[main] Cargando parámetros de cámara...")
    cam_params: CameraParams = load_camera_params(args.camera_yaml)
    rois = load_rois(args.rois_yaml)

    hom_path = Path("config/homography.npz")
    if hom_path.exists():
        data = np.load(hom_path)
        from calibration import HomographyResult
        homography = HomographyResult(
            H                 = data["H"],
            H_inv             = data["H_inv"],
            rms_error         = float(data["rms_error"]),
            gravity_vector_px = data["gravity_vector_px"],
        )
        print(f"[main] Homografía cargada desde {hom_path}")
    else:
        raise FileNotFoundError(f"No se encontró {hom_path}. Ejecuta la calibración.")

    # ------------------------------------------------------------------
    # 2. Inicializar módulos (Fases 2, 3, 4)
    # ------------------------------------------------------------------
    print("[main] Inicializando tracker...")
    tracker: CraneTracker = build_tracker(
        model_path    = args.model,
        rois_yaml     = args.rois_yaml,
        device        = args.device,
        conf_threshold= args.conf,
    )

    print("[main] Inicializando motor físico...")
    physics: PendulumDynamics = build_pendulum(
        homography       = homography,
        smoothing_window = args.smooth,
    )

    print("[main] Inicializando sistema de alertas...")
    alert_sys: SwayAlertSystem = build_alert_system(
        angle_warning_deg   = args.angle_warn,
        angle_critical_deg  = args.angle_crit,
        omega_warning_rads  = args.omega_warn,
        omega_critical_rads = args.omega_crit,
    )

    # ------------------------------------------------------------------
    # 3. Abrir fuente de video (Corregido sin CAP_DSHOW para Windows)
    # ------------------------------------------------------------------
    video_str = str(args.video)
    if video_str.isdigit():
        cap = cv2.VideoCapture(int(video_str))
    else:
        cap = cv2.VideoCapture(video_str)

    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente de video: {args.video}")

    fps_src   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[main] Video: {args.video}  {width}×{height} @ {fps_src:.1f} fps")

    writer: cv2.VideoWriter | None = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.output), fourcc, fps_src, (width, height))

    # ------------------------------------------------------------------
    # 4. Bucle principal puro (Detección YOLO)
    # ------------------------------------------------------------------
    prev_time: float = time.perf_counter()
    frame_idx: int   = 0

    print("[main] Iniciando bucle de procesamiento. Presiona 'q' para salir.")
    while True:
        ok, raw_frame = cap.read()
        if not ok:
            break

        dt       = max(time.perf_counter() - prev_time, 1e-4)
        prev_time = time.perf_counter()
        live_fps = 1.0 / dt

        # --- Fase 1: Corrección de distorsión ---
        frame: np.ndarray = undistort_frame(raw_frame, cam_params)

        # --- Fase 2: Tracking real ---
        track_result: TrackingResult = tracker.track(frame)
        frame = tracker.draw(frame, track_result)

        # --- Fase 3 + 4: Péndulo y telemetría ---
        if track_result.jib and track_result.payload:
            try:
                state = physics.update(
                    jib_px     = track_result.jib.centroid_px,
                    payload_px = track_result.payload.centroid_px,
                    dt         = dt,
                )
                alert = alert_sys.evaluate(state)

                frame = _draw_cable(frame, track_result.jib.centroid_px, track_result.payload.centroid_px, alert)
                frame = _draw_hud(frame, state, alert, live_fps)

                if alert.level != RiskLevel.SAFE:
                    print(f"[ALERTA][{alert.label}] θ={state.angle_deg:+.2f}°")

            except ValueError as e:
                cv2.putText(frame, f"FISICA: {e}", (10, height - 15),
                            _FONT, 0.45, (0, 140, 255), 1, cv2.LINE_AA)
        else:
            _draw_no_detection_banner(frame, track_result)

        if not args.no_display:
            cv2.imshow("CraneSwayMonitor", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord("r"):
                physics.reset()
                alert_sys.reset()

        if writer:
            writer.write(frame)
        frame_idx += 1

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


def _draw_no_detection_banner(frame: np.ndarray, result: TrackingResult) -> None:
    missing = []
    if not result.jib: missing.append("JIB")
    if not result.payload: missing.append("PAYLOAD")
    msg = f"Sin deteccion: {', '.join(missing)}"
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 36), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, msg, (10, h - 12), _FONT, 0.6, (0, 180, 255), 2, cv2.LINE_AA)


if __name__ == "__main__":
    run(_parse_args())