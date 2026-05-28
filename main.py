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
    p.add_argument("--video",       type=Path, required=True,
                   help="Ruta al archivo de video de entrada.")
    p.add_argument("--camera-yaml", type=Path, default=Path("config/camera_params.yaml"),
                   help="Parámetros intrínsecos de cámara (Fase 1).")
    p.add_argument("--rois-yaml",   type=Path, default=Path("config/rois.yaml"),
                   help="Definición de ROIs (Fase 1).")
    p.add_argument("--model",       type=Path, default=Path("models/yolov8n.pt"),
                   help="Weights YOLOv8.")
    p.add_argument("--device",      type=str,  default="cuda:0",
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
    """
    Dibuja el panel de telemetría semitransparente sobre el frame.

    Layout:
        ┌─────────────────────────────┐
        │ [LEVEL]  θ  ω  T  L   FPS  │
        └─────────────────────────────┘

    Args:
        frame: Frame BGR anotado con tracker (se modifica in-place vía overlay).
        state: PendulumState de la Fase 3.
        alert: AlertResult de la Fase 4.
        fps:   FPS procesados en tiempo real.

    Returns:
        Frame con HUD superpuesto.
    """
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

    # --- Cable del péndulo (jib → payload en píxeles) ---
    # Convertimos metros -> píxeles usando H_inv si está disponible; aquí
    # se dibuja directamente desde las posiciones en píxeles del tracker,
    # que se pasan opcionales. (Ver _draw_cable para extensión futura.)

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

    # Homografía: se requiere un HomographyResult previo guardado, o se
    # reconstruye aquí desde el YAML de puntos de control (flujo completo).
    # Para el MVP se asume que config/homography.npz ya existe (guardado en Fase 1).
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
        raise FileNotFoundError(
            f"No se encontró {hom_path}. "
            "Ejecuta primero el script de calibración de Fase 1 para generarlo."
        )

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
    # 3. Abrir fuente de video
    # ------------------------------------------------------------------
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {args.video}")

    fps_src   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[main] Video: {args.video.name}  {width}×{height} @ {fps_src:.1f} fps")

    # Writer de salida (opcional)
    writer: cv2.VideoWriter | None = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.output), fourcc, fps_src, (width, height))
        print(f"[main] Guardando salida en: {args.output}")

    # ------------------------------------------------------------------
    # 4. Bucle principal
    # ------------------------------------------------------------------
    prev_time: float = time.perf_counter()
    frame_idx: int   = 0

    print("[main] Iniciando bucle de procesamiento. Presiona 'q' para salir.")

    while True:
        ok, raw_frame = cap.read()
        if not ok:
            print("[main] Fin del video o error de lectura.")
            break

        # --- dt real (seg) ---
        now      = time.perf_counter()
        dt       = max(now - prev_time, 1e-4)   # Clamp mínimo anti-div-cero
        prev_time = now
        live_fps = 1.0 / dt

        # --- Fase 1: Corrección de distorsión ---
        frame: np.ndarray = undistort_frame(raw_frame, cam_params)

        # --- Fase 2: Tracking ---
        track_result: TrackingResult = tracker.track(frame)

        # Anotar ROIs y detecciones sobre el frame
        frame = tracker.draw(frame, track_result)

        # --- Fase 3 + 4: Física y alertas (solo si hay ambos objetos) ---
        state: PendulumState | None  = None
        alert: AlertResult  | None   = None

        if track_result.jib and track_result.payload:
            try:
                state = physics.update(
                    jib_px     = track_result.jib.centroid_px,
                    payload_px = track_result.payload.centroid_px,
                    dt         = dt,
                )
                alert = alert_sys.evaluate(state)

                # Cable visual
                frame = _draw_cable(
                    frame,
                    track_result.jib.centroid_px,
                    track_result.payload.centroid_px,
                    alert,
                )

                # HUD de telemetría
                frame = _draw_hud(frame, state, alert, live_fps)

                # Log consola en WARNING/CRITICAL
                if alert.level != RiskLevel.SAFE:
                    print(
                        f"[ALERTA][{alert.label}] frame={frame_idx:05d} "
                        f"θ={state.angle_deg:+.2f}° ω={state.omega_rad_s:+.3f} rad/s"
                    )

            except ValueError as e:
                # Cable demasiado corto o dt inválido — frame transitorio
                cv2.putText(frame, f"FÍSICA: {e}", (10, height - 15),
                            _FONT, 0.45, (0, 140, 255), 1, cv2.LINE_AA)
        else:
            # Sin detecciones suficientes: mostrar aviso
            _draw_no_detection_banner(frame, track_result)

        # --- Mostrar y/o guardar ---
        if not args.no_display:
            cv2.imshow("CraneSwayMonitor", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("[main] Salida solicitada por el usuario.")
                break
            if key == ord("r"):
                physics.reset()
                alert_sys.reset()
                print("[main] Estado reiniciado.")

        if writer:
            writer.write(frame)

        frame_idx += 1

    # ------------------------------------------------------------------
    # 5. Limpieza
    # ------------------------------------------------------------------
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[main] Procesados {frame_idx} frames. Fin.")


# ---------------------------------------------------------------------------
# Helpers de visualización
# ---------------------------------------------------------------------------

def _draw_no_detection_banner(frame: np.ndarray, result: TrackingResult) -> None:
    """Aviso cuando falta jib o payload."""
    missing = []
    if not result.jib:
        missing.append("JIB")
    if not result.payload:
        missing.append("PAYLOAD")

    msg = f"Sin deteccion: {', '.join(missing)}"
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 36), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, msg, (10, h - 12),
                _FONT, 0.6, (0, 180, 255), 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run(_parse_args())