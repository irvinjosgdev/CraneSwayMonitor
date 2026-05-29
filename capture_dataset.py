"""
capture_dataset.py
Captura frames desde la webcam para construir un nuevo dataset de entrenamiento.

Uso:
    python capture_dataset.py --output datasets/webcam_raw --frames 300

Controles en ventana:
    ESPACIO  — guardar el frame actual
    A        — modo auto: guarda un frame cada N segundos (ver --interval)
    Q / ESC  — salir
"""

import argparse
import time
from pathlib import Path

import cv2


def run(output_dir: Path, target_frames: int, interval: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la webcam.")

    saved = 0
    auto_mode = False
    last_auto = 0.0
    font = cv2.FONT_HERSHEY_SIMPLEX

    print(f"[capture] Guardando en: {output_dir}")
    print(f"[capture] Objetivo: {target_frames} frames")
    print("[capture] ESPACIO=guardar  A=auto  Q/ESC=salir")

    while saved < target_frames:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.perf_counter()

        if auto_mode and (now - last_auto) >= interval:
            path = output_dir / f"frame_{saved:04d}.jpg"
            cv2.imwrite(str(path), frame)
            saved += 1
            last_auto = now
            print(f"[auto] {saved}/{target_frames} — {path.name}")

        # HUD
        display = frame.copy()
        mode_txt = f"AUTO ({interval}s)" if auto_mode else "MANUAL"
        cv2.putText(display, f"Guardados: {saved}/{target_frames}", (10, 28),
                    font, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(display, f"Modo: {mode_txt}", (10, 56),
                    font, 0.6, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(display, "ESPACIO=guardar  A=auto  Q=salir", (10, 84),
                    font, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

        cv2.imshow("CraneDatasetCapture", display)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == ord(" "):
            path = output_dir / f"frame_{saved:04d}.jpg"
            cv2.imwrite(str(path), frame)
            saved += 1
            print(f"[manual] {saved}/{target_frames} — {path.name}")
        elif key in (ord("a"), ord("A")):
            auto_mode = not auto_mode
            last_auto = time.perf_counter()
            print(f"[capture] Modo auto: {'ON' if auto_mode else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[capture] Listo. {saved} frames guardados en {output_dir}")
    print("[capture] Siguiente paso: sube esas imágenes a Roboflow, anótalas y exporta en formato YOLOv8.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output",   type=Path,  default=Path("datasets/webcam_raw"),
                   help="Directorio donde guardar los frames.")
    p.add_argument("--frames",   type=int,   default=300,
                   help="Número de frames objetivo.")
    p.add_argument("--interval", type=float, default=0.5,
                   help="Segundos entre capturas en modo auto.")
    args = p.parse_args()
    run(args.output, args.frames, args.interval)
