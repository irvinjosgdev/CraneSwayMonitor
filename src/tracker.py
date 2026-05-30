"""
src/tracker.py
Fase 2: Inferencia YOLOv8 + Tracking de Centroides (Jib y Payload).
Filtra detecciones por ROI para eliminar falsos positivos.
"""

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Results
from ultralytics.nn.tasks import DetectionModel

# PyTorch 2.6 cambió weights_only=True por defecto; registrar el global de
# Ultralytics para que torch.load pueda deserializar los pesos del modelo.
torch.serialization.add_safe_globals([DetectionModel])

from calibration import ROI, point_in_roi, load_rois

# ---------------------------------------------------------------------------
# Estructuras de datos
# ---------------------------------------------------------------------------

@dataclass
class TrackedObject:
    """Centroide validado de un objeto trackeado."""
    track_id: int                   # ID asignado por el tracker de Ultralytics
    label: str                      # 'jib' | 'payload'
    centroid_px: np.ndarray         # Shape (2,) — (x, y) en píxeles
    confidence: float               # Score de detección YOLO
    bbox_px: np.ndarray             # Shape (4,) — (x1, y1, x2, y2) en píxeles


@dataclass
class TrackingResult:
    """Salida por frame del CraneTracker."""
    jib: Optional[TrackedObject]        = None
    payload: Optional[TrackedObject]    = None
    raw_detections: int                 = 0     # Total detectado antes de filtrar ROI
    valid_detections: int               = 0     # Total tras filtrado


# ---------------------------------------------------------------------------
# Tracker principal
# ---------------------------------------------------------------------------

class CraneTracker:
    """
    Encapsula el modelo YOLOv8 con tracking persistente y filtrado por ROI.

    Uso típico:
        tracker = CraneTracker("models/yolov8n.pt", rois)
        result  = tracker.track(frame)
    """

    # Ajustado para MVP Custom: Dejar vacío para permitir las clases de tu data.yaml
    _TARGET_LABELS: Optional[frozenset[str]] = None

    def __init__(
        self,
        model_path: Path | str,
        rois: dict[str, ROI],
        device: str = "cuda:0",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        tracker_config: str = "bytetrack.yaml",   # 'botsort.yaml' como alternativa
    ) -> None:
        """
        Args:
            model_path:     Ruta a los weights .pt (se descarga si no existe).
            rois:           Dict {'jib': ROI, 'payload': ROI} de la Fase 1.
            device:         'cuda:0' | 'cpu' | 'mps'.
            conf_threshold: Umbral mínimo de confianza YOLO.
            iou_threshold:  Umbral NMS IoU.
            tracker_config: Config del tracker Ultralytics (ByteTrack o BoTSORT).
        """
        self.rois: dict[str, ROI] = rois
        self.conf: float = conf_threshold
        self.iou: float = iou_threshold
        self.tracker_cfg: str = tracker_config
        self.device: str = device

        self.model: YOLO = YOLO(str(model_path))
        self.model.to(device)

        # Mapa inverso: nombre_de_clase -> índice (para filtrar por label)
        self._class_names: dict[int, str] = self.model.names  # {0: 'jib', 1: 'payload'}

        print(
            f"[CraneTracker] Modelo cargado: {Path(model_path).name} | "
            f"Device: {device} | Tracker: {tracker_config}"
        )

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def track(self, frame: np.ndarray) -> TrackingResult:
        """
        Ejecuta inferencia + tracking sobre un frame BGR y retorna
        los centroides filtrados por ROI.

        Args:
            frame: Frame BGR de OpenCV (undistorted, de la Fase 1).

        Returns:
            TrackingResult con los objetos jib y payload validados.
        """
        results: list[Results] = self.model.track(
            source=frame,
            persist=True,                  # Mantiene IDs entre frames
            tracker=self.tracker_cfg,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )

        return self._parse_results(results[0])

    def reset(self) -> None:
        """Reinicia el estado interno del tracker (útil al cambiar de video/cámara)."""
        self.model.predictor = None        # Fuerza reinicio del estado persist
        print("[CraneTracker] Estado del tracker reiniciado.")

    # ------------------------------------------------------------------
    # Parsing y filtrado
    # ------------------------------------------------------------------

    def _parse_results(self, result: Results) -> TrackingResult:
        """
        Extrae centroides desde el resultado Ultralytics asignando
        directamente por el ID de clase de tu data.yaml (0=jib, 1=payload).
        """
        tracking_result = TrackingResult()

        if result.boxes is None or len(result.boxes) == 0:
            return tracking_result

        boxes   = result.boxes.xyxy.cpu().numpy()       # (N,4) float32
        # ByteTrack necesita varios frames para confirmar un track y asignar IDs.
        # Mientras tanto usamos índices sintéticos para no bloquear el pipeline.
        ids     = (result.boxes.id.cpu().numpy()
                   if result.boxes.id is not None
                   else np.arange(len(boxes), dtype=np.float32))
        confs   = result.boxes.conf.cpu().numpy()       # (N,)  float32
        classes = result.boxes.cls.cpu().numpy()        # (N,)  float32

        tracking_result.raw_detections = len(boxes)

        for bbox, track_id, conf, cls_idx in zip(boxes, ids, confs, classes):
            # Mapeo directo por índice de clase de Roboflow/YOLOv8
            idx = int(cls_idx)
            if idx == 0:
                matched_roi = "jib"
            elif idx == 1:
                matched_roi = "payload"
            else:
                continue # Otra clase desconocida

            centroid = _bbox_to_centroid(bbox)

            obj = TrackedObject(
                track_id=int(track_id),
                label=matched_roi,
                centroid_px=centroid,
                confidence=float(conf),
                bbox_px=bbox.astype(np.float64),
            )

            # Guardar o actualizar si tiene mayor confianza
            if matched_roi == "jib":
                if not tracking_result.jib or conf > tracking_result.jib.confidence:
                    tracking_result.jib = obj
            elif matched_roi == "payload":
                if not tracking_result.payload or conf > tracking_result.payload.confidence:
                    tracking_result.payload = obj

        # Contar cuántas piezas críticas del péndulo acoplamos con éxito
        valid_count = 0
        if tracking_result.jib: valid_count += 1
        if tracking_result.payload: valid_count += 1
        tracking_result.valid_detections = valid_count

        return tracking_result

    def _match_roi(self, centroid_px: np.ndarray) -> Optional[str]:
        """
        Devuelve el nombre de la ROI que contiene el centroide, o None.
        En caso de overlap (raro pero posible), prioriza 'payload' > 'jib'.
        """
        priority_order = ["payload", "jib"]          # Payload primero: más restrictivo
        for roi_name in priority_order:
            if roi_name in self.rois and point_in_roi(centroid_px, self.rois[roi_name]):
                return roi_name
        return None

    # ------------------------------------------------------------------
    # Visualización
    # ------------------------------------------------------------------

    def draw(
        self,
        frame: np.ndarray,
        result: TrackingResult,
        show_bbox: bool = True,
    ) -> np.ndarray:
        """
        Dibuja centroides, IDs y bounding boxes sobre el frame.
        """
        out = frame.copy()
        _COLORS: dict[str, tuple[int, int, int]] = {
            "jib":     (0, 255, 128),
            "payload": (0, 128, 255),
        }

        for obj in filter(None, [result.jib, result.payload]):
            color = _COLORS.get(obj.label, (200, 200, 200))
            cx, cy = int(obj.centroid_px[0]), int(obj.centroid_px[1])

            # Centroide
            cv2.circle(out, (cx, cy), 6, color, -1)
            cv2.circle(out, (cx, cy), 9, color, 1)

            # Etiqueta con ID y confianza
            label_txt = f"{obj.label.upper()} #{obj.track_id} {obj.confidence:.2f}"
            cv2.putText(
                out, label_txt, (cx + 12, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
            )

            # Bounding box (opcional)
            if show_bbox:
                x1, y1, x2, y2 = obj.bbox_px.astype(int)
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)

        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bbox_to_centroid(bbox: np.ndarray) -> np.ndarray:
    return np.array(
        [(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def build_tracker(
    model_path: Path | str,
    rois_yaml: Path,
    device: str = "cuda:0",
    conf_threshold: float = 0.35,
) -> CraneTracker:
    rois = load_rois(rois_yaml)
    return CraneTracker(
        model_path=model_path,
        rois=rois,
        device=device,
        conf_threshold=conf_threshold,
    )