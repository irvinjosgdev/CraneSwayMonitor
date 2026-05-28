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
from ultralytics import YOLO
from ultralytics.engine.results import Results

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

    # Clases COCO que pueden corresponder a grúa/carga — ajustar según modelo fine-tuned
    # Si el modelo está fine-tuned para 'jib'/'payload', dejar _TARGET_LABELS vacío (usa todas).
    _TARGET_LABELS: frozenset[str] = frozenset({"crane", "jib", "payload", "hook", "load"})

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
        self._class_names: dict[int, str] = self.model.names  # {0: 'person', ...}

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
        Extrae centroides desde el resultado Ultralytics, aplica filtro ROI
        y resuelve colisiones (queda el de mayor confianza por ROI).
        """
        tracking_result = TrackingResult()

        if result.boxes is None or result.boxes.id is None:
            # Sin detecciones o tracker aún no inicializado (primeros frames)
            return tracking_result

        boxes   = result.boxes.xyxy.cpu().numpy()      # (N,4) float32
        ids     = result.boxes.id.cpu().numpy()         # (N,)  float32
        confs   = result.boxes.conf.cpu().numpy()       # (N,)  float32
        classes = result.boxes.cls.cpu().numpy()        # (N,)  float32

        tracking_result.raw_detections = len(boxes)

        # Candidatos por ROI: guardamos el de mayor confianza
        candidates: dict[str, TrackedObject] = {}

        for bbox, track_id, conf, cls_idx in zip(boxes, ids, confs, classes):
            label = self._class_names.get(int(cls_idx), "unknown")

            # Filtro por label (si el modelo es genérico COCO)
            if self._TARGET_LABELS and label not in self._TARGET_LABELS:
                continue

            centroid = _bbox_to_centroid(bbox)

            # Determinar a qué ROI pertenece el centroide
            matched_roi = self._match_roi(centroid)
            if matched_roi is None:
                continue                   # Falso positivo fuera de toda ROI

            obj = TrackedObject(
                track_id=int(track_id),
                label=matched_roi,
                centroid_px=centroid,
                confidence=float(conf),
                bbox_px=bbox.astype(np.float64),
            )

            # Colisión: queda el de mayor confianza dentro de la misma ROI
            if matched_roi not in candidates or conf > candidates[matched_roi].confidence:
                candidates[matched_roi] = obj

        # Asignar al resultado final
        tracking_result.jib     = candidates.get("jib")
        tracking_result.payload = candidates.get("payload")
        tracking_result.valid_detections = len(candidates)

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

        Args:
            frame:     Frame BGR original (no se modifica).
            result:    TrackingResult de track().
            show_bbox: Si True, dibuja también el bounding box.

        Returns:
            Frame anotado (copia).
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
    """
    Calcula el centroide (x, y) desde una bbox (x1, y1, x2, y2).

    Args:
        bbox: Array (4,) con coordenadas xyxy.

    Returns:
        Centroide shape (2,) dtype float64.
    """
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
    """
    Construye un CraneTracker listo para usar cargando las ROIs desde YAML.

    Args:
        model_path:    Ruta a weights YOLOv8.
        rois_yaml:     Path a config/rois.yaml (generado en Fase 1).
        device:        Device de inferencia.
        conf_threshold: Umbral de confianza.
    """
    rois = load_rois(rois_yaml)
    return CraneTracker(
        model_path=model_path,
        rois=rois,
        device=device,
        conf_threshold=conf_threshold,
    )