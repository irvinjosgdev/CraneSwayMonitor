"""
src/calibration.py
Fase 1: Calibración Óptica, ROIs y Homografía (Píxeles -> Metros).
Incluye cálculo del vector de gravedad proyectado en el plano imagen.
"""

import cv2
import numpy as np
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Estructuras de datos
# ---------------------------------------------------------------------------

@dataclass
class CameraParams:
    """Parámetros intrínsecos y de distorsión de la cámara."""
    K: np.ndarray                          # Matriz intrínseca 3x3
    dist: np.ndarray                       # Coeficientes de distorsión (k1,k2,p1,p2,k3)
    img_size: tuple[int, int]              # (ancho, alto) en píxeles


@dataclass
class HomographyResult:
    """Resultado de la estimación de homografía."""
    H: np.ndarray                          # Matriz 3x3 píxeles -> metros
    H_inv: np.ndarray                      # Inversa metros -> píxeles
    rms_error: float                       # Error RMS de reproyección (m)
    gravity_vector_px: np.ndarray          # Vector gravedad [0,1,0] proyectado en píxeles


@dataclass
class ROI:
    """Región de interés definida por polígono convexo."""
    name: str                              # 'jib' | 'payload'
    points: np.ndarray                     # Shape (N,2), dtype int32


# ---------------------------------------------------------------------------
# Calibración intrínseca
# ---------------------------------------------------------------------------

def calibrate_camera(
    images_dir: Path,
    board_shape: tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
) -> CameraParams:
    """
    Calibración con tablero de ajedrez. Devuelve K y coeficientes de distorsión.

    Args:
        images_dir:    Directorio con imágenes .jpg/.png del tablero.
        board_shape:   (cols-1, rows-1) esquinas internas.
        square_size_m: Tamaño físico de cada cuadrado en metros.
    """
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

    # Puntos 3D del tablero en su sistema de coordenadas propio
    obj_pts_single = np.zeros((board_shape[0] * board_shape[1], 3), np.float32)
    obj_pts_single[:, :2] = (
        np.mgrid[0:board_shape[0], 0:board_shape[1]].T.reshape(-1, 2) * square_size_m
    )

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    img_size: Optional[tuple[int, int]] = None

    for img_path in sorted(images_dir.glob("*.[jp][pn]g")):
        gray = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2GRAY)
        img_size = (gray.shape[1], gray.shape[0])

        found, corners = cv2.findChessboardCorners(gray, board_shape, None)
        if not found:
            continue

        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(obj_pts_single)
        img_points.append(corners_refined)

    if not obj_points:
        raise RuntimeError(f"No se encontraron tableros válidos en {images_dir}")

    rms, K, dist, _, _ = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None  # type: ignore[arg-type]
    )
    print(f"[Calibración] RMS reproyección: {rms:.4f} px")

    return CameraParams(K=K, dist=dist.ravel(), img_size=img_size)  # type: ignore[arg-type]


def load_camera_params(yaml_path: Path) -> CameraParams:
    """Carga parámetros de cámara desde YAML (evita recalibrar en cada run)."""
    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    return CameraParams(
        K=np.array(data["K"], dtype=np.float64).reshape(3, 3),
        dist=np.array(data["dist"], dtype=np.float64),
        img_size=tuple(data["img_size"]),  # type: ignore[arg-type]
    )


def save_camera_params(params: CameraParams, yaml_path: Path) -> None:
    """Persiste CameraParams a YAML."""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w") as f:
        yaml.dump(
            {
                "K": params.K.tolist(),
                "dist": params.dist.tolist(),
                "img_size": list(params.img_size),
            },
            f,
        )


# ---------------------------------------------------------------------------
# Corrección de distorsión
# ---------------------------------------------------------------------------

def undistort_frame(frame: np.ndarray, params: CameraParams) -> np.ndarray:
    """
    Aplica undistort optimizado reutilizando el mapa de remapeo.
    Devuelve frame corregido (mismo tamaño).
    """
    map1, map2 = cv2.initUndistortRectifyMap(
        params.K,
        params.dist,
        None,
        params.K,
        params.img_size,
        cv2.CV_16SC2,
    )
    return cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# Homografía: Píxeles → Metros
# ---------------------------------------------------------------------------

def compute_homography(
    pixel_points: np.ndarray,
    world_points_m: np.ndarray,
) -> HomographyResult:
    """
    Estima H (píxeles -> metros) a partir de correspondencias coplanares.

    Args:
        pixel_points:   Shape (N,2) puntos en imagen undistorted.
        world_points_m: Shape (N,2) coordenadas físicas reales en metros (plano Z=0).

    Returns:
        HomographyResult con H, H_inv, RMS y vector de gravedad proyectado.
    """
    assert pixel_points.shape == world_points_m.shape, "Dimensiones inconsistentes"
    assert pixel_points.shape[0] >= 4, "Se necesitan mínimo 4 correspondencias"

    H, mask = cv2.findHomography(
        pixel_points.astype(np.float64),
        world_points_m.astype(np.float64),
        cv2.RANSAC,
        ransacReprojThreshold=0.005,   # 5 mm en espacio métrico
    )

    if H is None:
        raise RuntimeError("findHomography no convergió. Verifica los puntos de control.")

    # RMS en espacio métrico
    pts_h = np.hstack([pixel_points, np.ones((len(pixel_points), 1))])
    projected = (H @ pts_h.T).T
    projected /= projected[:, 2:3]
    rms = float(np.sqrt(np.mean((projected[:, :2] - world_points_m) ** 2)))

    # Vector de gravedad: en imagen, gravedad apunta hacia +Y (abajo en píxeles).
    # Lo proyectamos a espacio métrico para saber la dirección real.
    gravity_vector_px = _project_gravity_to_image(H)

    print(f"[Homografía] RMS: {rms*1000:.2f} mm  |  Inliers: {int(mask.sum())}/{len(pixel_points)}")

    return HomographyResult(
        H=H,
        H_inv=np.linalg.inv(H),
        rms_error=rms,
        gravity_vector_px=gravity_vector_px,
    )


def _project_gravity_to_image(H: np.ndarray) -> np.ndarray:
    """
    Proyecta el vector de gravedad (0,1) del espacio métrico al espacio imagen.
    Útil para visualizar la dirección de plomada sobre el frame.

    Returns:
        Vector unitario 2D en coordenadas de píxeles.
    """
    H_inv = np.linalg.inv(H)

    # Dos puntos colineales con gravedad en espacio métrico
    origin_m = np.array([0.0, 0.0, 1.0])
    gravity_m = np.array([0.0, 1.0, 1.0])  # 1 m hacia abajo

    origin_px = H_inv @ origin_m
    gravity_px = H_inv @ gravity_m

    origin_px /= origin_px[2]
    gravity_px /= gravity_px[2]

    vec = gravity_px[:2] - origin_px[:2]
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-9 else np.array([0.0, 1.0])


# ---------------------------------------------------------------------------
# Conversión de coordenadas
# ---------------------------------------------------------------------------

def pixels_to_meters(
    points_px: np.ndarray,
    H: np.ndarray,
) -> np.ndarray:
    """
    Transforma puntos 2D de píxeles a metros usando la homografía.

    Args:
        points_px: Shape (N,2) o (2,).
        H:         Matriz 3x3 píxeles -> metros.

    Returns:
        points_m: Shape (N,2) en metros.
    """
    pts = np.atleast_2d(points_px).astype(np.float64)
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    result = (H @ pts_h.T).T
    result /= result[:, 2:3]
    return result[:, :2]


def meters_to_pixels(
    points_m: np.ndarray,
    H_inv: np.ndarray,
) -> np.ndarray:
    """
    Transforma puntos 2D de metros a píxeles (inversa de pixels_to_meters).

    Args:
        points_m: Shape (N,2) o (2,).
        H_inv:    Inversa de H (metros -> píxeles).

    Returns:
        points_px: Shape (N,2) en píxeles enteros.
    """
    pts = np.atleast_2d(points_m).astype(np.float64)
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    result = (H_inv @ pts_h.T).T
    result /= result[:, 2:3]
    return result[:, :2]


# ---------------------------------------------------------------------------
# ROIs
# ---------------------------------------------------------------------------

def load_rois(yaml_path: Path) -> dict[str, ROI]:
    """
    Carga ROIs desde YAML.

    Formato esperado:
        rois:
          jib:     [[x0,y0],[x1,y1],...]
          payload: [[x0,y0],...]
    """
    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    return {
        name: ROI(name=name, points=np.array(pts, dtype=np.int32))
        for name, pts in data["rois"].items()
    }


def point_in_roi(point_px: np.ndarray, roi: ROI) -> bool:
    """
    Comprueba si un punto está dentro del polígono de la ROI.

    Args:
        point_px: Array (2,) en píxeles.
        roi:      ROI con polígono convexo.
    """
    return cv2.pointPolygonTest(
        roi.points, (float(point_px[0]), float(point_px[1])), measureDist=False
    ) >= 0


def draw_rois(frame: np.ndarray, rois: dict[str, ROI]) -> np.ndarray:
    """Dibuja las ROIs sobre el frame. Retorna copia anotada."""
    out = frame.copy()
    colors = {"jib": (0, 255, 128), "payload": (0, 128, 255)}
    for name, roi in rois.items():
        color = colors.get(name, (200, 200, 200))
        cv2.polylines(out, [roi.points], isClosed=True, color=color, thickness=2)
        centroid = roi.points.mean(axis=0).astype(int)
        cv2.putText(
            out, name.upper(), centroid,
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA
        )
    return out


# ---------------------------------------------------------------------------
# Utilidad: selector interactivo de puntos de control
# ---------------------------------------------------------------------------

def interactive_control_points(
    frame: np.ndarray,
    n_points: int = 4,
    window_name: str = "Selecciona puntos de control (Enter para confirmar)",
) -> np.ndarray:
    """
    Permite al usuario hacer clic en N puntos del frame para definir
    las correspondencias píxeles -> metros.

    Returns:
        points_px: Shape (N,2) dtype float64.
    """
    points: list[tuple[int, int]] = []
    clone = frame.copy()

    def _on_click(event: int, x: int, y: int, flags: int, param: None) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < n_points:
            points.append((x, y))
            cv2.circle(clone, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(
                clone, str(len(points)), (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
            )
            cv2.imshow(window_name, clone)

    cv2.imshow(window_name, clone)
    cv2.setMouseCallback(window_name, _on_click)  # type: ignore[arg-type]

    while len(points) < n_points:
        if cv2.waitKey(1) & 0xFF == 27:   # ESC cancela
            raise InterruptedError("Selección de puntos cancelada por el usuario.")

    cv2.destroyWindow(window_name)
    return np.array(points, dtype=np.float64)