"""
src/pendulum.py
Fase 3: Motor Físico del Péndulo.
Calcula L, θ, ω y T a partir de los centroides jib/payload en metros.
"""

import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from calibration import HomographyResult, pixels_to_meters

# ---------------------------------------------------------------------------
# Constantes físicas
# ---------------------------------------------------------------------------

G: float = 9.80665          # m/s² — gravedad estándar ISO 80000-3

# ---------------------------------------------------------------------------
# Estructuras de datos
# ---------------------------------------------------------------------------

@dataclass
class PendulumState:
    """Snapshot del estado físico del péndulo en un instante t."""
    length_m: float             # L: longitud del cable (m)
    angle_rad: float            # θ: ángulo respecto a la vertical (rad)
    angle_deg: float            # θ en grados (para logging/UI)
    omega_rad_s: float          # ω: velocidad angular filtrada (rad/s)
    period_s: float             # T: periodo teórico (s)
    jib_m: np.ndarray           # Posición jib en metros, shape (2,)
    payload_m: np.ndarray       # Posición payload en metros, shape (2,)
    dt: float                   # Intervalo de tiempo usado (s)


# ---------------------------------------------------------------------------
# Motor físico
# ---------------------------------------------------------------------------

class PendulumDynamics:
    """
    Calcula la dinámica de péndulo simple a partir de centroides trackeados.

    Estado interno:
        - Historial de ángulos para media móvil (filtro de ruido).
        - Ángulo anterior para derivada numérica de ω.

    Uso típico:
        physics = PendulumDynamics(homography_result, window=5)
        state   = physics.update(jib_px, payload_px, dt)
    """

    def __init__(
        self,
        homography: HomographyResult,
        smoothing_window: int = 5,
        min_length_m: float = 0.10,
    ) -> None:
        """
        Args:
            homography:      HomographyResult de la Fase 1 (contiene H y gravity_vector_px).
            smoothing_window: Tamaño de la ventana de media móvil para θ y ω.
            min_length_m:    Longitud mínima válida del cable (evita división por cero).
        """
        self._H: np.ndarray             = homography.H
        self._gravity_dir: np.ndarray   = _build_gravity_dir(homography.gravity_vector_px)
        self._min_L: float              = min_length_m

        # Estado interno
        self._prev_angle: Optional[float]       = None
        self._angle_buf: deque[float]           = deque(maxlen=smoothing_window)
        self._omega_buf: deque[float]           = deque(maxlen=smoothing_window)

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def update(
        self,
        jib_px: np.ndarray,
        payload_px: np.ndarray,
        dt: float,
    ) -> PendulumState:
        """
        Actualiza el estado físico con nuevas observaciones.

        Args:
            jib_px:     Centroide del brazo en píxeles, shape (2,).
            payload_px: Centroide de la carga en píxeles, shape (2,).
            dt:         Tiempo transcurrido desde el frame anterior (s).

        Returns:
            PendulumState con todos los valores físicos calculados.

        Raises:
            ValueError: Si dt <= 0 o la longitud del cable es < min_length_m.
        """
        if dt <= 0.0:
            raise ValueError(f"dt debe ser positivo, recibido: {dt}")

        # 1. Convertir centroides de píxeles a metros (Fase 1)
        jib_m:     np.ndarray = pixels_to_meters(jib_px,     self._H).ravel()
        payload_m: np.ndarray = pixels_to_meters(payload_px, self._H).ravel()

        # 2. Longitud del cable
        L = _cable_length(jib_m, payload_m)
        if L < self._min_L:
            raise ValueError(
                f"Cable demasiado corto ({L:.4f} m < {self._min_L} m). "
                "Verifica la homografía o las detecciones."
            )

        # 3. Ángulo θ respecto a la vertical
        theta = _swing_angle(jib_m, payload_m, self._gravity_dir)

        # 4. Media móvil de θ
        self._angle_buf.append(theta)
        theta_smooth = float(np.mean(self._angle_buf))

        # 5. Velocidad angular ω = dθ/dt (diferencia finita hacia atrás)
        omega = _angular_velocity(theta_smooth, self._prev_angle, dt)
        self._omega_buf.append(omega)
        omega_smooth = float(np.mean(self._omega_buf))

        # 6. Actualizar estado para el siguiente frame
        self._prev_angle = theta_smooth

        # 7. Periodo teórico
        T = _period(L)

        return PendulumState(
            length_m    = L,
            angle_rad   = theta_smooth,
            angle_deg   = float(np.degrees(theta_smooth)),
            omega_rad_s = omega_smooth,
            period_s    = T,
            jib_m       = jib_m,
            payload_m   = payload_m,
            dt          = dt,
        )

    def update_from_meters(
        self,
        jib_m: np.ndarray,
        payload_m: np.ndarray,
        dt: float,
    ) -> PendulumState:
        """
        Variante de update() cuando los centroides ya están en metros.
        Útil si la conversión se hizo upstream.

        Args:
            jib_m:     Centroide jib en metros, shape (2,).
            payload_m: Centroide payload en metros, shape (2,).
            dt:        Intervalo de tiempo (s).
        """
        # Transformar metros -> píxeles para reutilizar update() limpiamente
        # es ineficiente; en su lugar duplicamos la lógica sin conversión.
        if dt <= 0.0:
            raise ValueError(f"dt debe ser positivo, recibido: {dt}")

        L     = _cable_length(jib_m, payload_m)
        if L < self._min_L:
            raise ValueError(f"Cable demasiado corto ({L:.4f} m).")

        theta = _swing_angle(jib_m, payload_m, self._gravity_dir)

        self._angle_buf.append(theta)
        theta_smooth = float(np.mean(self._angle_buf))

        omega = _angular_velocity(theta_smooth, self._prev_angle, dt)
        self._omega_buf.append(omega)
        omega_smooth = float(np.mean(self._omega_buf))

        self._prev_angle = theta_smooth

        return PendulumState(
            length_m    = L,
            angle_rad   = theta_smooth,
            angle_deg   = float(np.degrees(theta_smooth)),
            omega_rad_s = omega_smooth,
            period_s    = _period(L),
            jib_m       = jib_m.copy(),
            payload_m   = payload_m.copy(),
            dt          = dt,
        )

    def reset(self) -> None:
        """Limpia el estado interno (cambio de clip o reenganche de carga)."""
        self._prev_angle = None
        self._angle_buf.clear()
        self._omega_buf.clear()

    @property
    def is_initialized(self) -> bool:
        """True cuando ya hay al menos un frame procesado (ω calculable)."""
        return self._prev_angle is not None


# ---------------------------------------------------------------------------
# Funciones físicas puras (testeables de forma aislada)
# ---------------------------------------------------------------------------

def _build_gravity_dir(gravity_vector_px: np.ndarray) -> np.ndarray:
    """
    Construye el vector unitario de gravedad en el espacio métrico (2D).

    El vector gravity_vector_px de la Fase 1 ya indica la dirección de caída
    proyectada al plano imagen. En espacio métrico la gravedad es siempre (0, 1)
    (eje Y apuntando hacia abajo), pero usar la proyección real compensa
    cámaras no perfectamente verticales.

    Returns:
        Vector unitario shape (2,).
    """
    norm = np.linalg.norm(gravity_vector_px)
    if norm < 1e-9:
        return np.array([0.0, 1.0])          # Fallback: gravedad pura hacia abajo
    return gravity_vector_px / norm


def _cable_length(jib_m: np.ndarray, payload_m: np.ndarray) -> float:
    """
    Distancia euclidiana entre jib y payload en metros.

    Args:
        jib_m:     Array (2,) en metros.
        payload_m: Array (2,) en metros.

    Returns:
        Longitud L en metros.
    """
    return float(np.linalg.norm(payload_m - jib_m))


def _swing_angle(
    jib_m: np.ndarray,
    payload_m: np.ndarray,
    gravity_dir: np.ndarray,
) -> float:
    """
    Ángulo de balanceo θ entre el cable y la vertical de gravedad.

    Usa arctan2 sobre el producto vectorial y el producto escalar para
    obtener un ángulo con signo: positivo = derecha, negativo = izquierda.

    Args:
        jib_m:       Punto de suspensión en metros, shape (2,).
        payload_m:   Posición de la carga en metros, shape (2,).
        gravity_dir: Vector unitario de gravedad en espacio métrico, shape (2,).

    Returns:
        θ en radianes, rango (-π, π].
    """
    # Vector del cable: de jib hacia payload
    cable_vec = payload_m - jib_m
    norm = np.linalg.norm(cable_vec)
    if norm < 1e-9:
        return 0.0

    cable_unit = cable_vec / norm

    # Producto escalar: cos(θ)
    cos_theta = np.clip(np.dot(cable_unit, gravity_dir), -1.0, 1.0)

    # Producto vectorial 2D (z-component): sin(θ) con signo
    # cross(a, b) = ax*by - ay*bx
    cross = cable_unit[0] * gravity_dir[1] - cable_unit[1] * gravity_dir[0]

    return float(np.arctan2(cross, cos_theta))


def _angular_velocity(
    theta_now: float,
    theta_prev: Optional[float],
    dt: float,
) -> float:
    """
    Derivada numérica de primer orden (diferencia hacia atrás).

    Maneja el wrap-around del ángulo en (-π, π] para evitar saltos
    artificiales de ±2π cuando el péndulo cruza la vertical.

    Args:
        theta_now:  Ángulo actual (rad).
        theta_prev: Ángulo del frame anterior (rad), None en el primer frame.
        dt:         Intervalo de tiempo (s).

    Returns:
        ω en rad/s (0.0 si no hay frame anterior).
    """
    if theta_prev is None:
        return 0.0

    # Wrap-around: diferencia mínima en círculo
    delta = theta_now - theta_prev
    delta = (delta + np.pi) % (2 * np.pi) - np.pi   # Normaliza a (-π, π]

    return float(delta / dt)


def _period(length_m: float) -> float:
    """
    Periodo teórico del péndulo simple: T = 2π √(L/g).

    Args:
        length_m: Longitud del cable en metros.

    Returns:
        T en segundos.
    """
    return float(2.0 * np.pi * np.sqrt(length_m / G))


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def build_pendulum(
    homography: HomographyResult,
    smoothing_window: int = 5,
    min_length_m: float = 0.10,
) -> PendulumDynamics:
    """
    Construye un PendulumDynamics con parámetros explícitos.

    Args:
        homography:      HomographyResult de Fase 1.
        smoothing_window: Ventana de media móvil (frames).
        min_length_m:    Cable mínimo válido en metros.
    """
    return PendulumDynamics(
        homography=homography,
        smoothing_window=smoothing_window,
        min_length_m=min_length_m,
    )