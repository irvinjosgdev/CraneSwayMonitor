"""
src/alerts.py
Fase 4: Sistema de Alertas por Inercia Crítica.
Evalúa PendulumState y retorna nivel de riesgo SAFE / WARNING / CRITICAL.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from pendulum import PendulumState

# ---------------------------------------------------------------------------
# Niveles de riesgo
# ---------------------------------------------------------------------------

class RiskLevel(Enum):
    SAFE     = auto()
    WARNING  = auto()
    CRITICAL = auto()

    # Orden natural para comparaciones
    def __lt__(self, other: "RiskLevel") -> bool:
        return self.value < other.value

    def __le__(self, other: "RiskLevel") -> bool:
        return self.value <= other.value


# Colores BGR para overlay OpenCV
RISK_COLOR: dict[RiskLevel, tuple[int, int, int]] = {
    RiskLevel.SAFE:     (0,   220,  80),    # Verde
    RiskLevel.WARNING:  (0,   200, 255),    # Amarillo (BGR)
    RiskLevel.CRITICAL: (0,    40, 255),    # Rojo
}

RISK_LABEL: dict[RiskLevel, str] = {
    RiskLevel.SAFE:     "SAFE",
    RiskLevel.WARNING:  "WARNING",
    RiskLevel.CRITICAL: "CRITICAL",
}


# ---------------------------------------------------------------------------
# Resultado de evaluación
# ---------------------------------------------------------------------------

@dataclass
class AlertResult:
    """Snapshot de la evaluación de alertas para un frame."""
    level: RiskLevel

    # Valores que dispararon la alerta (None si no aplica)
    angle_deg: float
    omega_rad_s: float

    # Flags individuales
    angle_warning:   bool = False
    angle_critical:  bool = False
    omega_warning:   bool = False
    omega_critical:  bool = False

    # Tiempo en el que se evaluó (epoch seconds)
    timestamp: float = field(default_factory=time.time)

    @property
    def color_bgr(self) -> tuple[int, int, int]:
        return RISK_COLOR[self.level]

    @property
    def label(self) -> str:
        return RISK_LABEL[self.level]


# ---------------------------------------------------------------------------
# Sistema de alertas
# ---------------------------------------------------------------------------

@dataclass
class AlertThresholds:
    """
    Umbrales de seguridad configurables.

    Todos los ángulos en grados y velocidades angulares en rad/s.
    """
    angle_warning_deg:   float = 10.0    # θ > este valor → WARNING
    angle_critical_deg:  float = 20.0    # θ > este valor → CRITICAL
    omega_warning_rads:  float = 0.30    # ω > este valor → WARNING
    omega_critical_rads: float = 0.60    # ω > este valor → CRITICAL

    def __post_init__(self) -> None:
        assert self.angle_warning_deg  < self.angle_critical_deg,  "Umbral ángulo incoherente"
        assert self.omega_warning_rads < self.omega_critical_rads, "Umbral ω incoherente"


class SwayAlertSystem:
    """
    Evalúa el PendulumState frame a frame y emite AlertResult.

    Lógica:
        - Cada métrica (ángulo, ω) se evalúa de forma independiente.
        - El nivel final del frame es el máximo entre ambas métricas.
        - Un contador de persistencia evita alertas parpadeantes:
          CRITICAL / WARNING se mantienen N frames tras desaparecer el trigger.

    Uso:
        alerts = SwayAlertSystem(AlertThresholds(angle_critical_deg=15.0))
        result = alerts.evaluate(state)
    """

    def __init__(
        self,
        thresholds: Optional[AlertThresholds] = None,
        persistence_frames: int = 10,
    ) -> None:
        """
        Args:
            thresholds:         Umbrales de seguridad (usa defaults si None).
            persistence_frames: Frames que se mantiene el nivel máximo tras
                                desaparecer el trigger (anti-parpadeo).
        """
        self.th: AlertThresholds = thresholds or AlertThresholds()
        self._persistence: int = persistence_frames

        # Estado interno para persistencia
        self._held_level: RiskLevel   = RiskLevel.SAFE
        self._hold_counter: int       = 0

        # Historial para logging externo
        self.last_result: Optional[AlertResult] = None

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def evaluate(self, state: PendulumState) -> AlertResult:
        """
        Evalúa el estado físico y retorna el nivel de riesgo actual.

        Args:
            state: PendulumState de la Fase 3.

        Returns:
            AlertResult con nivel, flags individuales y color/label listos.
        """
        abs_angle = abs(state.angle_deg)
        abs_omega = abs(state.omega_rad_s)

        # --- Evaluación de ángulo ---
        angle_critical = abs_angle >= self.th.angle_critical_deg
        angle_warning  = abs_angle >= self.th.angle_warning_deg and not angle_critical

        # --- Evaluación de velocidad angular ---
        omega_critical = abs_omega >= self.th.omega_critical_rads
        omega_warning  = abs_omega >= self.th.omega_warning_rads and not omega_critical

        # --- Nivel raw del frame ---
        raw_level = self._compute_level(
            angle_critical, angle_warning,
            omega_critical, omega_warning,
        )

        # --- Persistencia anti-parpadeo ---
        final_level = self._apply_persistence(raw_level)

        result = AlertResult(
            level          = final_level,
            angle_deg      = state.angle_deg,
            omega_rad_s    = state.omega_rad_s,
            angle_warning  = angle_warning,
            angle_critical = angle_critical,
            omega_warning  = omega_warning,
            omega_critical = omega_critical,
        )

        self.last_result = result
        return result

    def reset(self) -> None:
        """Reinicia el estado de persistencia (nuevo clip o parada de operación)."""
        self._held_level  = RiskLevel.SAFE
        self._hold_counter = 0
        self.last_result   = None

    # ------------------------------------------------------------------
    # Internos
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_level(
        angle_crit: bool, angle_warn: bool,
        omega_crit: bool, omega_warn: bool,
    ) -> RiskLevel:
        """Máximo nivel entre todas las métricas evaluadas."""
        if angle_crit or omega_crit:
            return RiskLevel.CRITICAL
        if angle_warn or omega_warn:
            return RiskLevel.WARNING
        return RiskLevel.SAFE

    def _apply_persistence(self, raw: RiskLevel) -> RiskLevel:
        """
        Mantiene el nivel máximo observado durante N frames para evitar
        que las alertas parpadeen ante ruido momentáneo del tracker.
        """
        if raw >= self._held_level:
            # Nuevo nivel igual o mayor: reiniciar contador
            self._held_level  = raw
            self._hold_counter = self._persistence
        else:
            # Nivel bajó: descontar contador
            if self._hold_counter > 0:
                self._hold_counter -= 1
            else:
                self._held_level = raw   # Bajar nivel solo cuando agota el contador

        return self._held_level


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def build_alert_system(
    angle_warning_deg:   float = 10.0,
    angle_critical_deg:  float = 20.0,
    omega_warning_rads:  float = 0.30,
    omega_critical_rads: float = 0.60,
    persistence_frames:  int   = 10,
) -> SwayAlertSystem:
    """Construye SwayAlertSystem desde parámetros planos (ideal para YAML/CLI)."""
    return SwayAlertSystem(
        thresholds=AlertThresholds(
            angle_warning_deg   = angle_warning_deg,
            angle_critical_deg  = angle_critical_deg,
            omega_warning_rads  = omega_warning_rads,
            omega_critical_rads = omega_critical_rads,
        ),
        persistence_frames=persistence_frames,
    )