"""
Detector de fatiga facial usando MediaPipe Face Mesh.

Detecta:
  1. Parpadeos  – usando Eye Aspect Ratio (EAR)
  2. Bostezos   – usando Mouth Aspect Ratio (MAR)
  3. Micro-expresiones – cambios rápidos en cejas y boca
"""

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.landmarks import (
    LEFT_EYE,
    RIGHT_EYE,
    eye_aspect_ratio,
    eyebrow_distance,
    inter_eye_distance,
    landmarks_to_array,
    mouth_aspect_ratio,
)


@dataclass
class DetectorConfig:
    """Umbrales y parámetros configurables del detector."""

    # --- Parpadeo ---
    ear_threshold: float = 0.21          # EAR por debajo = ojo cerrado
    blink_consec_frames: int = 2         # Frames consecutivos para confirmar parpadeo

    # --- Bostezo ---
    mar_threshold: float = 0.55          # MAR por encima = boca muy abierta
    yawn_consec_frames: int = 10         # Frames consecutivos para confirmar bostezo

    # --- Micro-expresiones ---
    micro_expr_window: float = 0.5       # Ventana temporal (segundos) para detectar cambios rápidos
    eyebrow_raise_threshold: float = 0.03  # Cambio relativo en dist. cejas para "sorpresa"
    eyebrow_furrow_threshold: float = -0.02  # Cambio relativo negativo para "ceño fruncido"
    mouth_twitch_threshold: float = 0.04   # Cambio rápido en MAR sin llegar a bostezo

    # --- Fatiga global ---
    blink_rate_window: int = 60          # Segundos para calcular tasa de parpadeo
    high_blink_rate: float = 25.0        # Parpadeos/minuto que indican fatiga
    perclos_threshold: float = 0.15      # % de tiempo con ojos cerrados (PERCLOS)


@dataclass
class DetectionState:
    """Estado interno del detector entre frames."""

    # Parpadeo
    blink_counter: int = 0
    blink_frame_count: int = 0
    total_blinks: int = 0
    eye_closed_frames: int = 0
    total_frames: int = 0

    # Bostezo
    yawn_counter: int = 0
    yawn_frame_count: int = 0
    total_yawns: int = 0

    # Micro-expresiones
    eyebrow_history: deque = field(default_factory=lambda: deque(maxlen=30))
    mar_history: deque = field(default_factory=lambda: deque(maxlen=30))

    # Timestamps de parpadeos para tasa
    blink_timestamps: deque = field(default_factory=lambda: deque(maxlen=200))

    # Resultados del frame actual
    current_ear: float = 0.0
    current_mar: float = 0.0
    current_eyebrow_dist: float = 0.0


@dataclass
class FrameResult:
    """Resultado del análisis de un frame."""

    ear: float
    mar: float
    eyebrow_dist: float

    is_blinking: bool
    blink_detected: bool       # True solo en el frame donde se confirma el parpadeo
    total_blinks: int

    is_yawning: bool
    yawn_detected: bool        # True solo en el frame donde se confirma el bostezo
    total_yawns: int

    micro_expression: str      # "", "sorpresa", "ceño_fruncido", "tic_labial"

    blink_rate: float          # Parpadeos por minuto
    perclos: float             # Porcentaje de tiempo con ojos cerrados
    fatigue_level: str         # "normal", "leve", "moderada", "alta"

    face_detected: bool


class FatigueDetector:
    """Detector de fatiga basado en landmarks faciales de MediaPipe."""

    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()
        self.state = DetectionState()
        self._start_time = time.time()

    def reset(self):
        """Reinicia el estado del detector."""
        self.state = DetectionState()
        self._start_time = time.time()

    def process_landmarks(self, face_landmarks) -> FrameResult:
        """
        Procesa los landmarks de un frame y devuelve el resultado de detección.

        Args:
            face_landmarks: Lista de landmarks de MediaPipe Face Mesh
                            (face_landmarks.landmark de un resultado).

        Returns:
            FrameResult con todas las métricas y detecciones.
        """
        cfg = self.config
        st = self.state
        now = time.time()

        st.total_frames += 1

        # ----- Calcular métricas -----
        left_eye_pts = landmarks_to_array(face_landmarks, LEFT_EYE)
        right_eye_pts = landmarks_to_array(face_landmarks, RIGHT_EYE)

        left_ear = eye_aspect_ratio(left_eye_pts)
        right_ear = eye_aspect_ratio(right_eye_pts)
        ear = (left_ear + right_ear) / 2.0

        mar = mouth_aspect_ratio(face_landmarks)
        brow_dist = eyebrow_distance(face_landmarks)

        # Normalizar distancia de cejas por distancia inter-ocular
        ie_dist = inter_eye_distance(face_landmarks)
        norm_brow = brow_dist / ie_dist if ie_dist > 0 else brow_dist

        st.current_ear = ear
        st.current_mar = mar
        st.current_eyebrow_dist = norm_brow

        # ----- Detección de parpadeo -----
        is_blinking = ear < cfg.ear_threshold
        blink_detected = False

        if is_blinking:
            st.blink_frame_count += 1
            st.eye_closed_frames += 1
        else:
            if st.blink_frame_count >= cfg.blink_consec_frames:
                st.total_blinks += 1
                st.blink_timestamps.append(now)
                blink_detected = True
            st.blink_frame_count = 0

        # ----- Detección de bostezo -----
        is_yawning = mar > cfg.mar_threshold
        yawn_detected = False

        if is_yawning:
            st.yawn_frame_count += 1
        else:
            if st.yawn_frame_count >= cfg.yawn_consec_frames:
                st.total_yawns += 1
                yawn_detected = True
            st.yawn_frame_count = 0

        # ----- Micro-expresiones -----
        st.eyebrow_history.append((now, norm_brow))
        st.mar_history.append((now, mar))

        micro_expression = self._detect_micro_expression(now)

        # ----- Métricas de fatiga -----
        blink_rate = self._calculate_blink_rate(now)
        perclos = st.eye_closed_frames / st.total_frames if st.total_frames > 0 else 0.0
        fatigue_level = self._evaluate_fatigue(blink_rate, perclos, st.total_yawns)

        return FrameResult(
            ear=ear,
            mar=mar,
            eyebrow_dist=norm_brow,
            is_blinking=is_blinking,
            blink_detected=blink_detected,
            total_blinks=st.total_blinks,
            is_yawning=is_yawning,
            yawn_detected=yawn_detected,
            total_yawns=st.total_yawns,
            micro_expression=micro_expression,
            blink_rate=blink_rate,
            perclos=perclos,
            fatigue_level=fatigue_level,
            face_detected=True,
        )

    def _detect_micro_expression(self, now: float) -> str:
        """Detecta micro-expresiones basándose en cambios rápidos."""
        cfg = self.config
        st = self.state
        window = cfg.micro_expr_window

        # Analizar cambio en cejas
        if len(st.eyebrow_history) >= 5:
            recent = [(t, v) for t, v in st.eyebrow_history if now - t < window]
            if len(recent) >= 3:
                values = [v for _, v in recent]
                delta = values[-1] - values[0]

                if delta > cfg.eyebrow_raise_threshold:
                    return "sorpresa"
                if delta < cfg.eyebrow_furrow_threshold:
                    return "ceño_fruncido"

        # Analizar tic labial (cambio rápido en MAR sin ser bostezo)
        if len(st.mar_history) >= 5:
            recent = [(t, v) for t, v in st.mar_history if now - t < window]
            if len(recent) >= 3:
                values = [v for _, v in recent]
                max_mar = max(values)
                if max_mar < cfg.mar_threshold:
                    delta = max(values) - min(values)
                    if delta > cfg.mouth_twitch_threshold:
                        return "tic_labial"

        return ""

    def _calculate_blink_rate(self, now: float) -> float:
        """Calcula la tasa de parpadeo en parpadeos/minuto."""
        window = self.config.blink_rate_window
        cutoff = now - window
        recent = [t for t in self.state.blink_timestamps if t > cutoff]
        elapsed = min(now - self._start_time, window)
        if elapsed <= 0:
            return 0.0
        return (len(recent) / elapsed) * 60.0

    def _evaluate_fatigue(self, blink_rate: float, perclos: float, yawns: int) -> str:
        """Evalúa el nivel de fatiga combinando métricas."""
        score = 0

        # PERCLOS alto = fatiga
        if perclos > self.config.perclos_threshold:
            score += 2
        elif perclos > self.config.perclos_threshold * 0.7:
            score += 1

        # Tasa de parpadeo alta = fatiga
        if blink_rate > self.config.high_blink_rate:
            score += 2
        elif blink_rate > self.config.high_blink_rate * 0.8:
            score += 1

        # Bostezos = fatiga
        if yawns >= 3:
            score += 2
        elif yawns >= 1:
            score += 1

        if score >= 5:
            return "alta"
        if score >= 3:
            return "moderada"
        if score >= 1:
            return "leve"
        return "normal"
