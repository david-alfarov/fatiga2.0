"""
Utilidades para cálculo de métricas faciales usando landmarks de MediaPipe.

MediaPipe Face Mesh devuelve 478 puntos faciales. Este módulo define los
índices relevantes para ojos, boca y cejas, y provee funciones para
calcular EAR (Eye Aspect Ratio), MAR (Mouth Aspect Ratio) y distancias
de cejas que se usan como indicadores de parpadeo, bostezo y
micro-expresiones.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Índices de landmarks (MediaPipe Face Mesh 478 puntos)
# ---------------------------------------------------------------------------

# Ojo izquierdo (6 puntos para EAR)
LEFT_EYE = [362, 385, 387, 263, 373, 380]

# Ojo derecho (6 puntos para EAR)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Labios exteriores (verticales y horizontales para MAR)
UPPER_LIP = [13]
LOWER_LIP = [14]
LEFT_MOUTH = [78]
RIGHT_MOUTH = [308]
# Puntos adicionales para MAR más preciso
UPPER_LIP_TOP = [12]
LOWER_LIP_BOTTOM = [15]

# Cejas – puntos internos y externos
LEFT_EYEBROW = [70, 63, 105, 66, 107]
RIGHT_EYEBROW = [336, 296, 334, 293, 300]

# Puntos de referencia para normalización (distancia entre ojos)
LEFT_EYE_INNER = [133]
RIGHT_EYE_INNER = [362]


def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
    """Distancia euclidiana entre dos puntos."""
    return float(np.linalg.norm(p1 - p2))


def landmarks_to_array(face_landmarks, indices: list[int]) -> np.ndarray:
    """Convierte landmarks de MediaPipe a un array numpy para los índices dados."""
    return np.array(
        [[face_landmarks[i].x, face_landmarks[i].y] for i in indices],
        dtype=np.float64,
    )


def eye_aspect_ratio(eye_points: np.ndarray) -> float:
    """
    Calcula el Eye Aspect Ratio (EAR).

    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    Valores bajos indican ojo cerrado (parpadeo).
    Referencia: Soukupová & Čech, 2016.
    """
    v1 = _dist(eye_points[1], eye_points[5])
    v2 = _dist(eye_points[2], eye_points[4])
    h = _dist(eye_points[0], eye_points[3])
    if h == 0:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def mouth_aspect_ratio(face_landmarks) -> float:
    """
    Calcula el Mouth Aspect Ratio (MAR).

    MAR = distancia_vertical_labios / distancia_horizontal_labios

    Valores altos indican boca abierta (bostezo).
    """
    upper = np.array([face_landmarks[13].x, face_landmarks[13].y])
    lower = np.array([face_landmarks[14].x, face_landmarks[14].y])
    left = np.array([face_landmarks[78].x, face_landmarks[78].y])
    right = np.array([face_landmarks[308].x, face_landmarks[308].y])

    upper_top = np.array([face_landmarks[12].x, face_landmarks[12].y])
    lower_bottom = np.array([face_landmarks[15].x, face_landmarks[15].y])

    vertical = (_dist(upper, lower) + _dist(upper_top, lower_bottom)) / 2.0
    horizontal = _dist(left, right)

    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def eyebrow_distance(face_landmarks, side: str = "both") -> float:
    """
    Calcula la distancia promedio entre cejas y ojos.

    Se usa para detectar micro-expresiones: levantar cejas (sorpresa),
    fruncir el ceño (concentración/estrés).
    """
    if side in ("left", "both"):
        left_brow = landmarks_to_array(face_landmarks, LEFT_EYEBROW)
        left_eye = landmarks_to_array(face_landmarks, [159])  # centro ojo izq
        left_dist = np.mean([_dist(left_brow[i], left_eye[0]) for i in range(len(left_brow))])

    if side in ("right", "both"):
        right_brow = landmarks_to_array(face_landmarks, RIGHT_EYEBROW)
        right_eye = landmarks_to_array(face_landmarks, [386])  # centro ojo der
        right_dist = np.mean([_dist(right_brow[i], right_eye[0]) for i in range(len(right_brow))])

    if side == "left":
        return float(left_dist)
    if side == "right":
        return float(right_dist)
    return float((left_dist + right_dist) / 2.0)


def inter_eye_distance(face_landmarks) -> float:
    """Distancia entre las esquinas internas de los ojos (para normalización)."""
    p1 = np.array([face_landmarks[133].x, face_landmarks[133].y])
    p2 = np.array([face_landmarks[362].x, face_landmarks[362].y])
    return _dist(p1, p2)
