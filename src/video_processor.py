"""
Procesador de video que aplica el detector de fatiga frame a frame.

Soporta archivos de video y cámara en tiempo real.
Genera video anotado de salida y un resumen en consola.
"""

import cv2
import mediapipe as mp
import numpy as np

from src.detector import DetectorConfig, FatigueDetector, FrameResult


# Colores BGR
GREEN = (0, 200, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)
ORANGE = (0, 140, 255)

FATIGUE_COLORS = {
    "normal": GREEN,
    "leve": YELLOW,
    "moderada": ORANGE,
    "alta": RED,
}


class VideoProcessor:
    """Procesa un video aplicando detección de fatiga en cada frame."""

    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()
        self.detector = FatigueDetector(self.config)

        # MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process_video(
        self,
        input_path: str | int,
        output_path: str | None = None,
        show_preview: bool = False,
    ) -> dict:
        """
        Procesa un video completo y devuelve estadísticas.

        Args:
            input_path: Ruta al archivo de video, o 0 para cámara web.
            output_path: Ruta de salida para el video anotado (opcional).
            show_preview: Mostrar ventana de preview en tiempo real.

        Returns:
            Diccionario con estadísticas del análisis.
        """
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"No se pudo abrir el video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        self.detector.reset()
        frame_num = 0
        events: list[dict] = []
        last_result: FrameResult | None = None

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_num += 1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb)

                if results.multi_face_landmarks:
                    face_lm = results.multi_face_landmarks[0].landmark
                    result = self.detector.process_landmarks(face_lm)
                    last_result = result

                    # Registrar eventos
                    timestamp = frame_num / fps
                    if result.blink_detected:
                        events.append({
                            "tipo": "parpadeo",
                            "frame": frame_num,
                            "tiempo": round(timestamp, 2),
                        })
                    if result.yawn_detected:
                        events.append({
                            "tipo": "bostezo",
                            "frame": frame_num,
                            "tiempo": round(timestamp, 2),
                        })
                    if result.micro_expression:
                        events.append({
                            "tipo": f"micro_expresion:{result.micro_expression}",
                            "frame": frame_num,
                            "tiempo": round(timestamp, 2),
                        })

                    # Anotar frame
                    self._draw_overlay(frame, result, frame_num, fps)
                else:
                    # Sin rostro detectado
                    cv2.putText(
                        frame,
                        "Sin rostro detectado",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        RED,
                        2,
                    )

                if writer:
                    writer.write(frame)

                if show_preview:
                    cv2.imshow("Detector de Fatiga", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                # Progreso
                if total_frames > 0 and frame_num % int(max(fps, 1)) == 0:
                    pct = (frame_num / total_frames) * 100
                    print(f"\r  Procesando: {pct:.1f}% ({frame_num}/{total_frames})", end="", flush=True)

        finally:
            cap.release()
            if writer:
                writer.release()
            if show_preview:
                cv2.destroyAllWindows()

        print()  # Nueva línea después del progreso

        # Estadísticas finales
        stats = {
            "frames_totales": frame_num,
            "duracion_segundos": round(frame_num / fps, 2),
            "total_parpadeos": self.detector.state.total_blinks,
            "total_bostezos": self.detector.state.total_yawns,
            "tasa_parpadeo_final": round(last_result.blink_rate, 1) if last_result else 0,
            "perclos_final": round(last_result.perclos, 4) if last_result else 0,
            "nivel_fatiga_final": last_result.fatigue_level if last_result else "N/A",
            "eventos": events,
            "micro_expresiones": {
                "sorpresa": sum(1 for e in events if "sorpresa" in e["tipo"]),
                "ceño_fruncido": sum(1 for e in events if "ceño_fruncido" in e["tipo"]),
                "tic_labial": sum(1 for e in events if "tic_labial" in e["tipo"]),
            },
        }

        return stats

    def _draw_overlay(self, frame: np.ndarray, result: FrameResult, frame_num: int, fps: float):
        """Dibuja la información de detección sobre el frame."""
        h, w = frame.shape[:2]

        # Fondo semitransparente para texto
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 5), (340, 210), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        y = 28
        line_h = 25

        # Tiempo
        timestamp = frame_num / fps
        cv2.putText(frame, f"Tiempo: {timestamp:.1f}s", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        y += line_h

        # EAR
        ear_color = RED if result.is_blinking else GREEN
        cv2.putText(frame, f"EAR: {result.ear:.3f}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ear_color, 1)
        y += line_h

        # MAR
        mar_color = RED if result.is_yawning else GREEN
        cv2.putText(frame, f"MAR: {result.mar:.3f}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mar_color, 1)
        y += line_h

        # Contadores
        cv2.putText(frame, f"Parpadeos: {result.total_blinks}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        y += line_h

        cv2.putText(frame, f"Bostezos: {result.total_yawns}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        y += line_h

        # Tasa de parpadeo
        cv2.putText(frame, f"Parpadeos/min: {result.blink_rate:.1f}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        y += line_h

        # PERCLOS
        cv2.putText(frame, f"PERCLOS: {result.perclos:.2%}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        y += line_h

        # Nivel de fatiga
        fatigue_color = FATIGUE_COLORS.get(result.fatigue_level, WHITE)
        cv2.putText(
            frame,
            f"Fatiga: {result.fatigue_level.upper()}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            fatigue_color,
            2,
        )

        # Alertas grandes
        if result.is_blinking and self.detector.state.blink_frame_count > 5:
            cv2.putText(frame, "OJOS CERRADOS", (w // 2 - 120, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, RED, 3)

        if result.is_yawning:
            cv2.putText(frame, "BOSTEZO", (w // 2 - 80, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, ORANGE, 3)

        if result.micro_expression:
            label = result.micro_expression.replace("_", " ").upper()
            cv2.putText(frame, f"MICRO: {label}", (w - 300, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)
