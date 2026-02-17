#!/usr/bin/env python3
"""
Detector de Fatiga Facial v2.0

Analiza un video (o cámara en vivo) para detectar:
  - Parpadeos (Eye Aspect Ratio)
  - Bostezos (Mouth Aspect Ratio)
  - Micro-expresiones (cambios rápidos en cejas/boca)
  - Nivel de fatiga global (PERCLOS + tasa de parpadeo + bostezos)

Uso:
  python main.py --input video.mp4
  python main.py --input video.mp4 --output resultado.mp4
  python main.py --input 0          # cámara web en vivo
  python main.py --input video.mp4 --preview
"""

import argparse
import json
import sys

from src.detector import DetectorConfig
from src.video_processor import VideoProcessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detector de fatiga facial con MediaPipe",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python main.py --input video.mp4
  python main.py --input video.mp4 --output salida.mp4 --preview
  python main.py --input 0 --preview   # cámara en vivo
  python main.py --input video.mp4 --ear-threshold 0.23 --mar-threshold 0.6
        """,
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Ruta al video de entrada, o '0' para cámara web.",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Ruta del video de salida anotado (opcional).",
    )
    parser.add_argument(
        "--preview", "-p",
        action="store_true",
        help="Mostrar ventana de preview en tiempo real.",
    )
    parser.add_argument(
        "--json",
        default=None,
        dest="json_output",
        help="Guardar estadísticas en archivo JSON.",
    )

    # Umbrales configurables
    parser.add_argument("--ear-threshold", type=float, default=0.21, help="Umbral EAR para parpadeo (default: 0.21).")
    parser.add_argument("--mar-threshold", type=float, default=0.55, help="Umbral MAR para bostezo (default: 0.55).")
    parser.add_argument("--blink-frames", type=int, default=2, help="Frames consecutivos para confirmar parpadeo (default: 2).")
    parser.add_argument("--yawn-frames", type=int, default=10, help="Frames consecutivos para confirmar bostezo (default: 10).")

    return parser.parse_args()


def print_summary(stats: dict):
    """Imprime un resumen legible de las estadísticas."""
    print("\n" + "=" * 55)
    print("         RESUMEN DE ANÁLISIS DE FATIGA")
    print("=" * 55)
    print(f"  Duración del video:     {stats['duracion_segundos']}s")
    print(f"  Frames procesados:      {stats['frames_totales']}")
    print(f"  Total de parpadeos:     {stats['total_parpadeos']}")
    print(f"  Total de bostezos:      {stats['total_bostezos']}")
    print(f"  Tasa de parpadeo:       {stats['tasa_parpadeo_final']} parpadeos/min")
    print(f"  PERCLOS:                {stats['perclos_final']:.2%}")
    print(f"  Nivel de fatiga final:  {stats['nivel_fatiga_final'].upper()}")

    me = stats["micro_expresiones"]
    if any(me.values()):
        print("\n  Micro-expresiones detectadas:")
        if me["sorpresa"]:
            print(f"    Sorpresa:        {me['sorpresa']} veces")
        if me["ceño_fruncido"]:
            print(f"    Ceño fruncido:   {me['ceño_fruncido']} veces")
        if me["tic_labial"]:
            print(f"    Tic labial:      {me['tic_labial']} veces")

    # Mostrar últimos eventos
    eventos = stats["eventos"]
    if eventos:
        print(f"\n  Eventos registrados ({len(eventos)} total):")
        for ev in eventos[-10:]:
            print(f"    [{ev['tiempo']:>7.2f}s] {ev['tipo']}")
        if len(eventos) > 10:
            print(f"    ... y {len(eventos) - 10} eventos más")

    print("=" * 55)


def main():
    args = parse_args()

    # Determinar si es cámara o archivo
    input_source = int(args.input) if args.input.isdigit() else args.input

    config = DetectorConfig(
        ear_threshold=args.ear_threshold,
        mar_threshold=args.mar_threshold,
        blink_consec_frames=args.blink_frames,
        yawn_consec_frames=args.yawn_frames,
    )

    processor = VideoProcessor(config)

    print(f"Procesando: {args.input}")
    if args.output:
        print(f"Salida:     {args.output}")

    stats = processor.process_video(
        input_path=input_source,
        output_path=args.output,
        show_preview=args.preview,
    )

    print_summary(stats)

    if args.json_output:
        with open(args.json_output, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"\nEstadísticas guardadas en: {args.json_output}")


if __name__ == "__main__":
    main()
