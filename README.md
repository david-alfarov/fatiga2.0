# Detector de Fatiga Facial v2.0

Detecta signos de fatiga en video usando **MediaPipe Face Mesh**:

- **Parpadeos** — Eye Aspect Ratio (EAR)
- **Bostezos** — Mouth Aspect Ratio (MAR)
- **Micro-expresiones** — Sorpresa, ceño fruncido, tic labial
- **Nivel de fatiga global** — PERCLOS + tasa de parpadeo + bostezos

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

```bash
# Analizar un video
python main.py --input video.mp4

# Generar video anotado de salida
python main.py --input video.mp4 --output resultado.mp4

# Cámara web en tiempo real
python main.py --input 0 --preview

# Guardar estadísticas en JSON
python main.py --input video.mp4 --json stats.json

# Ajustar umbrales
python main.py --input video.mp4 --ear-threshold 0.23 --mar-threshold 0.6
```

## Opciones

| Argumento | Descripción | Default |
|---|---|---|
| `--input`, `-i` | Video de entrada o `0` para cámara | (requerido) |
| `--output`, `-o` | Video de salida anotado | — |
| `--preview`, `-p` | Mostrar preview en tiempo real | `false` |
| `--json` | Guardar estadísticas en JSON | — |
| `--ear-threshold` | Umbral EAR para parpadeo | `0.21` |
| `--mar-threshold` | Umbral MAR para bostezo | `0.55` |
| `--blink-frames` | Frames consecutivos para confirmar parpadeo | `2` |
| `--yawn-frames` | Frames consecutivos para confirmar bostezo | `10` |

## Métricas

- **EAR (Eye Aspect Ratio)**: Relación de aspecto del ojo. Valores bajos = ojo cerrado.
- **MAR (Mouth Aspect Ratio)**: Relación de aspecto de la boca. Valores altos = boca abierta.
- **PERCLOS**: Porcentaje de tiempo con ojos cerrados. > 15% indica fatiga.
- **Tasa de parpadeo**: Parpadeos por minuto. > 25/min puede indicar fatiga.

## Estructura

```
├── main.py                 # Punto de entrada CLI
├── requirements.txt        # Dependencias
├── src/
│   ├── __init__.py
│   ├── landmarks.py        # Índices de landmarks y cálculos (EAR, MAR)
│   ├── detector.py         # Clase FatigueDetector
│   └── video_processor.py  # Procesamiento de video con OpenCV
└── output/                 # Directorio para resultados
```
