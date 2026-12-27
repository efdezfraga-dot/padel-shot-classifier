# 🎾 Padel Shot Classifier

![Demo del sistema sobre un partido real](assets/demo.gif)

> Detección y clasificación de golpes sobre una retransmisión real (Premier Padel):
> cada golpe se marca con su tipo, la confianza del modelo y la posición del jugador.

Clasificación de golpes de pádel (Drive, Revés, Globo, Remate, Bandeja, Víbora, Saque...)
a partir de vídeos de partidos reales.

**Arquitectura:** YOLOv8-Pose (extracción de keypoints por fotograma) → modelo temporal
(LSTM / ST-GCN en PyTorch) que clasifica la secuencia de keypoints.

```
vídeo → [YOLOv8-Pose + tracking] → secuencia de esqueletos (T × 17 × 3) → [LSTM / ST-GCN] → clase de golpe
```

## Resultados

Validación **leave-one-video-out** (8 folds, partición por partido para evitar fuga de datos):

| Tarea | Modelo | F1-macro | Referencia |
|---|---|---|---|
| Clasificación de golpe (9 clases) | **BiLSTM** + velocidad | **0.879 ± 0.04** | RandomForest sobre estadísticas: 0.47 |
| Detección del frame de impacto | **ImpactNet** | **0.781 ± 0.06** | Heurística de velocidad de muñeca: 0.29 |

El F1 del clasificador es la media de 3 semillas; la desviación es entre vídeos.

Cuatro conclusiones que guiaron el proyecto:

1. **El grafo espacio-temporal no aporta.** En igualdad de condiciones (10 clases), la ST-GCN
   (0.757 ± 0.09) empata con el BiLSTM (0.761 ± 0.08) dentro del margen de error → el límite lo
   ponen los datos y no la arquitectura, así que se elige el modelo más simple.
   (Comparación anterior a la corrección del punto 3.)
2. **Simplificar la taxonomía y añadir dinámica sube el techo.** Fusionar bandeja y víbora
   (aéreos casi indistinguibles desde la pose) y sumar canales de velocidad (Δkeypoints) llevó
   al BiLSTM de 0.76 a **0.81**.
3. **Una etiqueta mal espejada costaba más de 6 puntos de F1.** Al espejar un golpe para aumentar los
   datos, un drive pasaba a etiquetarse como revés, cuando en realidad es el drive de un zurdo.
   Conservar la etiqueta subió el F1 de 0.81 a **0.88**, sobre todo en drives y reveses.
4. **La detección del golpeo tenía que aprenderse.** La heurística clásica (pico de velocidad de
   muñeca) se queda en F1 0.29: señal demasiado débil. Reformularla como problema supervisado
   (ImpactNet) la multiplica por 2.7× sin necesidad de detectar la bola.

## Estructura del proyecto

```
Padel/
├── assets/               # Media del README (demo)
├── configs/              # Configuración YAML (clases, split, hiperparámetros) + ROI por vídeo
├── data/                 # Vídeos, etiquetas, keypoints y streams (no versionado)
│   ├── raw/ · labels/ · keypoints/ · streams/
├── models/checkpoints/   # Pesos entrenados (.pth)
├── outputs/              # Vídeos anotados, matrices de confusión, métricas
├── scripts/              # Puntos de entrada ejecutables
│   ├── poc_pose_video.py       # Pose + ROI + filtro de plano sobre un vídeo
│   ├── label_shots.py          # Etiquetado de frames de impacto
│   ├── extract_sequences.py    # Golpes etiquetados → secuencias .npz
│   ├── audit_sequences.py      # Auditoría visual de secuencias
│   ├── train.py                # Entrena el clasificador (BiLSTM / ST-GCN)
│   ├── cross_validate.py       # Validación leave-one-video-out del clasificador
│   ├── baseline_stats.py       # Baseline de estadísticas + RandomForest
│   ├── extract_streams.py      # Streams continuos para el detector de impacto
│   ├── train_impact.py         # Entrena el detector de impacto (ImpactNet)
│   ├── cross_validate_impact.py# LOVO del detector de impacto
│   └── infer_video.py          # ⭐ Inferencia end-to-end sobre vídeo completo
├── src/
│   ├── extraction/       # Vídeo → keypoints (YOLO-Pose + tracking, ROI, filtro de plano)
│   ├── datasets/         # Datasets de secuencias y de ventanas de impacto
│   ├── models/           # Arquitecturas: BiLSTM, ST-GCN, ImpactNet
│   ├── training/         # Bucles de entrenamiento reutilizables
│   └── inference/        # Clasificador, detector de impacto y pipeline de vídeo
├── requirements.txt
└── README.md
```

## Instalación

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

> Con GPU NVIDIA, instala primero PyTorch con CUDA (ver nota en `requirements.txt`).

## Prueba de concepto

```bash
python scripts/poc_pose_video.py --video data/raw/mi_partido.mp4
# Salida: outputs/mi_partido_pose.mp4 con esqueletos dibujados
```

La primera vez pide marcar la ROI de la pista con clics sobre el primer frame
(ENTER confirma) y la guarda en `configs/roi/<video>.json`; las detecciones fuera
de ella (público, banquillo) se descartan. Opciones: `--select-roi` para
redefinirla, `--no-roi` para desactivar el filtro.

El filtro de plano descarta repeticiones y primeros planos comparando cada frame
con una referencia de la cámara principal (fija): esos frames se marcan en rojo
("OTRO PLANO") y no pasan por YOLO. Los tramos de vista principal se guardan en
`configs/segments/<video>.json` para la extracción de la Fase 2. Opciones:
`--scene-ref-frame N` si el vídeo no empieza en la vista principal,
`--scene-threshold` (0.7 por defecto), `--no-scene-filter` para desactivarlo.
