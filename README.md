# 🎾 Padel Shot Classifier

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
| Clasificación de golpe (10 clases) | **BiLSTM** | **0.761 ± 0.08** | RandomForest sobre estadísticas: 0.474 |
| Clasificación de golpe (10 clases) | ST-GCN | 0.757 ± 0.09 | — |
| Detección del frame de impacto | **ImpactNet** | **0.781 ± 0.064** | Heurística de velocidad de muñeca: 0.288 |

Dos conclusiones que guiaron el proyecto:

1. **El grafo espacio-temporal no aporta.** ST-GCN empata con el BiLSTM dentro del margen de
   error, así que el límite lo ponen los datos y no la arquitectura → se elige el modelo más
   simple. Ampliar el dataset rinde más que complicar el modelo.
2. **La detección del golpeo tenía que aprenderse.** La heurística clásica (pico de velocidad
   de muñeca) se queda en F1 0.288: señal demasiado débil. Reformularla como problema
   supervisado la multiplica por 2.7× sin necesidad de detectar la bola.

## Estructura del proyecto

```
Padel/
├── configs/              # Configuración YAML (clases, hiperparámetros, rutas)
├── data/
│   ├── raw/              # Vídeos originales completos (no versionado)
│   ├── clips/            # Clips recortados, un golpe por clip
│   ├── keypoints/        # Secuencias de keypoints extraídas (.npy / .npz)
│   └── labels/           # Anotaciones (CSV: clip, clase, jugador, frames)
├── models/
│   └── checkpoints/      # Pesos entrenados (.pth)
├── notebooks/            # Exploración: EDA de keypoints, visualizaciones
├── outputs/              # Vídeos anotados, matrices de confusión, logs
├── scripts/              # Puntos de entrada ejecutables
│   ├── poc_pose_video.py     # ⭐ Prueba de concepto: pose sobre vídeo
│   ├── label_shots.py        # 🏷️ Etiquetado de frames de impacto (Fase 1)
│   ├── extract_sequences.py  # 📦 Golpes etiquetados → secuencias .npz (Fase 2)
│   └── audit_sequences.py    # 🔍 Auditoría visual de secuencias extraídas
├── src/
│   ├── extraction/       # Pipeline vídeo → keypoints (YOLO-Pose + tracking)
│   ├── datasets/         # torch.utils.data.Dataset de secuencias
│   ├── models/           # Arquitecturas: LSTM, ST-GCN
│   ├── training/         # Bucle de entrenamiento, métricas, early stopping
│   └── inference/        # Predicción sobre vídeo nuevo (sliding window)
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

---

## 🗺️ Hoja de ruta

### Fase 0 — Setup y prueba de concepto (≈1 semana)
- [x] Estructura del proyecto y dependencias.
- [x] Ejecutar `poc_pose_video.py` sobre 2-3 vídeos reales de pádel.
- [x] **Validar viabilidad**: ¿YOLO-Pose detecta bien a los 4 jugadores? ¿Aguanta oclusiones,
      la malla/cristal, jugadores de espaldas, cámara elevada típica de pádel?
- [x] Decidir resolución de trabajo y FPS de muestreo (p. ej. 25-30 fps nativos).

### Fase 1 — Recolección y etiquetado de datos (2-4 semanas, la fase crítica)
- [ ] Reunir vídeos: grabaciones propias, partidos de World Padel Tour / Premier Padel en YouTube
      (revisar licencias si el proyecto será público).
- [x] Definir la **taxonomía de clases** en `configs/config.yaml`: 10 clases mecánicas
      (drive, revés, bandeja, víbora, remate, saque, salidas y voleas de ambos lados).
      El globo NO es clase: se etiqueta por su mecánica (ver `data/labels/guia_anotacion.md`).
- [x] Protocolo de anotación: se marca el **frame de impacto** (no intervalos), un golpe =
      (vídeo, frame_impacto, clase, jugador, confianza). La ventana se deriva en la Fase 2.
- [x] Herramienta propia: `scripts/label_shots.py` (scrubbing frame a frame + atajos de teclado,
      guarda CSV incremental en `data/labels/<video>.csv`).
- [ ] Etiquetar partidos (solo jugadores del lado cercano; ver guía de anotación).
- [ ] **Objetivo mínimo**: 50-100 golpes por clase para un primer modelo; 300+ por clase para algo serio.
- [ ] Split train/val/test **por partido/jugador** (no por clip) para evitar fuga de datos.

### Fase 2 — Pipeline de extracción de características (1-2 semanas)
- [x] `scripts/extract_sequences.py`: golpes etiquetados → secuencias de keypoints con
      YOLO-Pose + ByteTrack; solo procesa los tramos con golpes (ventanas fusionadas).
- [x] Asociación etiqueta→track: posición (near/far por pies, left/right por x) resuelta
      en el frame de impacto, con reintento en frames adyacentes.
- [x] Interpolación lineal de huecos de tracking (confianza 0 en frames interpolados);
      descarte si faltan >40 % de los frames.
- [x] Ventana T=45 anclada al impacto (30 antes + 14 después) a 25 fps constantes
      (remuestreo 30→25 por frame más cercano).
- [x] Guardado: `data/keypoints/<video>.npz` (N, 45, 17, 3) en píxeles crudos +
      `<video>_manifest.csv` con clase/jugador/metadatos.
- [ ] Ejecutar sobre los 6 vídeos etiquetados y auditar descartes.
- [ ] **Normalización** (en el Dataset de la Fase 3, no aquí): centrar en cadera, escalar
      por torso → invarianza a posición en pista y distancia a cámara sin re-extraer.

### Fase 3 — Modelo baseline: LSTM (1-2 semanas)
- [x] `src/datasets/shot_dataset.py`: normalización (centrado en cadera, escala por torso) +
      augmentación (flip horizontal ⇄ intercambia drive/revés y la etiqueta, jitter, shift temporal).
- [x] `src/models/lstm.py`: BiLSTM 2 capas + pooling temporal (media+máx) → softmax.
- [x] `scripts/train_lstm.py`: class weights, early stopping por F1-macro val, TensorBoard,
      matriz de confusión + informe por clase en `outputs/`.
- [x] `scripts/baseline_stats.py`: baseline de estadísticas simples + RandomForest
      (F1-macro test: **0.474** — el LSTM debe superarlo con claridad).
- [ ] Entrenamiento completo del BiLSTM y análisis de la matriz de confusión.

### Fase 4 — Modelo avanzado: ST-GCN (2-3 semanas)
- [x] ST-GCN (grafo espacio-temporal COCO-17) en `src/models/` + `scripts/train.py --arch stgcn`.
- [x] Validación leave-one-video-out (`scripts/cross_validate.py`) para comparar con rigor.
- [x] **Veredicto (LOVO, 8 folds)**: BiLSTM **0.761±0.08** ≈ ST-GCN **0.757±0.09** → EMPATE.
      El grafo no mejora; el límite lo ponen los datos, no la arquitectura.
      **Modelo elegido: BiLSTM** (igual de bueno, más simple). Clase débil: bandeja (~0.46).
- [ ] Ablation pendiente: canales de velocidad (Δkeypoints) como entrada extra.

### Fase 5 — Inferencia sobre vídeo completo (1-2 semanas)
- [x] `src/inference/` + `scripts/infer_video.py`: pose+track → detección de golpeo
      (pico de velocidad de muñeca) → clasificación de la ventana → vídeo con overlay + CSV.
- [x] Carga de checkpoint auto-configurable (infiere arch/clases/velocidad del state_dict).
- [x] Calibración de la detección de golpeo contra etiquetas (`scripts/calibrate_impacts.py`):
      la heurística de velocidad de muñeca topa en **F1 0.288** (señal débil, confirmado).
- [x] Identidad por slot (near/far×left/right) en vez de track_id → evita fragmentación de ByteTrack.
- [x] **Detector de impacto APRENDIDO** (`ImpactNet`, `scripts/extract_streams.py` + `train_impact.py`):
      reformula la detección como problema supervisado → **F1 0.592** en video6 (vs 0.288),
      recall 0.78 / prec 0.48. Duplica a la heurística sin necesitar detección de bola.
- [x] `ImpactNet` integrado en `infer_video.py` (slots + detector aprendido + doble
      puerta con la confianza del clasificador). Sobre 3000 frames: 122 detecciones
      (heurística) → 28 (aprendido), tasa realista y coherentes.
- [x] LOVO del detector (`cross_validate_impact.py`): **F1 0.781 ± 0.064**
      (prec 0.71 / recall 0.88), 2.7× la heurística, robusto entre partidos.
- [ ] Opcional: extender barrido de umbral >0.9; suavizado/dedup temporal;
      checkpoints finales entrenados con todos los vídeos (para despliegue).

### Fase 6 — Iteración y mejora (continuo)
- [ ] Análisis de errores: ¿qué clases se confunden? → recolectar más datos de esas.
- [ ] Añadir clases difíciles (Víbora, Chiquita, Dejada).
- [ ] Detección de pala y pelota como features adicionales.
- [ ] Optimización para tiempo real (YOLO nano + ONNX/TensorRT) si se quiere app en directo.
