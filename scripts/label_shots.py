"""
Herramienta de etiquetado de golpes — Fase 1
=============================================
Reproduce el vídeo, permite navegar frame a frame y marcar el FRAME DE
IMPACTO de cada golpe con una tecla por clase. Cada marca escribe una fila
en data/labels/<video>.csv (guardado incremental: puedes parar y seguir).

Si existe configs/segments/<video>.json (generado por poc_pose_video.py),
la herramienta indica si estás en vista principal y permite saltar entre
segmentos con n/b.

Uso:
    python scripts/label_shots.py --video data/raw/mi_partido.mp4

Controles:
    d / →      +1 frame          a / ←      -1 frame
    w / ↑      +10 frames        s / ↓      -10 frames
    ESPACIO    play / pausa
    n / b      siguiente / anterior segmento de vista principal
    TAB        cambiar jugador (near_left → near_right → far_left → far_right)
    x          marcar la PRÓXIMA anotación como dudosa
    1..9, 0    anotar la clase en el frame actual (leyenda en pantalla)
    u          deshacer la última anotación
    h          mostrar / ocultar ayuda
    q / ESC    salir
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WINDOW = "Etiquetado de golpes"
FONT = cv2.FONT_HERSHEY_SIMPLEX
DISPLAY_MAX_WIDTH = 1280

PLAYERS = ["near_left", "near_right", "far_left", "far_right"]
CSV_FIELDS = ["video", "frame_impacto", "clase", "jugador", "confianza"]

# Códigos de waitKeyEx en Windows
KEY_LEFT, KEY_UP, KEY_RIGHT, KEY_DOWN = 2424832, 2490368, 2555904, 2621440
KEY_TAB, KEY_ESC, KEY_SPACE = 9, 27, 32


def load_classes(config_path: Path) -> list:
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    classes = config["classes"]
    if len(classes) > 10:
        sys.exit("[ERROR] Máximo 10 clases (atajos 1-0); hay "
                 f"{len(classes)} en {config_path}")
    return classes


def load_segments(video_path: Path) -> list | None:
    seg_path = Path("configs/segments") / f"{video_path.stem}.json"
    if not seg_path.exists():
        return None
    with open(seg_path, encoding="utf-8") as f:
        data = json.load(f)
    return [(s["start_frame"], s["end_frame"]) for s in data["segments"]]


class ShotLabeler:
    def __init__(self, video_path: Path, classes: list, csv_path: Path,
                 segments: list | None):
        self.video_path = video_path
        self.classes = classes
        # '1' → clase 0, ..., '9' → clase 8, '0' → clase 9
        self.class_keys = {ord(k): c for k, c in zip("1234567890", classes)}
        self.csv_path = csv_path
        self.segments = segments

        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            sys.exit(f"[ERROR] OpenCV no puede abrir el vídeo: {video_path}")
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.scale = min(1.0, DISPLAY_MAX_WIDTH / width)

        self.idx = 0
        self._next_read = 0
        self.frame = None
        self.playing = False
        self.player_i = 0
        self.doubtful = False
        self.show_help = True

        self.annotations = self._load_existing()
        start = segments[0][0] if segments else 0
        self._seek(start)

    # ---------- persistencia ----------

    def _load_existing(self) -> list:
        if not self.csv_path.exists():
            return []
        with open(self.csv_path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        print(f"[INFO] {len(rows)} anotaciones previas cargadas "
              f"de {self.csv_path}")
        return rows

    def _save(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(self.annotations,
                      key=lambda r: int(r["frame_impacto"]))
        with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    # ---------- navegación ----------

    def _seek(self, target: int) -> None:
        target = max(0, min(target, self.total - 1))
        if target != self._next_read:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = self.cap.read()
        if not ok:
            return
        self.frame = frame
        self.idx = target
        self._next_read = target + 1

    def _in_segment(self) -> bool:
        return any(s <= self.idx <= e for s, e in self.segments)

    def _jump_segment(self, direction: int) -> None:
        if not self.segments:
            return
        if direction > 0:
            nxt = [s for s, _ in self.segments if s > self.idx]
            if nxt:
                self._seek(nxt[0])
        else:
            prev = [s for s, _ in self.segments if s < self.idx]
            if prev:
                self._seek(prev[-1])

    # ---------- anotación ----------

    def _annotate(self, shot_class: str) -> None:
        self.playing = False
        row = {
            "video": self.video_path.name,
            "frame_impacto": str(self.idx),
            "clase": shot_class,
            "jugador": PLAYERS[self.player_i],
            "confianza": "dudosa" if self.doubtful else "alta",
        }
        self.annotations.append(row)
        self._save()
        self.doubtful = False
        print(f"[OK] frame {self.idx}: {shot_class} "
              f"({row['jugador']}, {row['confianza']}) — "
              f"total: {len(self.annotations)}")

    def _undo(self) -> None:
        if not self.annotations:
            return
        removed = self.annotations.pop()
        self._save()
        print(f"[INFO] Deshecha: frame {removed['frame_impacto']} "
              f"({removed['clase']})")

    def _annotation_near(self, tolerance: int = 2) -> dict | None:
        for row in self.annotations:
            if abs(int(row["frame_impacto"]) - self.idx) <= tolerance:
                return row
        return None

    # ---------- render ----------

    def _draw(self) -> None:
        disp = (cv2.resize(self.frame, None, fx=self.scale, fy=self.scale)
                if self.scale < 1.0 else self.frame.copy())
        h, w = disp.shape[:2]

        # Banda superior de estado
        band = disp.copy()
        cv2.rectangle(band, (0, 0), (w, 84), (0, 0, 0), -1)
        disp = cv2.addWeighted(band, 0.55, disp, 0.45, 0)

        secs = self.idx / self.fps
        time_txt = f"{int(secs // 60):02d}:{secs % 60:05.2f}"
        if self.segments is None:
            seg_txt, color = "", (255, 255, 255)
        elif self._in_segment():
            seg_txt, color = " | VISTA PRINCIPAL", (0, 255, 0)
        else:
            seg_txt, color = " | FUERA DE SEGMENTO", (0, 0, 255)
        cv2.putText(disp,
                    f"frame {self.idx}/{self.total - 1} | {time_txt}{seg_txt}",
                    (10, 26), FONT, 0.7, color, 2, cv2.LINE_AA)

        conf_txt = "DUDOSA" if self.doubtful else "alta"
        cv2.putText(disp,
                    f"jugador [TAB]: {PLAYERS[self.player_i]} | "
                    f"confianza [x]: {conf_txt} | "
                    f"anotaciones: {len(self.annotations)}",
                    (10, 52), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        near = self._annotation_near()
        if near is not None:
            cv2.putText(disp,
                        f"ANOTADO AQUI: {near['clase']} "
                        f"({near['jugador']}, {near['confianza']})",
                        (10, 78), FONT, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

        if self.show_help:
            legend = [f"{k}:{c}" for k, c
                      in zip("1234567890", self.classes)]
            lines = [
                "  ".join(legend[:5]),
                "  ".join(legend[5:]),
                "a/d +-1  w/s +-10  espacio play  n/b segmento  "
                "x dudosa  u deshacer  h ayuda  q salir",
            ]
            band = disp.copy()
            cv2.rectangle(band, (0, h - 84), (w, h), (0, 0, 0), -1)
            disp = cv2.addWeighted(band, 0.55, disp, 0.45, 0)
            for i, line in enumerate(lines):
                cv2.putText(disp, line, (10, h - 60 + i * 24),
                            FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(WINDOW, disp)

    # ---------- bucle principal ----------

    def run(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        try:
            while True:
                self._draw()
                delay = int(1000 / self.fps) if self.playing else 0
                key = cv2.waitKeyEx(delay)

                if key == -1:  # timeout durante reproducción
                    if self.playing:
                        if self.idx >= self.total - 1:
                            self.playing = False
                        else:
                            self._seek(self.idx + 1)
                    continue

                ascii_key = key & 0xFF
                if key == KEY_ESC or ascii_key == ord("q"):
                    break
                elif key == KEY_RIGHT or ascii_key == ord("d"):
                    self.playing = False
                    self._seek(self.idx + 1)
                elif key == KEY_LEFT or ascii_key == ord("a"):
                    self.playing = False
                    self._seek(self.idx - 1)
                elif key == KEY_UP or ascii_key == ord("w"):
                    self.playing = False
                    self._seek(self.idx + 10)
                elif key == KEY_DOWN or ascii_key == ord("s"):
                    self.playing = False
                    self._seek(self.idx - 10)
                elif key == KEY_SPACE:
                    self.playing = not self.playing
                elif ascii_key == ord("n"):
                    self.playing = False
                    self._jump_segment(+1)
                elif ascii_key == ord("b"):
                    self.playing = False
                    self._jump_segment(-1)
                elif key == KEY_TAB:
                    self.player_i = (self.player_i + 1) % len(PLAYERS)
                elif ascii_key == ord("x"):
                    self.doubtful = not self.doubtful
                elif ascii_key == ord("u"):
                    self._undo()
                elif ascii_key == ord("h"):
                    self.show_help = not self.show_help
                elif ascii_key in self.class_keys:
                    self._annotate(self.class_keys[ascii_key])
        finally:
            self.cap.release()
            cv2.destroyAllWindows()

        print(f"[OK] Sesión terminada: {len(self.annotations)} anotaciones "
              f"en {self.csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Etiquetado de frames de impacto de golpes de pádel")
    parser.add_argument("--video", type=Path, required=True,
                        help="Vídeo a etiquetar (p. ej. data/raw/partido.mp4)")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/config.yaml"),
                        help="Config con la lista de clases")
    parser.add_argument("--labels-dir", type=Path,
                        default=Path("data/labels"),
                        help="Carpeta de los CSV de anotaciones")
    args = parser.parse_args()

    if not args.video.exists():
        sys.exit(f"[ERROR] No existe el vídeo: {args.video}")

    classes = load_classes(args.config)
    segments = load_segments(args.video)
    if segments is None:
        print("[WARN] No hay segmentos en configs/segments/ para este vídeo; "
              "se navega el vídeo completo. (Genera los segmentos con "
              "poc_pose_video.py para saltar repeticiones con n/b.)")
    else:
        print(f"[INFO] {len(segments)} segmentos de vista principal cargados")

    csv_path = args.labels_dir / f"{args.video.stem}.csv"
    ShotLabeler(args.video, classes, csv_path, segments).run()


if __name__ == "__main__":
    main()
