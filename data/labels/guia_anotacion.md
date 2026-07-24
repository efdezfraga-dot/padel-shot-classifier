# Guía de anotación — Padel Shot Classifier

Relee esta guía al empezar CADA sesión de etiquetado. El criterio deriva sin
que uno lo note, y la consistencia vale más que la cantidad.

## Regla de oro

Se anota **el frame de impacto**: el primer frame donde la pelota toca la pala
(o el más cercano si el contacto cae entre frames). Nada más. La ventana
temporal del golpe se deriva automáticamente en la Fase 2.

## Las clases

| Tecla | Clase | Definición |
|---|---|---|
| 1 | `drive` | Golpe de fondo tras bote, lado natural |
| 2 | `reves` | Golpe de fondo tras bote, lado de revés |
| 3 | `bandeja` | Golpe aéreo defensivo/de control, pala abierta, pelota a la altura de la cabeza |
| 4 | `vibora` | Golpe aéreo agresivo con efecto lateral, brazo más flexionado que en remate |
| 5 | `remate` | Golpe aéreo definitivo por encima de la cabeza, máxima extensión |
| 6 | `saque` | Puesta en juego (bote + impacto bajo la cintura) |
| 7 | `salida_drive` | Golpe tras rebote en pared, lado natural |
| 8 | `salida_reves` | Golpe tras rebote en pared, lado de revés |
| 9 | `volea_drive` | Golpe sin bote en la red, lado natural |
| 0 | `volea_reves` | Golpe sin bote en la red, lado de revés |

La taxonomía es **mecánica**: se etiqueta lo que hace el cuerpo, no el
resultado. Un globo NO es una clase: se etiqueta como el `drive`/`reves`
(o salida) que mecánicamente es.

## Reglas para casos límite

> Completa esta lista cada vez que dudes con un caso nuevo. Escribe la
> decisión y aplícala siempre igual.

- **¿Bandeja o víbora?** Si no lo distingues con seguridad, elige la más
  probable y márcala como dudosa (`x` antes de la tecla de clase).
- **¿Remate o víbora?** Remate = brazo extendido, impacto en el punto más
  alto. Víbora = codo flexionado, impacto lateral con efecto.
- **¿Golpe fallado (error no forzado)?** SÍ se anota: la mecánica es la misma
  aunque el resultado sea malo.
- **¿Amago o pasada de largo (no hay contacto)?** NO se anota.
- **¿Doble pared / contrapared?** Anotar como `salida_*` según el lado.
- **¿Volea muy retrasada (media pista)?** Si no hay bote, es volea.
- (añadir más reglas aquí según aparezcan)

## Jugadores

Etiquetar **solo los dos jugadores del lado cercano** (`near_left`,
`near_right`), que tienen keypoints fiables. Los del fondo se ignoran por
ahora. `left`/`right` = desde el punto de vista de la cámara.

La posición es **la del frame de impacto**, no una identidad persistente:
si los compañeros se cruzan durante el punto, el que ocupa la izquierda en
el momento del impacto es `near_left`, aunque antes fuera `near_right`.
(El campo es un puntero al esqueleto que la Fase 2 debe extraer, no un
identificador de la persona.)

- **¿Cruce justo en el impacto (ambos casi a la misma altura)?** Decidir por
  la posición de los PIES en el frame de impacto; si aun así es ambiguo,
  marcar la anotación como dudosa (`x`).

## Protocolo de sesión

1. Ejecutar antes `poc_pose_video.py` sobre el vídeo para generar ROI y
   segmentos de vista principal.
2. `python scripts/label_shots.py --video data/raw/<video>.mp4`
3. Saltar de segmento en segmento con `n`; dentro del punto, reproducir con
   ESPACIO y afinar el impacto frame a frame con `a`/`d`.
4. Comprobar el jugador seleccionado (TAB) ANTES de pulsar la clase.
5. Al acabar: revisar el recuento por clase y anotar en el diario de abajo.

## Control de calidad

- Cada ~2 semanas: re-etiquetar a ciegas 20-30 golpes ya anotados y comparar.
  Si la coincidencia baja del 90 %, revisar las definiciones de clase.

## Diario de sesiones

| Fecha | Vídeo | Golpes anotados | Notas |
|---|---|---|---|
| | | | |
