# Algoritmos

Este documento describe **qué se calcula y por qué**, con las fórmulas, los
puntos faciales usados y las limitaciones conocidas. Ningún umbral debe
interpretarse como un valor médico universal: son parámetros experimentales que
requieren calibración y validación.

## 1. Puntos faciales

Se usa MediaPipe FaceLandmarker, que devuelve 478 landmarks normalizados
(`x, y ∈ [0,1]`, `z` relativo). Los índices utilizados están centralizados en
`src/drowsiness/landmarks.py`.

| Grupo | Índices |
|---|---|
| Ojo izquierdo (EAR) | `33, 160, 158, 133, 153, 144` |
| Ojo derecho (EAR) | `263, 387, 385, 362, 380, 373` |
| Pares verticales de boca | `(13,14)`, `(82,87)`, `(312,317)` |
| Comisuras de boca | `78, 308` |
| Pose de cabeza | `1` (nariz), `152` (mentón), `33/263` (ojos), `61/291` (boca) |

## 2. Eye Aspect Ratio (EAR)

Para cada ojo, con los seis puntos en orden
`(comisura, arriba-izq, arriba-der, comisura, abajo-der, abajo-izq)`:

```text
EAR = ( ||p2 − p6|| + ||p3 − p5|| ) / ( 2 · ||p1 − p4|| )
```

El EAR es aproximadamente 0.25–0.40 con el ojo abierto y cae hacia 0.05–0.15 al
cerrarlo. Se promedian ambos ojos para reducir el efecto de oclusiones
parciales:

```text
EAR_medio = (EAR_izquierdo + EAR_derecho) / 2
```

**Cierre ocular**: `EAR_medio < τ`. Si el denominador es cero (detección
degenerada), el EAR se define como 0.

### Calibración del umbral

Con muestras de ojos abiertos (`μ_abierto`) y cerrados (`μ_cerrado`):

```text
τ = μ_cerrado + α · ( μ_abierto − μ_cerrado ),   α = 0.5 por defecto
```

`α = 0.5` es el punto medio; valores menores son más estrictos. El resultado se
limita a `[0.05, 0.60]` para evitar umbrales absurdos por muestras malas. Si
`μ_abierto ≤ μ_cerrado`, la calibración se rechaza.

Sin calibración se usa `detection.ear_threshold` (0.21 por defecto).

## 3. Parpadeos y cierres

El detector temporal clasifica el cierre según su duración:

| Duración del cierre | Interpretación |
|---|---|
| 60–400 ms | Parpadeo normal (se cuenta) |
| < 60 ms | Ruido de detección (no se cuenta) |
| > 400 ms | Cierre anómalo; no es parpadeo y alimenta el tiempo de cierre |

La frecuencia de parpadeo se calcula sobre una ventana de 60 s usando el tiempo
real observado desde el inicio de la sesión; no se reporta hasta que transcurren
10 s para evitar cifras inestables.

## 4. PERCLOS

PERCLOS es la proporción de tiempo con los ojos cerrados en una ventana
deslizante. La implementación es **ponderada por tiempo**, no por frames:

```text
PERCLOS = Σ duración(segmentos cerrados) / Σ duración(segmentos observados)
```

Cada muestra `(t, cerrado)` se extiende hasta la siguiente muestra (o hasta el
último timestamp). Así el resultado no depende de los FPS.

- Ventana por defecto: 60 s (`perclos_window_seconds`).
- Historia mínima: 5 s (`perclos_min_history_seconds`) antes de usar PERCLOS.
  Evita falsos positivos al arrancar y con una sola muestra.
- Umbral de aviso: 0.20; umbral de somnolencia: 0.35 (fracciones 0–1).

**Limitación**: PERCLOS clínico suele definirse como P80 (proporción de tiempo
con párpado ≥80 % cerrado). Esta implementación es un proxy práctico basado en
la clasificación binaria abierto/cerrado, no una medición P80 exacta. Se
documenta como tal y no debe compararse con valores clínicos sin validación.

## 5. Mouth Aspect Ratio (MAR) y bostezos

```text
MAR = ( d(13,14) + d(82,87) + d(312,317) ) / ( 2 · d(78,308) )
```

Es la misma estructura que el EAR: tres aperturas verticales del labio interior
normalizadas por el ancho de la boca. Un valor mayor indica mayor apertura.

Un **bostezo** requiere que `MAR ≥ mar_threshold` (0.60 por defecto) durante al
menos `yawn_min_seconds` (0.5 s). Así se descartan hablar y gestos breves. Al
cerrarse la boca se incrementa el contador de bostezos. Si se pierde el rostro,
el analizador interrumpe la apertura en curso sin contarla.

**Limitación**: el umbral MAR es fijo; no se calibra por persona (a diferencia
del EAR). Personas con distinta morfología pueden requerir ajuste.

## 6. Pose de cabeza

Se resuelve un problema PnP con `cv2.solvePnP` usando seis puntos estables y el
modelo canónico oficial de MediaPipe (`canonical_face_model.obj`), cuyos
vértices coinciden con la topología FaceMesh. Se invierten los ejes `y` y `z`
para alinear el modelo con las coordenadas de imagen (`y` hacia abajo).

Supuestos:

- Cámara pinhole con distancia focal `f = ancho_imagen` y centro óptico en el
  centro de la imagen; sin distorsión.
- Los landmarks 2D se convierten a píxeles: `x·W`, `y·H`.

De la matriz de rotación se extraen ángulos Euler con `cv2.RQDecomp3x3`:

- `pitch`: positivo cuando la cabeza se inclina **hacia abajo**.
- `yaw`: positivo cuando la nariz se desplaza hacia la izquierda de la imagen.
- `roll`: inclinación lateral.

Se aplica un suavizado exponencial (EMA) para reducir ruido:

```text
pose_t = β · pose_{t−1} + (1 − β) · pose_actual,   β = 0.4 en la app
```

Como la altura de la cámara y la geometría facial introducen un sesgo constante,
la calibración captura una **pose neutra** y el sistema reporta ángulos
relativos. Sin referencia, los ángulos son absolutos y pueden tener sesgo.

**Limitación**: la focal fija es una aproximación; con lentes muy angulares o
cámaras lejanas el error crece. Cerca de ±90° los ángulos Euler pierden
estabilidad.

## 7. Fusión y estados

`DrowsinessDetector` evalúa reglas configurables cada frame:

| Condición | Severidad | Razón |
|---|---|---|
| Cierre continuo ≥ `eye_closure_seconds` (2.0 s) | DROWSY | `eye_closure` |
| PERCLOS ≥ `perclos_drowsy_threshold` (0.35) | DROWSY | `perclos_drowsy` |
| PERCLOS ≥ `perclos_warning_threshold` (0.20) | WARNING | `perclos_warning` |
| Bostezo sostenido | WARNING | `yawn` |
| `pitch` ≥ `pitch_warning_deg` (25°) durante ≥ `head_down_seconds` (1.5 s) | WARNING | `head_down` |
| Sin rostro durante > `unknown_grace_seconds` (3 s) | UNKNOWN | `no_face` |

La severidad máxima decide el estado objetivo. La escalada es inmediata; la
desescalada espera `recovery_seconds` (4 s) con una severidad menor sostenida.
Esto evita oscilaciones entre estados.

Ejemplo de reporte:

```python
DrowsinessReport(
    state=DrowsinessState.DROWSY,
    reasons=("eye_closure", "perclos_drowsy"),
    ear=0.17,
    perclos=0.42,
    eye_closed_seconds=2.3,
    ...
)
```

## 8. Alertas

Solo `DROWSY` produce sonido, con un cooldown de 3 s. `WARNING` es visual. El
banner rojo permanece mientras el estado sea `DROWSY`. El modo simulación fuerza
el estado para probar la cadena de alerta y registro sin inducir somnolencia.

## 9. Validación y limitaciones generales

- **No hay validación clínica ni certificación**: es una herramienta académica
  de asistencia.
- Los umbrales iniciales provienen de literatura y práctica común, no de un
  estudio propio con conductores.
- Iluminación baja, gafas, reflejos, barba/mascarillas y oclusiones degradan la
  detección de landmarks.
- El rostro debe estar razonablemente centrado y a 40–100 cm de la cámara.
- Un único frame no basta: el sistema depende de la ventana temporal.
- La calibración de ojos y cabeza es necesaria para resultados fiables; el MAR
  aún no se calibra.

Trabajo futuro de validación: grabar secuencias etiquetadas (normal, parpadeos,
microsueños, bostezos), medir sensibilidad/especificidad por umbral y comparar
con anotación humana. Esa validación debería hacerse con consentimiento y sin
conservar video.

## Referencias

1. T. Soukupová y J. Čech, *Real-Time Eye Blink Detection Using Facial
   Landmarks*, 21st Computer Vision Winter Workshop, 2016.
2. W. W. Wierwille et al., *Research on vehicle-based driver status/performance
   monitoring*, NHTSA, 1994.
3. D. F. Dinges y R. Grace, *PERCLOS: A valid psychophysiological measure of
   alertness as assessed by psychomotor vigilance*, NHTSA, 1998.
4. MediaPipe Face Landmarker:
   <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker>
5. OpenCV `solvePnP`:
   <https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html>
