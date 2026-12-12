# Driver Drowsiness Detector

Sistema **experimental** de detección de somnolencia en conductores mediante
visión computacional (Python + OpenCV + MediaPipe FaceLandmarker).

> ⚠️ **Aviso**: esta herramienta es un proyecto académico y experimental de
> asistencia y monitoreo. **No** es un dispositivo certificado de seguridad
> vehicular y no debe usarse como sustituto de la atención del conductor ni de
> los sistemas de seguridad del vehículo.

![HUD normal](docs/images/hud-normal.png)

| Alerta de somnolencia | Calibración guiada |
|---|---|
| ![HUD alerta](docs/images/hud-alert.png) | ![HUD calibración](docs/images/hud-calibration.png) |

> Las capturas son maquetas del HUD renderizadas con datos sintéticos (sin
> personas reales). Si publicas el proyecto, sustitúyelas por capturas propias
> de tu cámara.

## Características

- Detección facial con 478 landmarks (MediaPipe FaceLandmarker, Tasks API).
- **EAR** por ojo y umbral personal calibrado.
- **PERCLOS** ponderado por tiempo (independiente de los FPS).
- Conteo de parpadeos y detección de cierres prolongados.
- **MAR** y detección de bostezos sostenidos.
- Pose de cabeza con `solvePnP`, suavizado y referencia neutra.
- Estados explicables `NORMAL / WARNING / DROWSY / UNKNOWN` con histéresis.
- Alertas visuales y sonoras multiplataforma con cooldown.
- Calibración guiada en tres fases.
- Registro de sesiones en JSONL + resumen CSV, sin imágenes.
- Modo simulación para probar alertas y registro.

## Estado

Funcional y probado de extremo a extremo: captura, detección de landmarks,
métricas, estados, calibración, alertas y registro de sesiones.

Detector: **MediaPipe FaceLandmarker (Tasks API)**, 478 landmarks por rostro.
La API legacy `mp.solutions` fue retirada en las versiones recientes de MediaPipe.

## Requisitos

- Python **3.11 o 3.12** (MediaPipe no soporta aún 3.13).
- Cámara web (o un video compatible con OpenCV).
- macOS, Linux o Windows. En macOS hay que conceder permiso de cámara a la terminal.
- 1 GB de RAM libre; GPU no necesaria.

## Instalación

```bash
cd driver-drowsiness
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/download_model.py   # modelo FaceLandmarker (una vez)
```

El modelo `models/face_landmarker.task` (~3.6 MB) no se versiona en Git; el
script lo descarga desde los servidores oficiales de MediaPipe y verifica su
checksum SHA-256. Si falta, la aplicación lo indica al arrancar.

Sin instalar el paquete también se puede lanzar desde el repositorio:

```bash
python scripts/run.py
```

## Ejecución

```bash
python scripts/run.py
# o, si se instaló el paquete:
driver-drowsiness --camera 0
```

| Tecla | Acción |
|---|---|
| `c` | Iniciar o cancelar la calibración guiada |
| `r` | Restablecer calibración y umbral por defecto |
| `s` | Activar/desactivar la simulación de somnolencia |
| `n` | Cerrar la sesión actual y empezar otra |
| `q` / `Esc` | Salir (guarda el resumen de la sesión) |

Opciones: `--camera N`, `--config archivo.yaml`, `--simulate`, `--log-level`.

## Calibración

Pulsa `c` y sigue tres fases (duraciones configurables):

1. **Ojos abiertos** (4 s): mira al frente sin cerrar los ojos.
2. **Ojos cerrados** (3 s): cierra los ojos con suavidad.
3. **Cabeza neutra** (3 s): mira al frente en tu postura natural.

Al terminar se calcula el umbral EAR personal y una referencia neutra de cabeza.
`r` vuelve a los valores por defecto. Sin calibración, se usa el umbral de la
configuración y los ángulos absolutos, que pueden tener sesgo.

## Sesiones y resultados

Con `session.log_events: true` (por defecto), en `sessions/`:

- `session_<fecha>_events.jsonl`: evento inicial, un evento por cambio de estado
  o de motivos con métricas y razones, y un resumen final.
- `session_<fecha>_summary.csv`: duración, frames, segundos por estado,
  parpadeos, bostezos y estado final.

No se guardan imágenes ni video. Todo el procesamiento es local.

## Configuración

La configuración vive en [`config/settings.yaml`](config/settings.yaml) y se
valida al arrancar. Variables de entorno (ver `.env.example`):

| Variable | Efecto |
|---|---|
| `DROWSINESS_CONFIG` | Ruta a otro archivo YAML |
| `DROWSINESS_CAMERA_INDEX` | Índice de cámara |
| `DROWSINESS_SOUND_ENABLED` | Activa/desactiva sonido |
| `DROWSINESS_LOG_EVENTS` | Activa/desactiva registro de sesión |
| `DROWSINESS_MODEL_PATH` | Ruta al modelo `face_landmarker.task` |

Precedencia: entorno → archivo indicado → `./config/settings.yaml` → defaults.

## Estructura

```text
driver-drowsiness/
├── app/                    # E/S y presentación (main, interface)
├── src/drowsiness/         # núcleo de detección, sin dependencia de la UI
├── tests/                  # 121 pruebas automatizadas
├── config/settings.yaml    # parámetros centralizados
├── docs/                   # arquitectura y algoritmos
├── scripts/                # run.py y download_model.py
├── .github/workflows/ci.yml
├── pyproject.toml
├── LICENSE / NOTICE
└── README.md
```

La lógica de detección no importa nada de `app/`: los algoritmos se ejecutan y
prueban sin cámara ni ventana.

## Documentación

| Documento | Contenido |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Capas, contratos, flujo por frame, estados y extensibilidad |
| [ALGORITHMS.md](docs/ALGORITHMS.md) | Fórmulas EAR/MAR/PERCLOS, pose, reglas y limitaciones |

## Calidad

```bash
pytest
ruff check .
mypy src app
```

- 121 pruebas, sin cámara ni pantalla (landmarks sintéticos).
- CI en GitHub Actions para Python 3.11 y 3.12: lint, tipos, tests y detector real.

## Privacidad

- Procesamiento 100 % local; sin telemetría ni red en ejecución.
- **No se almacenan ni transmiten imágenes ni video.**
- Solo métricas por sesión (JSONL/CSV), desactivables con `session.log_events: false`.

## Limitaciones conocidas

- Los umbrales son experimentales, no valores médicos universales.
- El PERCLOS implementado es un proxy por tiempo con ojos cerrados, no el P80 clínico.
- El MAR no se calibra por persona.
- La pose de cabeza asume una cámara pinhole con focal ≈ ancho de imagen.
- Iluminación, gafas, reflejos y oclusiones degradan los landmarks.
- MediaPipe limita Python (`<3.13`) y `numpy<2`.

## Roadmap

1. Validación con secuencias etiquetadas (sensibilidad/especificidad).
2. Cliente/servidor para captura remota, sin asumir cámara en el servidor.
3. Traducción de la documentación al inglés.

## Licencia

MIT. Ver [`LICENSE`](LICENSE) y [`NOTICE`](NOTICE) para atribuciones de
dependencias, modelo y referencias científicas.

## Contribuir

Antes de un PR ejecuta `pytest`, `ruff check .` y `mypy src app`. No se aceptan
datos personales ni imágenes de personas en el repositorio.
