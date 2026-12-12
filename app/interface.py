"""OpenCV drawing of the mesh, the HUD panel and the alert banner."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from drowsiness.landmarks import LEFT_EYE, RIGHT_EYE
from drowsiness.types import DrowsinessReport, DrowsinessState, FaceLandmarks

WINDOW_NAME = "Driver Drowsiness Detector"

Color = tuple[int, int, int]

_MESH_COLOR = (0, 210, 120)
_LEFT_EYE_COLOR = (0, 255, 255)
_RIGHT_EYE_COLOR = (255, 0, 255)
_WHITE = (235, 235, 235)
_GRAY = (175, 175, 175)
_YELLOW = (0, 220, 255)
_RED = (0, 0, 255)
_GREEN = (0, 210, 0)
_ORANGE = (0, 165, 255)

_STATE_COLORS = {
    DrowsinessState.NORMAL: _GREEN,
    DrowsinessState.WARNING: _ORANGE,
    DrowsinessState.DROWSY: _RED,
    DrowsinessState.UNKNOWN: _GRAY,
}

# Human-readable, ASCII-safe labels for the detector reason codes.
_REASON_LABELS = {
    "eye_closure": "cierre ocular",
    "perclos_warning": "PERCLOS elevado",
    "perclos_drowsy": "PERCLOS alto",
    "yawn": "bostezo",
    "head_down": "cabeceo",
    "no_face": "sin rostro",
    "face_lost": "rostro perdido",
    "simulation": "simulacion",
}


def _format_reasons(reasons: tuple[str, ...]) -> str:
    if not reasons:
        return "senal no especificada"
    return " + ".join(_REASON_LABELS.get(reason, reason) for reason in reasons)


def _to_pixels(landmarks: FaceLandmarks, width: int, height: int) -> NDArray[np.int32]:
    scaled = np.column_stack(
        (landmarks.points[:, 0] * width, landmarks.points[:, 1] * height)
    )
    return np.round(scaled).astype(np.int32)


def draw_landmarks(frame: NDArray[np.uint8], landmarks: FaceLandmarks) -> None:
    """Draw the full mesh and highlight both eyes (in place)."""
    height, width = frame.shape[:2]
    pixels = _to_pixels(landmarks, width, height)

    for x, y in pixels:
        cv2.circle(frame, (int(x), int(y)), 1, _MESH_COLOR, -1)

    for indices, color in (
        (LEFT_EYE, _LEFT_EYE_COLOR),
        (RIGHT_EYE, _RIGHT_EYE_COLOR),
    ):
        if max(indices) >= len(pixels):
            continue
        polygon = pixels[list(indices)]
        cv2.polylines(frame, [polygon], True, color, 2)


def _build_lines(
    *,
    fps: float,
    face_found: bool,
    report: DrowsinessReport | None,
    threshold: float,
    calibration_text: str | None,
    simulated: bool,
) -> list[tuple[str, Color]]:
    lines: list[tuple[str, Color]] = [
        (f"FPS: {fps:4.1f}", _WHITE),
        (
            "Rostro: detectado" if face_found else "Rostro: no detectado",
            _GREEN if face_found else _ORANGE,
        ),
    ]

    if calibration_text is not None:
        lines.append((calibration_text, _YELLOW))
    elif report is not None:
        lines.append((f"Estado: {report.state.value}", _STATE_COLORS[report.state]))
        if report.state is not DrowsinessState.NORMAL:
            lines.append(
                (
                    f"Motivo: {_format_reasons(report.reasons)}",
                    _STATE_COLORS[report.state],
                )
            )

    if report is not None:
        if report.ear is not None:
            lines.append((f"EAR: {report.ear:.3f}  (umbral {threshold:.3f})", _WHITE))
        lines.append((f"PERCLOS: {report.perclos * 100.0:5.1f} %", _WHITE))
        lines.append((f"Cierre ocular: {report.eye_closed_seconds:4.1f} s", _WHITE))
        lines.append(
            (
                f"Parpadeos: {report.blink_count}  ({report.blink_rate:.1f}/min)",
                _WHITE,
            )
        )
        lines.append((f"Bostezos: {report.yawn_count}", _WHITE))
        if report.pitch is not None and report.yaw is not None:
            lines.append(
                (
                    f"Cabeza: pitch {report.pitch:+.0f} deg  yaw {report.yaw:+.0f} deg",
                    _WHITE,
                )
            )

    if simulated:
        lines.append(("SIMULACION: somnolencia forzada", _RED))
    lines.append(("c calibrar | r reiniciar | s simular | n sesion | q salir", _GRAY))
    return lines


def draw_hud(
    frame: NDArray[np.uint8],
    lines: list[tuple[str, Color]],
) -> None:
    """Draw the status panel (in place)."""
    width = frame.shape[1]
    panel_width = min(560, width - 20)
    panel_height = 18 + 22 * len(lines)
    cv2.rectangle(frame, (10, 10), (10 + panel_width, 10 + panel_height), (25, 25, 25), -1)
    cv2.rectangle(frame, (10, 10), (10 + panel_width, 10 + panel_height), (90, 90, 90), 1)

    y = 30
    for text, color in lines:
        cv2.putText(
            frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )
        y += 22


def draw_alert_banner(frame: NDArray[np.uint8]) -> None:
    """Draw the drowsiness banner at the bottom (in place)."""
    height, width = frame.shape[:2]
    text = "ALERTA: SOMNOLENCIA DETECTADA"
    (text_width, text_height), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
    )
    x1 = max(0, (width - text_width) // 2 - 20)
    x2 = min(width, x1 + text_width + 40)
    y2 = height - 15
    y1 = y2 - text_height - 24
    cv2.rectangle(frame, (x1, y1), (x2, y2), _RED, -1)
    cv2.putText(
        frame,
        text,
        (x1 + 20, y2 - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        _WHITE,
        2,
        cv2.LINE_AA,
    )


def render_frame(
    frame: NDArray[np.uint8],
    landmarks: FaceLandmarks | None,
    *,
    fps: float,
    report: DrowsinessReport | None = None,
    threshold: float = 0.21,
    calibration_text: str | None = None,
    simulated: bool = False,
) -> NDArray[np.uint8]:
    """Return a copy of ``frame`` with the mesh, HUD and alerts drawn on top."""
    output = frame.copy()
    if landmarks is not None:
        draw_landmarks(output, landmarks)

    lines = _build_lines(
        fps=fps,
        face_found=landmarks is not None,
        report=report,
        threshold=threshold,
        calibration_text=calibration_text,
        simulated=simulated,
    )
    draw_hud(output, lines)

    if report is not None and report.state is DrowsinessState.DROWSY and calibration_text is None:
        draw_alert_banner(output)
    return output
