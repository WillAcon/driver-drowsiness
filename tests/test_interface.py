from __future__ import annotations

import numpy as np
import pytest

from app.interface import _build_lines, render_frame
from drowsiness.types import DrowsinessReport, DrowsinessState


def report(
    state: DrowsinessState,
    reasons: tuple[str, ...] = ("eye_closure",),
) -> DrowsinessReport:
    return DrowsinessReport(
        timestamp=1.0,
        state=state,
        reasons=reasons,
        state_duration=2.0,
        face_detected=True,
        ear=0.17,
        perclos=0.42,
        eye_closed_seconds=2.3,
        blink_count=14,
        blink_rate=12.5,
        mar=0.22,
        yawn_count=2,
        yaw=-3.0,
        pitch=18.0,
    )


def hud_texts(report_value: DrowsinessReport, *, calibration_text: str | None = None) -> list[str]:
    lines = _build_lines(
        fps=30.0,
        face_found=True,
        report=report_value,
        threshold=0.21,
        calibration_text=calibration_text,
        simulated=False,
    )
    return [text for text, _ in lines]


@pytest.mark.parametrize(
    ("reasons", "expected"),
    [
        (("yawn",), "Motivo: bostezo"),
        (("head_down",), "Motivo: cabeceo"),
        (("perclos_warning",), "Motivo: PERCLOS elevado"),
        (("perclos_drowsy",), "Motivo: PERCLOS alto"),
        (("eye_closure",), "Motivo: cierre ocular"),
        (("yawn", "perclos_warning"), "Motivo: bostezo + PERCLOS elevado"),
    ],
)
def test_warning_shows_its_reason(
    reasons: tuple[str, ...], expected: str
) -> None:
    texts = hud_texts(report(DrowsinessState.WARNING, reasons))

    assert expected in texts


def test_drowsy_shows_its_reason() -> None:
    texts = hud_texts(report(DrowsinessState.DROWSY, ("eye_closure", "perclos_drowsy")))

    assert "Estado: DROWSY" in texts
    assert "Motivo: cierre ocular + PERCLOS alto" in texts


def test_normal_does_not_show_reason() -> None:
    texts = hud_texts(report(DrowsinessState.NORMAL, ()))

    assert not any(text.startswith("Motivo:") for text in texts)


def test_calibration_hides_reason() -> None:
    texts = hud_texts(
        report(DrowsinessState.WARNING, ("yawn",)),
        calibration_text="Calibracion 2/3: ojos CERRADOS (2.5s)",
    )

    assert not any(text.startswith("Motivo:") for text in texts)


def test_unknown_reason_is_shown_verbatim() -> None:
    texts = hud_texts(report(DrowsinessState.WARNING, ("custom_reason",)))

    assert "Motivo: custom_reason" in texts


def test_reason_text_is_ascii_safe() -> None:
    reasons = (
        "eye_closure",
        "perclos_warning",
        "perclos_drowsy",
        "yawn",
        "head_down",
        "no_face",
        "face_lost",
        "simulation",
    )

    for text in hud_texts(report(DrowsinessState.WARNING, reasons)):
        assert text.isascii()


def test_hud_text_is_ascii_safe() -> None:
    lines = _build_lines(
        fps=29.7,
        face_found=True,
        report=report(DrowsinessState.DROWSY),
        threshold=0.21,
        calibration_text="Calibracion 1/3: ojos ABIERTOS (2.5s)",
        simulated=True,
    )

    assert all(text.isascii() for text, _ in lines)


def test_render_does_not_modify_input_frame() -> None:
    frame = np.zeros((120, 240, 3), dtype=np.uint8)
    original = frame.copy()

    output = render_frame(frame, None, fps=30.0)

    assert output.shape == frame.shape
    np.testing.assert_array_equal(frame, original)


def test_drowsy_report_draws_alert_banner() -> None:
    frame = np.full((240, 480, 3), 255, dtype=np.uint8)

    output = render_frame(frame, None, fps=30.0, report=report(DrowsinessState.DROWSY))

    red_mask = (output[:, :, 2] > 200) & (output[:, :, 1] < 60) & (output[:, :, 0] < 60)
    assert int(red_mask.sum()) > 0


def test_normal_report_has_no_banner() -> None:
    frame = np.full((240, 480, 3), 255, dtype=np.uint8)

    output = render_frame(frame, None, fps=30.0, report=report(DrowsinessState.NORMAL))

    red_mask = (output[:, :, 2] > 200) & (output[:, :, 1] < 60) & (output[:, :, 0] < 60)
    assert int(red_mask.sum()) == 0


def test_calibration_hides_alert_banner() -> None:
    frame = np.full((240, 480, 3), 255, dtype=np.uint8)

    output = render_frame(
        frame,
        None,
        fps=30.0,
        report=report(DrowsinessState.DROWSY),
        calibration_text="Calibracion 2/3: ojos CERRADOS",
    )

    red_mask = (output[:, :, 2] > 200) & (output[:, :, 1] < 60) & (output[:, :, 0] < 60)
    assert int(red_mask.sum()) == 0


@pytest.mark.parametrize("state", list(DrowsinessState))
def test_all_states_render(state: DrowsinessState) -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    output = render_frame(frame, None, fps=10.0, report=report(state))

    assert output.shape == frame.shape
