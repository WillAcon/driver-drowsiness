from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from app.main import Application
from drowsiness.calibration import CalibrationSession
from drowsiness.config import (
    AlertConfig,
    SessionConfig,
    load_settings,
)
from drowsiness.face_detector import NullFaceDetector
from drowsiness.types import DrowsinessState, HeadPose


class DummyCamera:
    @property
    def is_open(self) -> bool:
        return True

    def read(self) -> np.ndarray | None:
        return None

    def release(self) -> None:
        return None


@pytest.fixture()
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("drowsiness.alert_manager.SystemSoundPlayer", lambda: _NullPlayer())
    base = load_settings(env={})
    return replace(
        base,
        session=SessionConfig(log_events=True, output_dir=tmp_path),
        alerts=AlertConfig(enabled=False, sound_enabled=False),
    )


class _NullPlayer:
    def play(self) -> None:
        return None

    def close(self) -> None:
        return None


def test_process_reports_unknown_without_face(settings) -> None:  # type: ignore[no-untyped-def]
    app = Application(settings, DummyCamera(), NullFaceDetector())
    app._session.start()

    report = app._process(None, (720, 1280), 0.0)

    assert report.state is DrowsinessState.UNKNOWN
    app.close()


def test_simulation_forces_drowsy_state(settings) -> None:  # type: ignore[no-untyped-def]
    app = Application(settings, DummyCamera(), NullFaceDetector())
    app._session.start()
    app._handle_key(ord("s"), 0.0)

    report = app._process(None, (720, 1280), 0.1)

    assert report.state is DrowsinessState.DROWSY
    assert report.reasons == ("simulation",)
    summary = app.close()
    assert summary is not None
    assert summary.frames == 1


def test_calibration_updates_threshold_and_reference(settings) -> None:  # type: ignore[no-untyped-def]
    app = Application(settings, DummyCamera(), NullFaceDetector())
    session = CalibrationSession(open_seconds=0.5, closed_seconds=0.5, neutral_seconds=0.5)
    session.start(0.0)

    timestamp = 0.0
    while timestamp < 0.5:
        session.update(timestamp, ear=0.30, pose=HeadPose(0.0, 20.0, 0.0))
        timestamp += 0.01
    while timestamp < 1.0:
        session.update(timestamp, ear=0.10, pose=HeadPose(0.0, 20.0, 0.0))
        timestamp += 0.01
    while timestamp < 1.5:
        session.update(timestamp, pose=HeadPose(0.0, 20.0, 0.0))
        timestamp += 0.01
    session.update(1.5)

    app._calibration = session
    app._finish_calibration()

    assert app._eye.threshold == pytest.approx(0.20)
    reference = app._head.reference
    assert reference is not None
    assert reference.pitch == pytest.approx(20.0)
    app.close()


def test_new_session_rotates_files(settings) -> None:  # type: ignore[no-untyped-def]
    app = Application(settings, DummyCamera(), NullFaceDetector())
    app._session.start()
    app._process(None, (720, 1280), 0.0)
    first_id = app._session.session_id

    app._handle_key(ord("n"), 0.1)
    second_id = app._session.session_id
    app._process(None, (720, 1280), 0.2)
    summary = app.close()

    assert first_id != second_id
    assert summary is not None
    files = sorted(path.name for path in Path(settings.session.output_dir).iterdir())
    assert len(files) >= 4
