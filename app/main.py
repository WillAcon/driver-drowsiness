"""Live application: camera loop, calibration, alerts and session recording."""

from __future__ import annotations

import argparse
import logging
import platform
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2

from drowsiness import __version__
from drowsiness.alert_manager import AlertManager
from drowsiness.calibration import CalibrationPhase, CalibrationSession
from drowsiness.camera import CameraError, CameraSource, OpenCVCamera
from drowsiness.config import ConfigError, Settings, load_settings
from drowsiness.drowsiness_detector import DrowsinessDetector
from drowsiness.eye_analyzer import EyeAnalyzer
from drowsiness.face_detector import (
    FaceDetector,
    FaceDetectorError,
    MediaPipeFaceDetector,
)
from drowsiness.head_pose import HeadPoseEstimator
from drowsiness.mouth_analyzer import MouthAnalyzer
from drowsiness.session_manager import SessionManager, SessionSummary
from drowsiness.types import DrowsinessReport, DrowsinessState, FaceLandmarks, HeadPose

from .interface import WINDOW_NAME, render_frame

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_FAILURES = 60


class FpsMeter:
    """Exponentially smoothed frames-per-second estimate."""

    def __init__(self, alpha: float = 0.9) -> None:
        self._alpha = alpha
        self._last: float | None = None
        self._fps = 0.0

    def tick(self, now: float) -> float:
        if self._last is None:
            self._last = now
            return 0.0
        dt = now - self._last
        self._last = now
        if dt <= 0:
            return self._fps
        instant = 1.0 / dt
        if self._fps == 0.0:
            self._fps = instant
        else:
            self._fps = self._alpha * self._fps + (1.0 - self._alpha) * instant
        return self._fps


class Application:
    """Glue between camera, detection core, alerts and session recorder."""

    def __init__(
        self,
        settings: Settings,
        camera: CameraSource,
        detector: FaceDetector,
        simulate: bool = False,
    ) -> None:
        self._settings = settings
        self._camera = camera
        self._face_detector = detector

        detection = settings.detection
        self._eye = EyeAnalyzer(detection.ear_threshold)
        self._mouth = MouthAnalyzer(detection.mar_threshold, detection.yawn_min_seconds)
        self._head = HeadPoseEstimator(smoothing=0.4)
        self._evaluator = DrowsinessDetector(detection, settings.head_pose)
        self._alerts = AlertManager(settings.alerts)
        self._session = self._new_session()
        self._fps = FpsMeter()

        self._calibration: CalibrationSession | None = None
        self._previous_reference: HeadPose | None = None
        self._simulated = simulate

    def run(self) -> int:
        self._session.start()
        logger.info("Sesión iniciada: %s", self._session.session_id)
        logger.info("Listo. 'c' calibra, 's' simula, 'q' sale.")

        failures = 0
        exit_code = 0
        try:
            while True:
                frame = self._camera.read()
                if frame is None:
                    failures += 1
                    if failures >= MAX_CONSECUTIVE_FAILURES:
                        logger.error("La cámara dejó de entregar frames (%d fallos).", failures)
                        exit_code = 1
                        break
                    continue
                failures = 0

                now = time.perf_counter()
                landmarks = self._face_detector.detect(frame, now)
                report = self._process(landmarks, frame.shape, now)
                fps = self._fps.tick(now)

                view = render_frame(
                    frame,
                    landmarks,
                    fps=fps,
                    report=report,
                    threshold=self._eye.threshold,
                    calibration_text=self._calibration_text(now),
                    simulated=self._simulated,
                )
                try:
                    cv2.imshow(WINDOW_NAME, view)
                except cv2.error as exc:
                    logger.error(
                        "No se pudo mostrar la ventana (¿entorno sin pantalla?): %s", exc
                    )
                    exit_code = 3
                    break

                key = cv2.waitKey(1) & 0xFF
                if not self._handle_key(key, now):
                    break
        except KeyboardInterrupt:
            logger.info("Interrumpido por el usuario.")
        finally:
            summary = self.close()
            if summary is not None:
                self._log_summary(summary)
        return exit_code

    def close(self) -> SessionSummary | None:
        """Stop calibration, finalize the session and release the alert player."""
        if self._calibration is not None:
            self._cancel_calibration()
        summary = self._session.close()
        self._alerts.close()
        return summary

    def _process(
        self,
        landmarks: FaceLandmarks | None,
        frame_shape: tuple[int, ...],
        now: float,
    ) -> DrowsinessReport:
        eye_metrics = None
        mouth_metrics = None
        pose = None

        if landmarks is not None:
            eye_metrics = self._eye.analyze(landmarks.points)
            mouth_metrics = self._mouth.update(landmarks.points, now)
            pose = self._head.estimate(landmarks.points, frame_shape)
        else:
            self._mouth.interrupt()
            self._head.reset()

        report = self._evaluator.update(eye_metrics, mouth_metrics, pose, now)

        if self._calibration is not None:
            phase = self._calibration.update(
                now,
                ear=eye_metrics.ear if eye_metrics is not None else None,
                pose=pose if landmarks is not None else None,
            )
            if phase is CalibrationPhase.DONE:
                self._finish_calibration()
            return report

        if self._simulated:
            report = replace(
                report,
                state=DrowsinessState.DROWSY,
                reasons=("simulation",),
            )

        self._alerts.process(report)
        self._session.log(report)
        return report

    def _begin_calibration(self, now: float) -> None:
        if self._calibration is not None:
            self._cancel_calibration()
            return

        config = self._settings.detection.calibration
        if not config.enabled:
            logger.info("La calibración está deshabilitada en la configuración.")
            return

        self._previous_reference = self._head.reference
        self._head.set_reference(None)
        self._head.reset()
        self._calibration = CalibrationSession(
            open_seconds=config.open_seconds,
            closed_seconds=config.closed_seconds,
            neutral_seconds=config.neutral_seconds,
        )
        self._calibration.start(now)
        logger.info(
            "Calibración iniciada: abre los ojos (%.0fs), ciérralos (%.0fs) y "
            "mantén la cabeza neutra (%.0fs).",
            config.open_seconds,
            config.closed_seconds,
            config.neutral_seconds,
        )

    def _finish_calibration(self) -> None:
        session = self._calibration
        self._calibration = None
        if session is None:
            return
        try:
            result = session.result()
            threshold = self._eye.calibrate(
                result.open_ear_samples, result.closed_ear_samples
            )
            self._head.set_reference(CalibrationSession.neutral_pose(result))
            logger.info("Calibración completada. Umbral EAR: %.3f", threshold)
        except ValueError as exc:
            logger.warning("Calibración descartada: %s", exc)
            self._head.set_reference(self._previous_reference)
        finally:
            self._previous_reference = None
            self._evaluator.reset()

    def _cancel_calibration(self) -> None:
        if self._calibration is not None:
            self._calibration.cancel()
            self._calibration = None
            logger.info("Calibración cancelada.")
        self._head.set_reference(self._previous_reference)
        self._previous_reference = None
        self._evaluator.reset()

    def _calibration_text(self, now: float) -> str | None:
        if self._calibration is None:
            return None
        remaining = self._calibration.remaining(now)
        phase = self._calibration.phase
        if phase is CalibrationPhase.OPEN:
            return f"Calibracion 1/3: ojos ABIERTOS ({remaining:.1f}s)"
        if phase is CalibrationPhase.CLOSED:
            return f"Calibracion 2/3: ojos CERRADOS ({remaining:.1f}s)"
        if phase is CalibrationPhase.NEUTRAL:
            return f"Calibracion 3/3: cabeza neutra ({remaining:.1f}s)"
        return None

    def _handle_key(self, key: int, now: float) -> bool:
        if key in (ord("q"), 27):
            return False
        if key == ord("c"):
            self._begin_calibration(now)
        elif key == ord("r"):
            self._eye.set_threshold(self._settings.detection.ear_threshold)
            self._head.set_reference(None)
            self._head.reset()
            self._evaluator.reset()
            logger.info("Calibración restablecida a los valores por defecto.")
        elif key == ord("s"):
            self._simulated = not self._simulated
            logger.info("Simulación %s", "activada" if self._simulated else "desactivada")
        elif key == ord("n"):
            self._rotate_session()
        return True

    def _rotate_session(self) -> None:
        summary = self._session.close()
        if summary is not None:
            self._log_summary(summary)
        self._session = self._new_session()
        self._session.start()
        self._evaluator.reset()
        logger.info("Nueva sesión: %s", self._session.session_id)

    def _new_session(self) -> SessionManager:
        metadata = {
            "app_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "camera_index": self._settings.camera.index,
        }
        return SessionManager(self._settings.session, metadata)

    def _log_summary(self, summary: SessionSummary) -> None:
        seconds = ", ".join(
            f"{state.value}={summary.state_seconds(state):.1f}s"
            for state in DrowsinessState
        )
        logger.info(
            "Resumen sesión %s: %.1fs, %d frames, %s, parpadeos=%d, bostezos=%d, "
            "estado final=%s",
            summary.session_id,
            summary.duration_seconds,
            summary.frames,
            seconds,
            summary.blink_count,
            summary.yawn_count,
            summary.final_state.value,
        )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="driver-drowsiness",
        description="Detección experimental de somnolencia en conductores.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Ruta al archivo YAML (por defecto config/settings.yaml).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Índice de cámara; sobrescribe la configuración.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Nivel de logging.",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Arranca en modo simulación (somnolencia forzada).",
    )
    return parser.parse_args(argv)


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the live application. Returns a process exit code."""
    args = _parse_args(argv)
    _setup_logging(args.log_level)

    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        logger.error("Configuración inválida: %s", exc)
        return 2

    if args.camera is not None:
        settings = replace(settings, camera=replace(settings.camera, index=args.camera))

    logger.info("Configuración: %s", settings.source_path or "valores por defecto")

    try:
        camera = OpenCVCamera(settings.camera)
    except CameraError as exc:
        logger.error("%s", exc)
        return 2

    try:
        detector = MediaPipeFaceDetector(settings.detection.model_path)
    except (ImportError, FaceDetectorError, RuntimeError) as exc:
        logger.error("No se pudo inicializar el detector facial: %s", exc)
        camera.release()
        return 2

    app = Application(settings, camera, detector, simulate=args.simulate)
    try:
        return app.run()
    finally:
        detector.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
