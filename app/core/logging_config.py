import logging
from pathlib import Path

from app.core.config import settings


class DemoNoiseFilter(logging.Filter):
    """Suppresses repetitive demo noise while keeping operational logs visible."""

    _blocked_markers: tuple[str, ...] = (
        "[FEATURE]",
        "[FEATURES]",
        "[RELIABILITY]",
        "[BATCH]",
        "[STATS]",
        "[ALERT_DEBUG]",
        "[SAMPLE]",
        "EVENT_WRITER",
        "Loaded direct mapping",
        "probe model_xgboost",
        "probe label_encoder",
        "exists=False",
        "CYCLE",
        "Connexion SQL Server",
        "Buffer vidé",
        "STATS VALIDATION",
        "STATS CACHE",
        "STATS ML",
        "[SCENARIO_RUNNER] Scénario non disponible",
        "Cycle",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()

        if "t_reliability" in message:
            return False

        if any(marker in message for marker in self._blocked_markers):
            return False

        return True


def _has_file_handler(logger: logging.Logger, target_path: Path) -> bool:
    target = str(target_path.resolve())
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            if str(Path(handler.baseFilename).resolve()) == target:
                return True
    return False


def configure_logging() -> None:
    """Configure project logging once at application startup."""
    app_logger = logging.getLogger("app")
    app_logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    log_files = [
        Path(settings.LOG_FILE_PATH),
        Path(settings.VALIDATION_LOG_PATH),
        Path(settings.FEATURES_LOG_PATH),
    ]

    for log_file in log_files:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if not _has_file_handler(app_logger, log_file):
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            file_handler.addFilter(DemoNoiseFilter())
            app_logger.addHandler(file_handler)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        stream_handler.addFilter(DemoNoiseFilter())
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(stream_handler)
