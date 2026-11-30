"""Structured logging configuration with sensitive credential redaction."""

import logging
import re
from typing import Any

_SENSITIVE_PATTERNS = [
    re.compile(r"(postgresql(?:\+\w+)?://[^:\s]+:)([^@\s]+)(@)", re.IGNORECASE),
    re.compile(
        r"((?:password|passwd|secret|token|api_key)\s*[=:]\s*)([^\s,;'\"]+)",
        re.IGNORECASE,
    ),
]


def redact_sensitive_text(text: str) -> str:
    """Mask database passwords, tokens, and secret assignments in log strings."""
    result = _SENSITIVE_PATTERNS[0].sub(r"\1***\3", text)
    result = _SENSITIVE_PATTERNS[1].sub(r"\1***", result)
    return result


class SensitiveDataFilter(logging.Filter):
    """Logging filter that scrubs credentials from formatted log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_sensitive_text(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                cleaned: list[Any] = [
                    redact_sensitive_text(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                ]
                record.args = tuple(cleaned)
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure root and application loggers with consistent format and redaction."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    handler.addFilter(SensitiveDataFilter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)
