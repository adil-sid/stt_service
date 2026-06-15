# ──────────────────────────────────────────────────────────────
# app/core/logger.py — Structured Logging Setup
# Configures structured JSON logging via the structlog library.
# Provides:
#   • configure_logging() — one-time initialisation of the
#     structlog processor pipeline (timestamping, log level,
#     JSON rendering).
#   • get_logger(name)    — returns a bound logger for the
#     given module or component name.
#   • log_extra(**kw)     — helper to attach arbitrary key-value
#     context to a log event without cluttering call sites.
# ──────────────────────────────────────────────────────────────

"""Structured logging setup."""

import logging
import sys
from typing import Any

import structlog


def configure_logging(log_level: str = "INFO") -> None:
    """Configure stdlib and structlog for JSON logs."""

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, log_level.upper(), logging.INFO),
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level.upper(), logging.INFO)
        ),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a structured logger bound to a module or component name."""

    return structlog.get_logger(name)


def log_extra(**kwargs: Any) -> dict[str, Any]:
    """Make typed structured logging extras easier to reuse."""

    return kwargs
