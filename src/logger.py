"""
src/logger.py — Centralised structured logging configuration.

Rationale: loguru provides structured, levelled, coloured output and easy
file rotation without the boilerplate of the stdlib logging module.
All other modules import `logger` from here to ensure a single sink.
"""

import sys
from loguru import logger


def configure_logging(level: str = "INFO") -> None:
    """Configure loguru with a structured format to stdout.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    """
    # Remove default handler so we control the format exactly
    logger.remove()
    logger.add(
        sys.stdout,
        level=level.upper(),
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        colorize=True,
        backtrace=True,   # Full tracebacks on exceptions
        diagnose=True,    # Variable values in tracebacks (disable in prod if data is sensitive)
    )
    logger.add(
        "logs/rag_app.log",
        level="DEBUG",
        rotation="50 MB",   # Rotate to keep disk usage bounded
        retention="10 days",
        compression="gz",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} — {message}",
        colorize=False,
        backtrace=True,
        diagnose=False,     # Do NOT log variable values to disk (may contain PII)
    )


# Call immediately on import so every module gets the configured logger
configure_logging()

__all__ = ["logger", "configure_logging"]
