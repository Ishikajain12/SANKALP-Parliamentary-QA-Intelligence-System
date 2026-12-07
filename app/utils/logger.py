"""Consistent application logging."""
from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    """Return a logger with a predictable, non-duplicated console handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
