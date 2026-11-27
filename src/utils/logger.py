"""Shared logger: prints to the terminal AND writes to logs/pipeline.log."""
import logging
import os
import sys
from logging.handlers import RotatingFileHandler

from src.utils.config import OUTPUT_ROOT

LOG_DIR = OUTPUT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "pipeline.log"

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:            # already configured -> don't add duplicate handlers
        return logger
    logger.setLevel(logging.INFO)

    console = logging.StreamHandler(sys.stdout)
    # LOG_FORMAT=json (production containers): print the bare message, so JSON request logs stay valid JSON
    # and CloudWatch metric filters such as { $.status >= 500 } can read them.
    json_mode = os.getenv("LOG_FORMAT", "text").lower() == "json"
    console.setFormatter(logging.Formatter("%(message)s" if json_mode else _FORMAT))
    logger.addHandler(console)

    file_handler = RotatingFileHandler(LOG_FILE, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger
