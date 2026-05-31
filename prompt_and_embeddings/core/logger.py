"""
logger.py -- Shared logging for prompt_and_embeddings.

Writes to console and to logs/search_service.log inside the prompt_and_embeddings
directory. Creates the logs folder if it does not exist.
"""
import logging
import sys
import os

# Directory for log files: prompt_and_embeddings/logs
_LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
_LOG_FILE = os.path.join(_LOGS_DIR, "search_service.log")


def get_logger(name: str):
    """Return a logger with console and file handlers. File is logs/search_service.log."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler: ensure logs directory exists, then add handler
        try:
            os.makedirs(_LOGS_DIR, exist_ok=True)
            file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError as e:
            # If we cannot create the file (e.g. permission), console-only logging
            sys.stderr.write("Could not create log file at %s: %s\n" % (_LOG_FILE, e))

    return logger