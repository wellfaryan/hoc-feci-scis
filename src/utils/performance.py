from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from time import perf_counter


logger = logging.getLogger("forecast.performance")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )
    )
    logger.addHandler(handler)


@contextmanager
def track_performance(stage: str):

    started = perf_counter()

    logger.info(
        "[PERF] START | stage=%s",
        stage,
    )

    try:
        yield

    except Exception:
        logger.exception(
            "[PERF] FAILED | stage=%s",
            stage,
        )
        raise

    finally:
        elapsed = perf_counter() - started

        logger.info(
            "[PERF] END | stage=%s | elapsed=%.3fs",
            stage,
            elapsed,
        )
