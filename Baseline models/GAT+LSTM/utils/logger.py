"""Configure console logs for the main process and data loader workers."""

import logging
import multiprocessing
import sys


def get_logger(name: str = "GAT+LSTM", level: int = logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    stream_handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler)]
    if len(stream_handlers) > 1:
        for h in stream_handlers[1:]:
            logger.removeHandler(h)

    # Restrict console logging to the main process to
    # avoid duplicate messages from data loader workers.
    if multiprocessing.current_process().name == "MainProcess":
        if not any(not isinstance(h, logging.NullHandler) for h in logger.handlers):
            ch = logging.StreamHandler(stream=sys.stdout)
            ch.setLevel(level)
            ch.setFormatter(
                logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            )
            logger.addHandler(ch)
        return logger
    else:
        for h in list(logger.handlers):
            if not isinstance(h, logging.NullHandler):
                logger.removeHandler(h)
        if not any(isinstance(h, logging.NullHandler) for h in logger.handlers):
            logger.addHandler(logging.NullHandler())
        return logger
