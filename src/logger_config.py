import logging
from pathlib import Path
from src.config import LOG_PATH

def setup_logger():
    LOG_PATH.mkdir(exist_ok=True)

    log_file = LOG_PATH / "projeto.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    return logging.getLogger(__name__)