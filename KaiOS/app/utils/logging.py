import logging
from ..config import settings

def setup_logging():
    lvl = getattr(logging, settings.kaios_log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=lvl,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
