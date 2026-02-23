from app.rag.build_index import build_index
from app.utils.logging import setup_logging
import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    setup_logging()
    logger.info("Собираем индекс из локальных файлов...")
    build_index()
    logger.success("Готово.")
