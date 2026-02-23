import os
import shutil
import logging
import sys
from pathlib import Path
from app.config import settings
from app.utils.logging import setup_logging

# Добавляем корень проекта для импортов
sys.path.append(str(Path(__file__).resolve().parents[2]))
logger = logging.getLogger(__name__)


def reset_vectorstore():
    """Полная очистка папки с векторной базой данных и кэша обработанных документов."""
    # Очистка векторной базы
    db_path = settings.CHROMA_DB_DIR
    if os.path.exists(db_path):
        try:
            shutil.rmtree(db_path)
            logger.info(f"Векторная база по пути {db_path} успешно удалена.")
        except Exception as e:
            logger.error(f"Ошибка при удалении базы: {e}")
    else:
        logger.warning(f"Путь {db_path} не существует.")

    # Очистка кэша обработанных документов
    processed_path = settings.DATA_PROCESSED_DIR
    if os.path.exists(processed_path):
        try:
            shutil.rmtree(processed_path)
            logger.info(
                f"Кэш обработанных документов по пути {processed_path} успешно удален."
            )
        except Exception as e:
            logger.error(f"Ошибка при удалении кэша: {e}")
    else:
        logger.warning(f"Путь {processed_path} не существует.")


if __name__ == "__main__":
    setup_logging()
    reset_vectorstore()
