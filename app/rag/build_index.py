from app.ingestion.loader import DocumentLoader
from app.ingestion.normalizer import clean_text
from app.ingestion.metadata import enrich_metadata
from app.ingestion.deduplicator import deduplicate_documents
from app.splitting.text_split import BaseSplitter
from app.embeddings.base import get_embeddings
from app.vectorstore.chroma import ChromaManager
from scripts.chroma.reset import reset_vectorstore
import logging

logger = logging.getLogger(__name__)


def build_index():
    loader = DocumentLoader()
    # Пытаемся загрузить из кэша
    docs = loader.load_processed()

    if docs:
        logger.info(f"Загружено {len(docs)} документов из кэша (data/processed).")
    else:
        logger.info("Кэш не найден. Загрузка и обработка документов из raw...")
        docs = loader.load_all()

        if not docs:
            return None

        # Предобработка документов
        for doc in docs:
            doc.page_content = clean_text(doc.page_content)
            doc = enrich_metadata(doc)

        docs = deduplicate_documents(docs)
        # Сохраняем в кэш для следующего раза
        loader.save_processed(docs)
        logger.success(f"Обработано и сохранено в кэш {len(docs)} документов.")

    splitter = BaseSplitter()
    splits = splitter.split(docs)

    embeddings = get_embeddings()
    manager = ChromaManager(embeddings)

    reset_vectorstore()

    vectorstore = manager.create_index(splits)

    return vectorstore
