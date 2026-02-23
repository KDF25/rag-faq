from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_core.embeddings import Embeddings
from app.config import settings
import threading

_embeddings_instance = None
_lock = threading.Lock()


class PrefixedEmbeddings(Embeddings):
    """
    Singleton-обертка над HuggingFaceEmbeddings с префиксами для query/document.
    Модель загружается один раз и переиспользуется.
    """

    def __new__(cls, model_name: str = settings.EMBEDDING_MODEL):
        global _embeddings_instance
        if _embeddings_instance is None:
            with _lock:
                if _embeddings_instance is None:
                    instance = super().__new__(cls)
                    instance._initialize(model_name)
                    _embeddings_instance = instance
        return _embeddings_instance

    def _initialize(self, model_name: str):
        if settings.EMBEDDING_TYPE == "openai":
            self.base = OpenAIEmbeddings(
                model=settings.EMBEDDING_MODEL,
                openai_api_key=settings.OPENAI_API_KEY,
            )
            # OpenAI не требует специфичных префиксов для E5, но мы можем оставить их пустыми или адаптировать
            self.query_prefix = ""
            self.doc_prefix = ""
        else:
            self.base = HuggingFaceEmbeddings(model_name=model_name)
            self.query_prefix = "search_query: "
            self.doc_prefix = "search_document: "

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed_texts = [self.doc_prefix + text for text in texts]
        return self.base.embed_documents(prefixed_texts)

    def embed_query(self, text: str) -> list[float]:
        return self.base.embed_query(self.query_prefix + text)


def get_embeddings() -> PrefixedEmbeddings:
    """Возвращает singleton-экземпляр эмбеддингов."""
    return PrefixedEmbeddings()
