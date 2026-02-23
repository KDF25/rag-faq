from app.embeddings.base import PrefixedEmbeddings


class E5Embeddings(PrefixedEmbeddings):
    """Реализация Multilingual-E5 эмбеддингов."""

    def __init__(self):
        super().__init__(model_name="intfloat/multilingual-e5-large")
