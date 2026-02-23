from langchain_chroma import Chroma
from app.config import settings


class ChromaManager:
    def __init__(self, embedding_function):
        self.embedding_function = embedding_function
        self.persist_directory = settings.CHROMA_DB_DIR

    def get_vectorstore(self):
        return Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embedding_function,
        )

    def create_index(self, documents):
        return Chroma.from_documents(
            documents=documents,
            embedding=self.embedding_function,
            persist_directory=self.persist_directory,
        )
