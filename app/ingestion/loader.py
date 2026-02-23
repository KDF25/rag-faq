import os
import json
from typing import List
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from app.config import settings


class DocumentLoader:
    def __init__(
        self,
        raw_dir: str = settings.DATA_RAW_DIR,
        processed_dir: str = settings.DATA_PROCESSED_DIR,
    ):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.cache_file = os.path.join(self.processed_dir, "processed_docs.json")
        self.loaders = {
            ".pdf": DirectoryLoader(
                self.raw_dir, glob="**/*.pdf", loader_cls=PyPDFLoader
            ),
            ".txt": DirectoryLoader(
                self.raw_dir,
                glob="**/*.txt",
                loader_cls=TextLoader,
                loader_kwargs={"encoding": "utf-8"},
            ),
        }

    def load_all(self) -> List[Document]:
        documents = []
        for ext, loader in self.loaders.items():
            if os.path.exists(self.raw_dir):
                documents.extend(loader.load())
        return documents

    def save_processed(self, documents: List[Document]):
        """Сохраняет документы в JSON-кэш."""
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir)

        data = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in documents
        ]
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_processed(self) -> List[Document]:
        """Загружает документы из JSON-кэша."""
        if not os.path.exists(self.cache_file):
            return None

        with open(self.cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        return [
            Document(page_content=d["page_content"], metadata=d["metadata"])
            for d in data
        ]
