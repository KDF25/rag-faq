from app.config import settings
from typing import Optional


def get_retriever(
    vectorstore,
    k: int = settings.RETRIEVAL_K,
    fetch_k: int = settings.RETRIEVAL_FETCH_K,
    lang: Optional[str] = None,
    search_type: str = settings.RETRIEVAL_SEARCH_TYPE,
):
    """
    Универсальный ретривер. Тип поиска берется из конфига.
    """
    search_kwargs = {"k": k}

    if search_type == "mmr":
        search_kwargs["fetch_k"] = fetch_k

    if lang:
        search_kwargs["filter"] = {"lang": lang}

    return vectorstore.as_retriever(search_type=search_type, search_kwargs=search_kwargs)
