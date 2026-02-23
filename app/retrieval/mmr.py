from app.config import settings
from typing import Optional


def get_mmr_retriever(
    vectorstore,
    k=settings.RETRIEVAL_K,
    fetch_k=settings.RETRIEVAL_FETCH_K,
    lang: Optional[str] = None,
    search_type: str = "similarity",  # "similarity" для скорости, "mmr" для разнообразия
):
    """
    Создаёт ретривер. Используйте search_type="similarity" для максимальной скорости.
    """
    search_kwargs = {"k": k}
    
    if search_type == "mmr":
        search_kwargs["fetch_k"] = fetch_k

    if lang:
        search_kwargs["filter"] = {"lang": lang}

    return vectorstore.as_retriever(search_type=search_type, search_kwargs=search_kwargs)
