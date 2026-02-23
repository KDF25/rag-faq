import hashlib


def deduplicate_documents(documents):
    """Удаляет дубликаты документов на основе хеша контента."""
    seen_hashes = set()
    unique_docs = []

    for doc in documents:
        content_hash = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()
        if content_hash not in seen_hashes:
            seen_hashes.add(content_hash)
            unique_docs.append(doc)

    return unique_docs
