import os


def format_docs_with_metadata(docs):
    formatted = []
    for doc in docs:
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", "")
        header = f"Файл: {source}" + (f" | Стр: {page}" if page else "")
        formatted.append(f"{header}\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(formatted)
