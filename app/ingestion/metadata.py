import os
import re


def enrich_metadata(doc):
    """Добавляет расширенные метаданные к документу."""
    source = doc.metadata.get("source", "")
    if source:
        doc.metadata["filename"] = os.path.basename(source)
        doc.metadata["extension"] = os.path.splitext(source)[1]

    # Извлечение языка из заголовка FAQ (LANG: RU/EN/UZ)
    content = doc.page_content
    lang_match = re.search(
        r"^LANG:\s*(RU|EN|UZ)", content, re.MULTILINE | re.IGNORECASE
    )
    if lang_match:
        doc.metadata["lang"] = lang_match.group(1).upper()
    else:
        # Попытка определить язык по имени файла (ru.txt, en.txt, uz.txt)
        filename = doc.metadata.get("filename", "")
        if "ru" in filename.lower():
            doc.metadata["lang"] = "RU"
        elif "en" in filename.lower():
            doc.metadata["lang"] = "EN"
        elif "uz" in filename.lower():
            doc.metadata["lang"] = "UZ"

    return doc
