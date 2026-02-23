import re


def clean_text(text: str) -> str:
    # Удаление лишних пробелов и пустых строк
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +", " ", text)
    return text.strip()
