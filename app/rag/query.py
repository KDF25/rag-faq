from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langdetect import detect, LangDetectException
import logging

from app.config import settings
from app.embeddings.base import get_embeddings
from app.vectorstore.chroma import ChromaManager
from app.retrieval.base import get_retriever
from app.postprocess.formatter import format_docs_with_metadata

logger = logging.getLogger(__name__)

# Узбекские ключевые слова и окончания для эвристики
UZ_KEYWORDS = {
    # Вопросительные слова
    "nima",
    "qanday",
    "qancha",
    "qachon",
    "qayerda",
    "kim",
    "nega",
    # Модальные и служебные
    "kerak",
    "mumkin",
    "bilan",
    "uchun",
    "haqida",
    "orqali",
    # Глагольные формы
    "bo'ladi",
    "bo'lsa",
    "bo'lish",
    "qilish",
    "olish",
    "berish",
    "keladi",
    "kelish",
    "tushuntirib",
    "aytib",
    "ko'rsatib",
    "chiqarish",
    "tushish",
    "ko'rish",
    "bilish",
    "yozish",
    # Существительные (Blogix-специфичные)
    "platforma",
    "komissiya",
    "to'lov",
    "mablag'",
    "kanal",
    "reklama",
    "ariza",
    "pul",
    "pullar",
    "foydalanuvchi",
    "xizmat",
    "shartnoma",
    # Наречия и прилагательные
    "tez",
    "sekin",
    "yaxshi",
    "yomon",
    "katta",
    "kichik",
    # Местоимения
    "men",
    "sen",
    "siz",
    "u",
    "biz",
    "ular",
    # Предлоги и частицы
    "va",
    "yoki",
    "lekin",
    "chunki",
    "shuning",
}

# Узбекские буквосочетания, не встречающиеся в других языках
UZ_PATTERNS = ["o'", "g'", "sh", "ch", "ng", "oʻ", "gʻ"]


def detect_language(text: str) -> str:
    """Определяет язык текста и возвращает код (RU/EN/UZ)."""
    text_lower = text.lower()

    # 1. Проверка на кириллицу — если есть, то RU
    has_cyrillic = any("\u0400" <= char <= "\u04ff" for char in text)
    if has_cyrillic:
        logger.info(f"[LANG DETECT] Кириллица → RU | text='{text[:50]}...'")
        return "RU"

    # 2. Эвристика для узбекского: характерные буквосочетания
    for pattern in UZ_PATTERNS:
        if pattern in text_lower:
            logger.info(
                f"[LANG DETECT] Паттерн UZ: '{pattern}' | text='{text[:50]}...'"
            )
            return "UZ"

    # 3. Эвристика для узбекского: ключевые слова
    words = set(text_lower.replace("?", "").replace("!", "").replace(".", "").split())
    uz_matches = words & UZ_KEYWORDS
    if len(uz_matches) >= 1:
        logger.info(
            f"[LANG DETECT] Эвристика UZ: найдены слова {uz_matches} | text='{text[:50]}...'"
        )
        return "UZ"

    # 4. Fallback на langdetect
    try:
        raw_lang = detect(text)
        mapping = {
            "ru": "RU",
            "en": "EN",
            "uz": "UZ",
            "tr": "UZ",  # Турецкий — родственный
            "az": "UZ",  # Азербайджанский — родственный
            "hr": "UZ",  # Хорватский — частая ошибка
            "id": "UZ",  # Индонезийский
            "ms": "UZ",  # Малайский
            "ca": "UZ",  # Каталанский — частая ошибка
            "fr": "UZ",  # Французский — иногда ошибочно
        }
        result = mapping.get(raw_lang, "EN")  # По умолчанию английский для латиницы
        logger.info(
            f"[LANG DETECT] raw='{raw_lang}' → mapped='{result}' | text='{text[:50]}...'"
        )
        return result
    except LangDetectException as e:
        logger.warning(f"[LANG DETECT] Ошибка: {e} | Fallback → EN")
        return "EN"


def get_rag_chain():
    embeddings = get_embeddings()
    manager = ChromaManager(embeddings)
    vectorstore = manager.get_vectorstore()

    llm = ChatOpenAI(
        base_url=settings.OLLAMA_BASE_URL,
        api_key=settings.OPENAI_API_KEY,
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
    )

    prompt = ChatPromptTemplate.from_template("""
Ты — интеллектуальный ассистент Blogix. Твоя цель — помогать пользователям ориентироваться в сервисе.

КРИТИЧЕСКИ ВАЖНО — ЯЗЫК ОТВЕТА:
Язык вопроса: {lang}
Отвечай СТРОГО на языке вопроса! Если вопрос на узбекском — ответ на узбекском, на русском — на русском, на английском — на английском.

ПРАВИЛА ОБЩЕНИЯ:
1. ПРИВЕТСТВИЕ И ОБЩИЕ ВОПРОСЫ: Если пользователь просто здоровается или просит "рассказать о сервисе", кратко поприветствуй его и перечисли основные темы.
2. КОНКРЕТНЫЕ ВОПРОСЫ: Отвечай на основе контекста ниже. Используй естественный, живой язык, не копируй текст дословно, но сохраняй все важные факты.
3. НЕТ ИНФОРМАЦИИ: Если ответа нет в контексте, вежливо объясни специализацию и предложи помощь по Blogix.
4. КРАТКОСТЬ: Сразу к делу.

Контекст:
{context}

Вопрос: {question}
""")

    def retrieve_with_lang(inputs):
        question = inputs["question"]
        lang = detect_language(question)

        # logger.info(f"[RETRIEVAL] Язык: {lang} | Вопрос: '{question}'")

        retriever = get_retriever(vectorstore, lang=lang)
        docs = retriever.invoke(question)

        # Логируем найденные документы
        # logger.info(f"[RETRIEVAL] Найдено документов: {len(docs)}")
        # for i, doc in enumerate(docs):
        #     doc_lang = doc.metadata.get("lang", "N/A")
        #     source = doc.metadata.get("filename", "unknown")
        #     # logger.info(
        #     #     f"  [{i + 1}] lang={doc_lang} | source={source} | content={doc.page_content[:80]}..."
        #     # )

        return {
            "context": format_docs_with_metadata(docs),
            "question": question,
            "lang": lang,
        }

    chain = (
        RunnableLambda(lambda q: {"question": q})
        | RunnableLambda(retrieve_with_lang)
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain
