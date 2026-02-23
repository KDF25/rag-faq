import httpx
import sys
import logging
from app.config import settings
from app.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def query_api(question: str):
    url = f"http://127.0.0.1:{settings.API_PORT}/query"
    logger.info(f"Sending query to {url}: {question}")
    try:
        response = httpx.post(url, json={"question": question}, timeout=60.0)
        response.raise_for_status()
        result = response.json()
        answer = result.get("answer", "No answer field in response")
        logger.info(f"Answer received:\n{'-' * 40}\n{answer}\n{'-' * 40}")

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP Error: {e.response.status_code} - {e.response.text}")
    except Exception as e:
        logger.error(f"Error: {e}")


if __name__ == "__main__":
    setup_logging()
    if len(sys.argv) > 1:
        user_question = " ".join(sys.argv[1:])
    else:
        user_question = "Что такое Blogix?"

    query_api(user_question)
