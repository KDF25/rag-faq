from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
import uvicorn
import logging
import httpx

from app.config import settings

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag-api")

# Rate limiter
limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="Blogix Knowledge Base API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Глобальная переменная для цепочки
rag_chain = None


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str


class HealthResponse(BaseModel):
    status: str
    rag_initialized: bool
    llm_available: bool


def check_llm_health() -> bool:
    """Проверяет доступность LLM сервера."""
    try:
        response = httpx.get(f"{settings.OLLAMA_BASE_URL}/models", timeout=5.0)
        return response.status_code == 200
    except Exception:
        # Попробуем альтернативный эндпоинт
        try:
            response = httpx.get(
                settings.OLLAMA_BASE_URL.replace("/v1", ""), timeout=5.0
            )
            return response.status_code == 200
        except Exception:
            return False


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def init_rag_chain_with_retry():
    """Инициализация RAG цепочки с retry логикой."""
    from app.rag.query import get_rag_chain

    return get_rag_chain()


@app.on_event("startup")
async def startup_event():
    global rag_chain
    logger.info("Checking LLM availability...")

    llm_ok = check_llm_health()
    if llm_ok:
        logger.info("LLM server is available.")
    else:
        logger.warning(
            "LLM server is not responding. RAG will initialize but queries may fail."
        )

    logger.info("Initializing RAG chain...")
    try:
        rag_chain = init_rag_chain_with_retry()
        logger.info("RAG chain initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize RAG chain after retries: {e}")


@app.post("/query", response_model=QueryResponse)
@limiter.limit("10/minute")
async def query_kb(request: Request, query: QueryRequest):
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG system is not initialized")

    try:
        logger.info(f"Processing query: {query.question}")
        response = await rag_chain.ainvoke(query.question)
        return QueryResponse(answer=str(response))
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health_check():
    llm_ok = check_llm_health()
    return HealthResponse(
        status="healthy" if rag_chain and llm_ok else "degraded",
        rag_initialized=rag_chain is not None,
        llm_available=llm_ok,
    )


if __name__ == "__main__":
    uvicorn.run(app, host=settings.API_HOST, port=settings.API_PORT)
