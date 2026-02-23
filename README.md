# Blogix Knowledge Base RAG

Интеллектуальная система ответов на вопросы по базе знаний сервиса Blogix (FAQ, регламенты, оферты).

## 🚀 Основные возможности

- **Семантический поиск**: Поиск по смыслу в документах (PDF, TXT) с использованием ChromaDB.
- **Интеллектуальные ответы**: Генерация естественных ответов на базе Ollama/Mistral.
- **Тюнинг генерации**: Оптимальная температура (0.7) для живого общения без галлюцинаций.
- **Evaluation Suite**: Система автоматизированной семантической оценки ответов.
- **Modular Design**: Легкая замена эмбеддингов, векторного хранилища или LLM.

### Эмбеддинги (Embeddings)

Поддерживается два типа эмбеддингов:
1. **HuggingFace** (локально, по умолчанию): использует модель `ai-forever/ru-en-RoSBERTa`. Требует CPU/GPU ресурсов.
2. **OpenAI** (облачно): использует `text-embedding-3-small`. Работает быстрее на слабых машинах, но требует API ключ.

### Переключение моделей

> [!IMPORTANT]
> При смене типа эмбеддингов (например, с `huggingface` на `openai`) необходимо **обязательно** пересоздать индекс, так как векторы разных моделей несовместимы.

**Порядок действий:**
1. Остановите приложение.
2. Измените `EMBEDDING_TYPE` в `.env`.
3. Выполните сброс индекса:
   ```powershell
   python main.py reset
   ```
4. Создайте новый индекс:
   ```powershell
   python main.py ingest
   ```

## Конфигурация (.env)

Пример настройки для **OpenAI**:
```env
OPENAI_API_KEY=your_sk_key_here
LLM_MODEL=gpt-4o-mini
OLLAMA_BASE_URL=https://api.openai.com/v1
EMBEDDING_TYPE=openai
EMBEDDING_MODEL=text-embedding-3-small
```

Пример настройки для **HuggingFace** (локально):
```env
LLM_MODEL=qwen/qwen3-vl-4b
OLLAMA_BASE_URL=http://127.0.0.1:1234/v1
EMBEDDING_MODEL=ai-forever/ru-en-RoSBERTa
EMBEDDING_TYPE=huggingface
```

## 📂 Структура проекта

- `app/` — Ядро системы.
  - `rag/` — Логика индексации и генерации (chains).
  - `vectorstore/` — Менеджеры векторных баз.
  - `retrieval/` — Стратегии поиска (MMR).
- `scripts/tests/` — **Система оценки (Evaluation Suite)**.
  - `test_cases.json` — Набор контрольных вопросов и эталонных ответов.
  - `evaluate.py` — Сценарий замера семантической близости (BERTScore/Cosine).
- `data/raw/` — Папка для ваших документов.

## 🛠 Быстрый старт

### Требования
1. Python 3.10+
2. Установленный Ollama (для локального запуска LLM).

### Установка
1. Установите зависимости:
   ```bash
   pip install -r requirements.txt
   ```
   > **Примечание**: Минимальный список зависимостей находится в `requirements.in`. Полный список с версиями — в `requirements.txt`.
2. Настройте конфигурацию:
   Создайте файл `.env` на основе `.env.example` и укажите свои ключи и настройки.

### Основные команды (`main.py`)
- `python main.py chat` — Запуск интерактивного чата.
- `python main.py serve` — Запуск API сервера (FastAPI).
- `python main.py query "Вопрос"` — Тестовый запрос к запущенному API.
- `python main.py ingest` — Индексация документов из `data/raw/`.
- `python main.py test` — Запуск семантической оценки качества RAG.
- `python main.py reset` — Полная очистка векторной базы.

## 📡 API и Инструменты
После запуска сервера командой `python main.py serve`:
- **Swagger UI**: Доступен по адресу `http://localhost:8000/docs`.
- **API Клиент**: Вы можете тестировать запросы через `python main.py query "Ваш вопрос"` или напрямую через скрипт `python scripts/api/query_api.py "Ваш вопрос"`.

## 🧪 Тестирование
Система оценки использует модель `paraphrase-multilingual-MiniLM-L12-v2` для расчета семантического сходства между ответом модели и эталоном.
