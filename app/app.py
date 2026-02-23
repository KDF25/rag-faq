import sys
import logging
from app.utils.logging import setup_logging
from rich.console import Console
from rich.rule import Rule
from rich.panel import Panel

# Инициализация
setup_logging()
logger = logging.getLogger(__name__)
console = Console()


def run_chat():
    from app.rag.query import get_rag_chain

    console.print(Rule("BLOGIX RAG CHAT", style="bold blue"))
    logger.info("Инициализация RAG цепочки...")
    try:
        chain = get_rag_chain()
        console.print(
            "[bold green]Готово![/] Введите вопрос или 'exit' для выхода.",
            style="italic",
        )

        while True:
            query = console.input("\n[bold yellow]Вы[/]: ")
            if query.lower() in ["exit", "quit", "выход"]:
                break

            if not query.strip():
                continue

            console.print("\n[bold magenta]Ассистент[/]: ", end="")
            try:
                for chunk in chain.stream(query):
                    console.print(chunk, end="")
                console.print()
            except Exception as e:
                logger.error(f"Ошибка генерации: {e}")

    except Exception as e:
        logger.error(f"Ошибка при запуске чата: {e}")
        console.print(
            Panel(
                "Возможно, индекс еще не создан. Запустите сначала [bold cyan]python main.py ingest[/].",
                title="[red]Ошибка[/]",
                border_style="red",
            )
        )


def app():
    try:
        if len(sys.argv) > 1:
            command = sys.argv[1]

            if command == "ingest":
                from app.rag.build_index import build_index

                console.print(Rule("ИНДЕКСАЦИЯ ДОКУМЕНТОВ", style="bold green"))
                vs = build_index()
                if vs:
                    logger.success("Индексация успешно завершена.")
                else:
                    logger.warning("Файлы не найдены. Проверьте папку data/raw.")

            elif command == "chat":
                run_chat()

            elif command == "test":
                from scripts.tests.evaluate import main as run_eval
                import asyncio

                console.print(Rule("ЗАПУСК СЕМАНТИЧЕСКОЙ ОЦЕНКИ", style="bold blue"))
                asyncio.run(run_eval())

            elif command == "serve":
                import uvicorn
                from app.api import app as api_app
                from app.config import settings

                console.print(Rule("ЗАПУСК API СЕРВЕРА", style="bold green"))
                uvicorn.run(api_app, host=settings.API_HOST, port=settings.API_PORT)

            elif command == "reset":
                from scripts.chroma.reset import reset_vectorstore

                console.print(Rule("СБРОС ИНДЕКСА", style="bold red"))
                reset_vectorstore()

            elif command == "query":
                from scripts.api.query_api import query_api

                if len(sys.argv) < 3:
                    console.print(
                        '[bold red]Ошибка: Укажите вопрос. Пример: python main.py query "Что такое Blogix?"[/]'
                    )
                else:
                    query_api(" ".join(sys.argv[2:]))

            else:
                console.print(
                    "[bold red]Неизвестная команда. Доступны: ingest, chat, serve, test, query, reset[/]"
                )
        else:
            run_chat()
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Работа завершена пользователем.[/]")


if __name__ == "__main__":
    app()
