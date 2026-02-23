import json
import os
import sys
import logging
import asyncio
from typing import List, Dict
from tqdm import tqdm
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.rule import Rule
from sentence_transformers import SentenceTransformer, util
from app.rag.query import detect_language
from app.utils.logging import setup_logging
from app.rag.query import get_rag_chain

# Инициализация
setup_logging()
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
logger = logging.getLogger(__name__)
console = Console()


class RAGEvaluator:
    def __init__(
        self, model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ):
        logger.info(f"Загрузка модели оценки: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.chain = get_rag_chain()

    def get_similarity(self, text1: str, text2: str) -> float:
        emb1 = self.model.encode(text1, convert_to_tensor=True, show_progress_bar=False)
        emb2 = self.model.encode(text2, convert_to_tensor=True, show_progress_bar=False)
        return float(util.cos_sim(emb1, emb2))

    async def run(self, test_cases: List[Dict], threshold=0.7):
        results = []
        console.print(f"\n[bold blue]Запуск оценки ({len(test_cases)} кейсов)...[/]")

        for test in tqdm(test_cases, desc="Тестирование"):
            question = test["question"]
            expected = test["expected"]

            try:
                detected_lang = detect_language(question)
                # Получаем ответ от RAG (используем ainvoke если доступно)
                actual = await self.chain.ainvoke(question)

                score = self.get_similarity(actual, expected)
                is_passed = score >= threshold
                status = "✅" if is_passed else "❌"

                res = {
                    "question": question,
                    "expected": expected,
                    "actual": actual,
                    "score": score,
                    "status": status,
                    "detected_lang": detected_lang,
                }

                # Выводим сразу после выполнения
                color = "green" if is_passed else "red"
                console.print(
                    Panel(
                        f"[bold yellow]Язык вопроса:[/] {detected_lang}\n\n"
                        f"[bold cyan]Вопрос:[/]\n{question}\n\n"
                        f"[bold green]Ожидалось:[/]\n{expected}\n\n"
                        f"[bold magenta]Получено:[/]\n{actual}\n\n"
                        f"[bold]Score: {score:.2f}[/]",
                        title=f"Результат теста: {status}",
                        border_style=color,
                    )
                )

                results.append(res)
            except Exception as e:
                logger.error(f"Ошибка при обработке '{question}': {e}")
                error_res = {"question": question, "error": str(e), "status": "⚠️"}
                console.print(
                    Panel(
                        f"[bold red]Ошибка:[/]\n{str(e)}",
                        title=f"Кейс: {question}",
                        border_style="yellow",
                    )
                )
                results.append(error_res)

        return results


def show_report(results):
    table = Table(title="Отчет об оценке RAG")
    table.add_column("Вопрос", style="cyan", width=30)
    table.add_column("Score", justify="center")
    table.add_column("Статус", justify="center")

    total_score = 0
    valid_counts = 0

    for res in results:
        if "error" in res:
            table.add_row(res["question"], "ERR", res["status"])
        else:
            table.add_row(res["question"], f"{res['score']:.2f}", res["status"])
            total_score += res["score"]
            valid_counts += 1

    console.print(Rule("ИТОГОВАЯ ТАБЛИЦА", style="bold blue"))
    console.print(table)
    if valid_counts > 0:
        avg = total_score / valid_counts
        console.print(f"\n[bold]Средняя семантическая близость: [green]{avg:.2%}[/][/]")


def save_report(results):
    report_path = os.path.join(os.path.dirname(__file__), "last_eval_report.json")
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"Подробный отчет сохранен: {report_path}")
    except Exception as e:
        logger.error(f"Ошибка при сохранении отчета: {e}")


async def main():
    # Путь к тестам относительно текущего скрипта
    test_path = os.path.join(os.path.dirname(__file__), "test_cases.json")
    if not os.path.exists(test_path):
        logger.error(f"Файл тестов не найден: {test_path}")
        return

    with open(test_path, "r", encoding="utf-8") as f:
        tests = json.load(f)

    evaluator = RAGEvaluator()
    results = await evaluator.run(tests)
    show_report(results)
    save_report(results)


if __name__ == "__main__":
    asyncio.run(main())
