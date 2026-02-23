import logging
from rich.logging import RichHandler
from rich.console import Console
from rich.theme import Theme

# Кастомный уровень логов для Success
SUCCESS_LEVEL_NUM = 25
logging.addLevelName(SUCCESS_LEVEL_NUM, "SUCCESS")


def success(self, message, *args, **kws):
    if self.isEnabledFor(SUCCESS_LEVEL_NUM):
        self._log(SUCCESS_LEVEL_NUM, message, args, **kws)


logging.Logger.success = success

# Цветовая схема
custom_theme = Theme(
    {
        "logging.level.debug": "cyan",
        "logging.level.info": "white",
        "logging.level.success": "green",
        "logging.level.warning": "yellow",
        "logging.level.error": "red",
        "logging.level.critical": "bold red",
    }
)


def setup_logging(level=logging.INFO):
    """Настройка логирования с использованием Rich."""
    console = Console(theme=custom_theme)
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                console=console,
                rich_tracebacks=True,
                tracebacks_show_locals=True,
                show_path=True,
                markup=True,
            )
        ],
    )
    # Исключаем лишний шум
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
