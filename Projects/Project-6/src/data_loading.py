"""Загрузка сырых данных проекта customer segmentation.

Пути рассчитаны на запуск из любой точки проекта:
опираются на расположение файла, а не на текущую рабочую директорию.
"""

from pathlib import Path

import pandas as pd

# Корень проекта: src/data_loading.py -> на два уровня вверх
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_PATH = DATA_DIR / "customer_segmentation_project.csv"
CLEAN_DATA_PATH = DATA_DIR / "data_cleaned.csv"


def load_transactions(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Загрузить сырые транзакции розничного магазина.

    Args:
        path: путь к csv-файлу с данными.

    Returns:
        DataFrame с колонками: InvoiceNo, StockCode, Description,
        Quantity, InvoiceDate, UnitPrice, CustomerID, Country.
        CustomerID и InvoiceNo читаются как строки: идентификаторы,
        а не числа (и в CustomerID есть пропуски).
    """
    data = pd.read_csv(
        path,
        encoding="ISO-8859-1",
        dtype={"CustomerID": str, "InvoiceNo": str},
        parse_dates=["InvoiceDate"],
    )
    return data


def load_cleaned(path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Загрузить очищенный датасет (результат работы preprocessing).

    Args:
        path: путь к data_cleaned.csv.

    Returns:
        DataFrame в том же формате, что и load_transactions,
        но после очистки: без дублей, возвратов, мусорных кодов.
    """
    return pd.read_csv(path, parse_dates=["InvoiceDate"], dtype={"CustomerID": str})


def save_cleaned(data: pd.DataFrame, path: Path = CLEAN_DATA_PATH) -> None:
    """Сохранить очищенный датасет для дальнейших шагов пайплайна.

    Args:
        data: очищенный DataFrame.
        path: путь для сохранения.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)