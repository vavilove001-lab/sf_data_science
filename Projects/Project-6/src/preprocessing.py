"""Предобработка транзакций розничного магазина.

Очистка сырых данных перед RFM-анализом и кластеризацией:
пропуски, дубликаты, возвраты, служебные коды товаров.
"""

import pandas as pd


def missing_report(data: pd.DataFrame) -> pd.Series:
    """Посчитать пропуски по каждой колонке.

    Args:
        data: сырой DataFrame с транзакциями.

    Returns:
        Series с числом пропусков в каждой колонке, убывание по значению.
    """
    return data.isna().sum().sort_values(ascending=False)


def drop_missing(
    data: pd.DataFrame,
    subset: list[str] | None = None,
) -> pd.DataFrame:
    """Удалить строки с пропусками в ключевых колонках.

    Args:
        data: сырой DataFrame с транзакциями.
        subset: колонки, по которым проверяются пропуски.
            По умолчанию CustomerID и Description — без них строки
            не участвуют в сегментации и не описывают товар.

    Returns:
        DataFrame без строк с пропусками в указанных колонках.
    """
    if subset is None:
        subset = ["CustomerID", "Description"]
    return data.dropna(subset=subset).copy()


def drop_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    """Удалить полные дубликаты строк.

    Args:
        data: DataFrame после удаления пропусков.

    Returns:
        DataFrame без дубликатов по всем колонкам.
    """
    return data.drop_duplicates().copy()


def get_quantity_canceled(data: pd.DataFrame) -> pd.Series:
    """Посчитать, сколько единиц каждого заказа было возвращено.

    Для каждой транзакции-возврата (Quantity < 0) ищет исходные
    покупки того же товара и того же клиента, сделанные раньше.
    Возвращённое количество приписывается исходной покупке:
    - если покупка одна — ей присваивается весь возврат;
    - если покупок несколько — первой с конца, у которой
      Quantity не меньше величины возврата.

    Args:
        data: DataFrame после удаления пропусков и дубликатов.

    Returns:
        Series QuantityCanceled, выровненная по индексу data:
        сколько единиц из каждой строки уже вернули.
    """
    quantity_canceled = pd.Series(0.0, index=data.index)

    returns = data[data["Quantity"] < 0]
    for _, ret in returns.iterrows():
        purchases = data[
            (data["CustomerID"] == ret["CustomerID"])
            & (data["StockCode"] == ret["StockCode"])
            & (data["InvoiceDate"] < ret["InvoiceDate"])
            & (data["Quantity"] > 0)
        ]
        # У возврата нет исходной покупки в данных — пропускаем
        if purchases.empty:
            continue
        if len(purchases) == 1:
            quantity_canceled.loc[purchases.index[0]] = -ret["Quantity"]
        else:
            # Идём с конца списка покупок: ищем первую, куда
            # помещается весь возвращённый объём
            for _, purchase in purchases.iloc[::-1].iterrows():
                if purchase["Quantity"] < -ret["Quantity"]:
                    continue
                quantity_canceled.loc[purchase.name] = -ret["Quantity"]
                break
    return quantity_canceled


def drop_cancellations(data: pd.DataFrame) -> pd.DataFrame:
    """Удалить строки-возвраты (отрицательные количества).

    После подсчёта QuantityCanceled сами возвраты для сегментации
    не нужны: информация о них уже учтена в исходных покупках.

    Args:
        data: DataFrame с колонкой Quantity.

    Returns:
        DataFrame только с покупками (Quantity >= 0).
    """
    return data[data["Quantity"] >= 0].copy()


def drop_special_stock_codes(data: pd.DataFrame) -> pd.DataFrame:
    """Удалить строки со служебными кодами товаров.

    Реальные товары имеют коды вида 85123A, 71053 и т. п.
    Коды, начинающиеся с буквы, — это служебные транзакции
    (доставка, комиссии, ручные корректировки), а не товары.

    Args:
        data: DataFrame после обработки возвратов.

    Returns:
        DataFrame без строк со служебными StockCode.
    """
    mask = data["StockCode"].astype(str).str.match(r"^[a-zA-Z]")
    return data[~mask].copy()


def drop_zero_prices(data: pd.DataFrame) -> pd.DataFrame:
    """Удалить транзакции с нулевой ценой за единицу.

    Args:
        data: DataFrame с колонкой UnitPrice.

    Returns:
        DataFrame без нулевых цен.
    """
    return data[data["UnitPrice"] > 0].copy()


def preprocess(data: pd.DataFrame) -> pd.DataFrame:
    """Полный конвейер очистки данных.

    Шаги в правильном порядке:
    1. пропуски в ключевых колонках;
    2. дубликаты;
    3. учёт возвратов (QuantityCanceled) и удаление их строк;
    4. служебные коды StockCode;
    5. нулевые цены.

    Args:
        data: сырой DataFrame из load_transactions().

    Returns:
        Очищенный DataFrame для фичей и кластеризации.
    """
    cleaned = drop_missing(data)
    cleaned = drop_duplicates(cleaned)
    cleaned["QuantityCanceled"] = get_quantity_canceled(cleaned)
    cleaned = drop_cancellations(cleaned)
    cleaned = drop_special_stock_codes(cleaned)
    cleaned = drop_zero_prices(cleaned)
    return cleaned