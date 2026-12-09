"""Построение RFM-признаков по очищенным транзакциям.

RFM — классика клиентской сегментации:
Recency — сколько дней прошло с последней покупки;
Frequency — сколько уникальных заказов сделал клиент;
Monetary — сколько клиент потратил за период (с учётом возвратов).
"""

import pandas as pd


def build_rfm(
    data: pd.DataFrame,
    snapshot: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Рассчитать RFM-признаки для каждого клиента.

    Args:
        data: очищенный DataFrame из preprocess() с колонками
            CustomerID, InvoiceNo, InvoiceDate, Quantity,
            UnitPrice, QuantityCanceled.
        snapshot: контрольная дата для расчёта Recency.
            По умолчанию — день после последней транзакции
            в данных (данные заканчиваются 9.12.2011,
            поэтому 10.12.2011).

    Returns:
        DataFrame с колонками CustomerID, Recency (дни),
        Frequency (число заказов), Monetary (фунты).
    """
    if snapshot is None:
        snapshot = data["InvoiceDate"].max() + pd.Timedelta(days=1)

    df = data.copy()
    # Чистая выручка строки: оплаченные единицы минус возвращённые
    df["NetPrice"] = (df["Quantity"] - df["QuantityCanceled"]) * df["UnitPrice"]

    rfm = df.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("NetPrice", "sum"),
    ).reset_index()

    rfm["Recency"] = (snapshot - rfm["last_purchase"]).dt.days
    rfm = rfm.drop(columns="last_purchase")

    return rfm


def flag_outliers(rfm: pd.DataFrame) -> pd.DataFrame:
    """Пометить клиентов-выбросов вместо их удаления.

    Топ-5% по частоте или сумме покупок — это оптовые и самые
    лояльные клиенты, удалять их нельзя: они несут главную
    коммерческую ценность. Вместо удаления ставим флаг,
    чтобы кластеризовать основную массу отдельно,
    а выбросов описать как отдельный сегмент.

    Args:
        rfm: DataFrame из build_rfm().

    Returns:
        DataFrame с добавленной колонкой is_outlier (bool).
    """
    frequency_095 = rfm["Frequency"].quantile(0.95)
    monetary_095 = rfm["Monetary"].quantile(0.95)
    rfm = rfm.copy()
    rfm["is_outlier"] = (
        (rfm["Frequency"] > frequency_095)
        | (rfm["Monetary"] > monetary_095)
    )
    return rfm