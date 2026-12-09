"""Единое оформление графиков и сохранение в reports_figures.

Все графики проекта строятся через функции этого модуля:
одинаковый стиль, подписи на русском, сохранение в png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "reports_figures"

# Общий стиль проекта — задаётся один раз, работает на всех графиках
PALETTE = "viridis"
FIGSIZE = (12, 6)


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Сохранить график в reports_figures под говорящим именем.

    Args:
        fig: объект Figure из matplotlib.
        name: имя файла без расширения, например
            'customers_by_country'.

    Returns:
        Путь к сохранённому файлу.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_customers_by_country(data: pd.DataFrame, name: str = "customers_by_country") -> plt.Figure:
    """Построить график числа уникальных клиентов по странам.

    Великобритания вынесена в подпись: она доминирует
    (97%+ клиентов), поэтому остальные страны сравниваем
    без неё — иначе все столбцы, кроме UK, сливаются в ноль.

    Args:
        data: очищенный DataFrame с колонками Country и CustomerID.
        name: имя файла для сохранения.

    Returns:
        Объект Figure.
    """
    counts = (
        data.groupby("Country")["CustomerID"]
        .nunique()
        .sort_values(ascending=False)
    )
    uk_share = counts["United Kingdom"] / counts.sum() * 100

    # UK исключаем из основного графика, показываем отдельно
    counts_without_uk = counts.drop("United Kingdom", errors="ignore")

    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.barplot(
        x=counts_without_uk.index,
        y=counts_without_uk.values,
        hue=counts_without_uk.index,
        palette=PALETTE,
        legend=False,
        ax=ax,
    )
    # Подписи значений над столбцами
    for container in ax.containers:
        ax.bar_label(container, padding=2, fontsize=9)

    ax.set_title(
        "Уникальные клиенты по странам"
        f" (без Великобритании: там {uk_share:.0f}% всех клиентов)"
    )
    ax.set_xlabel("Страна")
    ax.set_ylabel("Число клиентов")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    save_figure(fig, name)
    plt.close(fig)
    return fig

def plot_monthly_activity(data: pd.DataFrame, name: str = "monthly_activity") -> plt.Figure:
    """Построить помесячную динамику: выручка и число заказов.

    Данные обрываются 9 декабря 2011 года, поэтому последний месяц
    неполный — помечаем это на графике, чтобы не принять спад
    за реальный тренд.

    Args:
        data: очищенный DataFrame с InvoiceDate, InvoiceNo,
            Quantity и UnitPrice.
        name: имя файла для сохранения.

    Returns:
        Объект Figure.
    """
    df = data.copy()
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    monthly = (
        df.set_index("InvoiceDate")
        .resample("MS")
        .agg(orders=("InvoiceNo", "nunique"), revenue=("Revenue", "sum"))
    )

    fig, ax1 = plt.subplots(figsize=FIGSIZE)
    bars = ax1.bar(monthly.index, monthly["revenue"], width=20, color="#4c72b0",
                   label="Выручка, £")
    ax1.set_ylabel("Выручка, £")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax1.set_title("Динамика по месяцам: выручка и число заказов")

    ax2 = ax1.twinx()
    ax2.plot(monthly.index, monthly["orders"], color="#dd8452",
             marker="o", linewidth=2, label="Число заказов")
    ax2.set_ylabel("Число заказов")

    # Пометка о неполном декабре 2011
    last = monthly.index[-1]
    ax1.annotate("неполный месяц",
                 xy=(last, monthly["revenue"].iloc[-1]),
                 xytext=(-90, 10), textcoords="offset points",
                 arrowprops={"arrowstyle": "->", "color": "gray"},
                 fontsize=9, color="gray")

    for container in ax1.containers:
        ax1.bar_label(container, fmt="{:,.0f}", padding=2, fontsize=8, rotation=45)

    # Общая легенда из двух осей
    handles = [bars] + ax2.get_lines()
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper left")

    fig.tight_layout()
    save_figure(fig, name)
    plt.close(fig)
    return fig


def plot_top_products(data: pd.DataFrame, name: str = "top_products") -> plt.Figure:
    """Построить топ-10 товаров по выручке и по частоте в заказах.

    Два субплота: слева — какой товар приносит больше денег,
    справа — какой чаще встречается в заказах. Это разные
    сущности: дорогие товары могут продаваться редко и наоборот.

    Args:
        data: очищенный DataFrame со StockCode, Description,
            Quantity и UnitPrice.
        name: имя файла для сохранения.

    Returns:
        Объект Figure.
    """
    df = data.copy()
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    by_revenue = (
        df.groupby(["StockCode", "Description"], as_index=False)["Revenue"]
        .sum()
        .nlargest(10, "Revenue")
    )
    by_orders = (
        df.groupby(["StockCode", "Description"], as_index=False)["InvoiceNo"]
        .nunique()
        .nlargest(10, "InvoiceNo")
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, frame, value, xlabel, title in (
        (ax1, by_revenue, "Revenue", "Выручка, £", "Топ-10 по выручке"),
        (ax2, by_orders, "InvoiceNo", "Число заказов", "Топ-10 по числу заказов"),
    ):
        top = frame.sort_values(value)  # от меньшего к большему: barh красивее
        ax.barh(top["StockCode"] + " — " + top["Description"].str.slice(0, 25),
                top[value], color=sns.color_palette(PALETTE, 10))
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
        for container in ax.containers:
            ax.bar_label(container, fmt="{:,.0f}", padding=3, fontsize=8)

    fig.tight_layout()
    save_figure(fig, name)
    plt.close(fig)
    return fig


def plot_basket_stats(data: pd.DataFrame, name: str = "basket_stats") -> plt.Figure:
    """Построить распределения размера чека и числа позиций в заказе.

    Оба распределения тяжело скошены вправо: единичные гигантские
    заказы (b2b-опт) растягивают ось. Лечим лог-шкалой по оси Y,
    чтобы увидеть и основную массу заказов, и хвост.

    Args:
        data: очищенный DataFrame с InvoiceNo, Quantity, UnitPrice.
        name: имя файла для сохранения.

    Returns:
        Объект Figure.
    """
    df = data.copy()
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    baskets = df.groupby("InvoiceNo").agg(
        amount=("Revenue", "sum"),
        positions=("StockCode", "nunique"),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    sns.histplot(baskets["amount"], bins=60, ax=ax1, color="#4c72b0")
    ax1.set_title("Размер чека по заказам")
    ax1.set_xlabel("Сумма заказа, £")
    ax1.set_ylabel("Число заказов")
    ax1.set_yscale("log")
    ax1.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    sns.histplot(baskets["positions"], bins=60, ax=ax2, color="#dd8452")
    ax2.set_title("Число уникальных позиций в заказе")
    ax2.set_xlabel("Позиций в заказе")
    ax2.set_ylabel("Число заказов")
    ax2.set_yscale("log")

    fig.tight_layout()
    save_figure(fig, name)
    plt.close(fig)
    return fig

def plot_orders_by_hour(data: pd.DataFrame, name: str = "orders_by_hour") -> plt.Figure:
    """Построить профиль заказов по времени суток.

    Показывает среднее число заказов (уникальных InvoiceNo) за час
    дня, усреднённое по всем дням. Помогает понять ритм бизнеса:
    оптовые закупки приходят в рабочие часы, розница может
    подмешиваться вечером и в выходные.

    Args:
        data: очищенный DataFrame с InvoiceDate и InvoiceNo.
        name: имя файла для сохранения.

    Returns:
        Объект Figure.
    """
    df = data.copy()
    df["hour"] = df["InvoiceDate"].dt.hour
    df["date_only"] = df["InvoiceDate"].dt.date

    orders_by_day_hour = (
        df.groupby(["date_only", "hour"], as_index=False)["InvoiceNo"]
        .nunique()
        .rename(columns={"InvoiceNo": "orders_count"})
    )
    avg_orders_by_hour = (
        orders_by_day_hour.groupby("hour", as_index=False)["orders_count"]
        .mean()
        .rename(columns={"orders_count": "avg_orders"})
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=avg_orders_by_hour,
        x="hour",
        y="avg_orders",
        hue="hour",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="{:.1f}", padding=2, fontsize=9)
    ax.set_title("Среднее число заказов по часам суток")
    ax.set_xlabel("Час суток")
    ax.set_ylabel("Заказов в час (в среднем за день)")
    ax.set_xticks(range(0, 24))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    save_figure(fig, name)
    plt.close(fig)
    return fig

def plot_orders_heatmap(data: pd.DataFrame, name: str = "orders_heatmap") -> plt.Figure:
    """Построить heatmap «день недели × час» по числу заказов.

    В каждой ячейке — среднее число уникальных заказов за этот час
    дня, усреднённое по всем дням соответствующего дня недели.
    Отвечает на вопрос, когда магазин живёт: будни vs выходные,
    утро vs вечер.

    Args:
        data: очищенный DataFrame с InvoiceDate и InvoiceNo.
        name: имя файла для сохранения.

    Returns:
        Объект Figure.
    """
    df = data.copy()
    df["date_only"] = df["InvoiceDate"].dt.date
    df["hour"] = df["InvoiceDate"].dt.hour
    df["weekday"] = df["InvoiceDate"].dt.day_name()

    # Порядок дней недели — с понедельника, как в календаре
    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
        "Saturday", "Sunday",
    ]

    per_day = (
        df.groupby(["date_only", "weekday", "hour"], as_index=False)["InvoiceNo"]
        .nunique()
        .rename(columns={"InvoiceNo": "orders_count"})
    )
    pivot = (
        per_day.groupby(["weekday", "hour"])["orders_count"]
        .mean()
        .unstack(level="weekday")
        .reindex(columns=weekday_order)
    )

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(
        pivot,
        cmap="viridis",
        linewidths=0.5,
        linecolor="white",
        annot=False,
        cbar_kws={"label": "Заказов в час (в среднем за день)"},
        ax=ax,
    )
    # Часы, в которые заказов не бывает вовсе, будут пустыми
    ax.set_title("Когда магазин живёт: заказы по дням недели и часам")
    ax.set_xlabel("День недели")
    ax.set_ylabel("Час суток")
    ax.set_yticklabels([f"{h:02d}:00" for h in pivot.index], rotation=0)
    fig.tight_layout()
    save_figure(fig, name)
    plt.close(fig)
    return fig

import numpy as np
def plot_rfm_scatter(rfm: pd.DataFrame, name: str = "rfm_scatter") -> sns.axisgrid.PairGrid:
    """Построить pairplot RFM-признаков с лог-шкалой.

    Frequency и Monetary сильно скошены вправо, поэтому на
    линейной шкале все точки сжаты у нуля, а хвосты пустые.
    Лог-шкала раскрывает основную массу. На диагонали —
    одномерные распределения, вне диагонали — попарные
    проекции точек.

    Args:
        rfm: DataFrame из build_rfm(), лучше без выбросов
            (rfm_clean), иначе хвосты расплющат остальные точки.
        name: имя файла для сохранения.

    Returns:
        Объект PairGrid.
    """
    df = rfm.copy()
    log_cols = ["Frequency", "Monetary"]
    for col in log_cols:
        df[f"log_{col}"] = np.log1p(df[col])

    pair = sns.pairplot(
        df,
        vars=["Recency", "log_Frequency", "log_Monetary"],
        plot_kws={"s": 12, "alpha": 0.4, "color": "#4c72b0"},
        diag_kws={"bins": 50, "color": "#4c72b0"},
        height=2.6,
    )
    pair.figure.suptitle(
        "RFM в лог-шкале: раскрываем скошенные распределения",
        y=1.02,
    )
    pair.figure.tight_layout()
    save_figure(pair.figure, name)
    plt.close(pair.figure)
    return pair

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
def plot_clusters_pca(
    X: pd.DataFrame,
    labels: pd.Series,
    name: str = "clusters_pca",
) -> plt.Figure:
    """Показать кластеры в пространстве первых двух компонент PCA.

    Args:
        X: DataFrame с колонками PC1, PC2.
        labels: метки кластеров или имена сегментов (индекс как у X).
        name: имя файла для сохранения.

    Returns:
        Объект Figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.scatterplot(data=X, x="PC1", y="PC2", hue=labels, s=14, alpha=0.6, ax=ax)
    ax.set_title("Сегменты клиентов в пространстве главных компонент")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    save_figure(fig, name)
    plt.close(fig)
    return fig

def plot_return_rate_by_segment(
    returns_by_segment: pd.DataFrame,
    output_path: Path,
) -> None:
    """Доля отменённых позиций по сегментам клиентов."""
    rates = returns_by_segment.sort_values("return_rate_pct", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(rates.index, rates["return_rate_pct"], color="#2E86AB")
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_title("Доля отменённых позиций по сегментам клиентов")
    ax.set_ylabel("Доля отмен, %")
    ax.set_xlabel("Сегмент")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    
from sklearn import preprocessing
def plot_cluster_profile_mpl(grouped_data, n_clusters, segment_names, output_path):
    """Радарная диаграмма профилей кластеров — matplotlib-версия для надёжного экспорта."""
    import numpy as np

    scaler = preprocessing.MinMaxScaler()
    data = pd.DataFrame(
        scaler.fit_transform(grouped_data),
        columns=grouped_data.columns,
        index=grouped_data.index,
    )
    n_feat = len(data.columns)
    angles = np.linspace(0, 2 * np.pi, n_feat, endpoint=False).tolist()
    angles += angles[:1]  # замыкаем контур

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for i in range(n_clusters):
        values = data.iloc[i].tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=segment_names.get(i, f"Cluster {i}"))
        ax.fill(angles, values, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(data.columns)
    ax.set_title("Профили сегментов по RFM-метрикам (нормализованные средние)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), frameon=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {output_path}")