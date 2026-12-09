"""Кластеризация клиентов: подготовка признаков и подбор модели.

Признаки: логарифмированные Recency, Frequency, Monetary.
Лог лечит скошенность, StandardScaler приводит к одной шкале,
PCA снижает размерность для визуализации и кластеризации.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

FEATURES = ["Recency", "Frequency", "Monetary"]


def make_pipeline(n_components: int = 2) -> Pipeline:
    """Собрать пайплайн: лог -> стандартизация -> PCA.

    Args:
        n_components: число главных компонент.

    Returns:
        Обучаемый Pipeline.
    """
    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), FEATURES)]
    )
    return Pipeline(
        steps=[
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", preprocessor),
            ("pca", PCA(n_components=n_components)),
        ]
    )


def get_features(rfm_clean: pd.DataFrame, n_components: int = 2) -> pd.DataFrame:
    """Преобразовать RFM в компоненты PCA.

    Args:
        rfm_clean: RFM-таблица без выбросов.
        n_components: число главных компонент.

    Returns:
        DataFrame с колонками PC1, PC2, ... и исходным индексом.
    """
    X = make_pipeline(n_components).fit_transform(rfm_clean[FEATURES])
    cols = [f"PC{i + 1}" for i in range(n_components)]
    return pd.DataFrame(X, columns=cols, index=rfm_clean.index)


def silhouette_for_model(
    model_class,
    n_clusters: int,
    X: pd.DataFrame,
) -> float:
    """Посчитать силуэт для одной модели и одного k.

    Args:
        model_class: класс модели (KMeans или GaussianMixture).
        n_clusters: число кластеров (n_clusters или n_components).
        X: признаки для кластеризации.

    Returns:
        Значение silhouette score.
    """
    if model_class is GaussianMixture:
        model = model_class(n_components=n_clusters, random_state=42)
    else:
        model = model_class(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    return silhouette_score(X, labels)


def compare_cluster_numbers(
    X: pd.DataFrame,
    model_class=KMeans,
    k_range: range = range(2, 11),
) -> pd.DataFrame:
    """Подобрать число кластеров по силуэту.

    Args:
        X: признаки для кластеризации.
        model_class: класс модели для сравнения.
        k_range: диапазон числа кластеров.

    Returns:
        DataFrame с колонками cluster и silhouette.
    """
    rows = [
        {"cluster": k, "silhouette": silhouette_for_model(model_class, k, X)}
        for k in k_range
    ]
    return pd.DataFrame(rows)

def fit_clustering(
    rfm_clean: pd.DataFrame,
    n_clusters: int = 4,
    n_components: int = 2,
) -> tuple[Pipeline, KMeans, pd.DataFrame]:
    """Подогнать пайплайн признаков и KMeans на основной массе клиентов.

    Args:
        rfm_clean: RFM-таблица без выбросов.
        n_clusters: число кластеров.
        n_components: число главных компонент.

    Returns:
        Кортеж (pipeline, model, X_df). Пайплайн сохраняем: он
        переводит новых клиентов (в том числе выбросов) в то же
        пространство главных компонент.
    """
    pipeline = make_pipeline(n_components)
    X = pipeline.fit_transform(rfm_clean[FEATURES])
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    model.fit(X)
    cols = [f"PC{i + 1}" for i in range(n_components)]
    X_df = pd.DataFrame(X, columns=cols, index=rfm_clean.index)
    return pipeline, model, X_df