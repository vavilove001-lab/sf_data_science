# Project-6: план переделки в презентационный проект

> Рабочий конспект. В конце проекта удалить или влить полезное в README.

## Цель
Переделать учебный проект по сегментации клиентов (RFM + кластеризация)
в презентационный проект для GitHub: модульный код, тонкий ноутбук,
витрина в README.

## Структура (утверждена)
```
Project-6/
├── data/                  # raw csv + data_cleaned.csv + README.md (описание датасета)
├── models/                # segment_classifier.joblib + метаданные (сохранять модель ВМЕСТЕ с препроцессором)
├── notebooks/
│   ├── customer_segmentation.ipynb   # НОВЫЙ чистый ноутбук (попадёт на GitHub)
│   └── Project-6. Ноутбук-шаблон.ipynb  # черновик, останется только локально
├── reports_figures/       # графики + experiments.csv (журнал экспериментов)
├── src/
│   ├── __init__.py
│   ├── classification.py
│   ├── clustering.py
│   ├── data_loading.py
│   ├── features.py
│   ├── logger.py          # журнал экспериментов (свой вариант пришлёт пользователь позже)
│   └── preprocessing.py
├── .gitignore
├── README.md
└── requirements.txt
```

## План работ
1. data_loading.py + preprocessing.py (разделы 2–3: чтение CSV, пропуски,
   дубликаты, возвраты, get_quantity_canceled, спец-коды StockCode,
   нулевые цены, сохранение data_cleaned.csv)
2. features.py + eda.py (TotalPrice, время, RFM-таблица, выбросы по квантилю 0.95, весь EDA)
3. clustering.py (PCA/t-SNE, k-means, GMM, подбор k по силуэту, профили кластеров; логгер)
4. classification.py (train/test split, GridSearchCV, сохранение модели в models/)
5. interpretation.py — НОВОЕ: сводная таблица сегментов, имена кластеров
   («Чемпионы», «Спящие», «Ушедшие» и т.п.), доли выручки по сегментам,
   СТРАТЕГИЯ ВЗАИМОДЕЙСТВИЯ (требование задания!),
   оптовики: клиенты из квантиля 0.95 (328 шт., макс. Quantity 80995) —
   доля выручки, отдельная стратегия B2B
6. Тонкий ноутбук (импорты из src + графики + выводы) + README как витрина

## Замечания к старому ноутбуку (не забыть)
- 7.2: в выводе гиперпараметры бустинга (learning_rate, max_depth=4),
  а не RandomForest — перепроверить, какая модель реально обучена
- 6.6: перезаписывается столбец Cluster (затирает cluster из части 1) — переименовать
- get_silhouette дублируется трижды — оставить одну версию в clustering.py
- plot_cluster_profile используется без определения — перенести в visualization.py
- убрать неиспользуемые импорты (Axes3D, mixture, manifold)

## Правила оформления
- докстринги + type hints во всех функциях
- random_state=42 вынесен в константы модулей
- графики сохраняются в reports_figures/ с говорящими именами (revenue_by_month.png и т.п.)
- эксперименты пишутся через logger.py -> reports_figures/experiments.csv
- логгер: один вызов log_experiment(name, params, metrics); summary — производная журнала
- коммиты по ходу работы после каждого модуля
- новый репозиторий: копия папки БЕЗ .git, git init там, .gitignore первым коммитом
  (не забыть: notebooks/Project-6*.ipynb, data/*.csv, __pycache__, .ipynb_checkpoints)

## Факты о данных (для data/README.md)
- 541909 транзакций, 8 колонок; даты 2010-12-01 .. 2011-12-09; 4372 клиента
- пропуски: Description 1454, CustomerID 135080
- пайплайн чистки: dropna -> 406829; дубликаты -5225 -> 401604;
  убраны отриц. Quantity -> 392732; спец-коды (6 шт.) -> 391183;
  UnitPrice==0 (33 шт.) -> 391150 строк
- возвраты: 16% заказов; «идеальных пар» заказ/отмена ~16%;
  QuantityCanceled суммарно 245266
- RFM: 4044 клиента после отсечения выбросов (квантиль 0.95, отсекли 328);
  PCA: PC1 объясняет 0.68 дисперсии; k-means силуэт ~0.52 при k=3 (часть 1);
  t-SNE + k-means: 7 кластеров, силуэт ~0.48 (часть 2)
- часть 3: классификация сегментов RandomForest, accuracy ~0.98
