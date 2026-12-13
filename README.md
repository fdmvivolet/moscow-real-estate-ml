# Moscow Real Estate ML Analyzer

Система оценки стоимости, анализа динамики и поиска аналогов недвижимости Москвы на реальных открытых данных (8 997 объявлений, 12 округов).

## Возможности
- **Индексация цен (`MarketIndexer`):** перевод структурной оценки в цены выбранного года (2018–2026) без ошибок полиномиальной экстраполяции.
- **Прогноз стоимости (Регрессия):** сравнение `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` и `PolynomialFeatures(degree=2) + Ridge` на `log1p(price)` с `RobustScaler` внутри `Pipeline`.
- **Поиск выгодных предложений (`LogisticRegression`):** классификация объявлений со скидкой >10% ниже справедливой оценки (`class_weight="balanced"`, `StratifiedKFold`).
- **Объяснимость (KNN):** подбор 5 ближайших реальных квартир-аналогов в нормированном пространстве (`NearestNeighbors`).

## Результаты на тестовой выборке (20%)
| Модель | Test MAE (млн ₽) | Test RMSE (млн ₽) | Test R² (log) | Test R² (руб.) |
|---|---:|---:|---:|---:|
| LinearRegression (Standard / Robust) | 18.65 | 51.38 | 0.8612 | 0.2801 |
| Ridge / Lasso / ElasticNet (CV) | 18.64 | 51.31 | 0.8612 | 0.2820 |
| **Polynomial (deg=2) + Ridge** | **13.11** | **27.26** | **0.9064** | **0.7974** |

Классификатор выгодных сделок (`LogisticRegression`, `C=1.0`): **ROC-AUC = 0.828**, **PR-AUC = 0.757**, **Recall = 73.1%**.

## Быстрый старт
```bash
pip install -r requirements.txt
python train_and_analyze.py
python app.py
```

## Структура проекта
- `data/moscow_raw.csv` — исходный открытый датасет (8 997 объектов).
- `models.py` — ООП-архитектура (`Apartment`, `MarketIndexer`, `MoscowRealEstateSystem`).
- `train_and_analyze.py` — обучение моделей, валидация, экспорт метрик и графиков.
- `app.py` — интерактивный CLI-оценщик квартир.
- `charts/` — диагностические графики обучения и рынка.
