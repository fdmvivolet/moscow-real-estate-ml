"""
ООП-архитектура проекта:
«Система анализа динамики, оценки стоимости и поиска аналогов недвижимости Москвы».
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)


@dataclass
class Apartment:
    """Сущность «Квартира в Москве» для оценки и поиска аналогов."""
    district: str
    housing_type: str
    house_type: str
    house_build_date: int
    floor_number: int
    total_area: float
    living_area: float
    kitchen_area: float
    subway_type: str
    subway_time: int
    asking_price: float | None = None

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "district": self.district,
            "housing_type": self.housing_type,
            "house_type": self.house_type,
            "house_build_date": self.house_build_date,
            "floor_number": self.floor_number,
            "total_area": self.total_area,
            "living_area": self.living_area,
            "kitchen_area": self.kitchen_area,
            "subway_type": self.subway_type,
            "subway_time": self.subway_time,
        }])


class MarketIndexer:
    """
    Индексация стоимости недвижимости Москвы по годам (средняя цена м², тыс. руб., по открытым индексам IRN/Росстат).
    Позволяет приводить базовые цены датасета (2021 г.) к актуальному году (например, 2026 г.).
    """
    BASE_YEAR = 2021
    PRICE_PER_SQM_K_RUB: dict[int, float] = {
        2018: 171.0,
        2019: 178.5,
        2020: 196.0,
        2021: 245.0,
        2022: 258.0,
        2023: 270.0,
        2024: 282.0,
        2025: 295.0,
        2026: 312.0,
        2027: 330.0,
        2028: 350.0,
        2029: 370.0,
        2030: 392.0,
    }

    @classmethod
    def multiplier(cls, target_year: int = 2026) -> float:
        base = cls.PRICE_PER_SQM_K_RUB[cls.BASE_YEAR]
        target = cls.PRICE_PER_SQM_K_RUB.get(target_year, cls.PRICE_PER_SQM_K_RUB[2030])
        return target / base

    @classmethod
    def adjust_price(cls, price_base: float, target_year: int = 2026) -> float:
        return price_base * cls.multiplier(target_year)


class MoscowRealEstateSystem:
    """
    Единая ML-система:
    1) Предобработка и очистка выбросов (RobustScaler / StandardScaler + OneHotEncoder).
    2) Регрессия стоимости (Linear, Polynomial, Ridge, Lasso, ElasticNet).
    3) Классификация «выгодных предложений» (LogisticRegression).
    4) Поиск 5 ближайших квартир-аналогов (KNN).
    """
    NUM_COLS = [
        "house_build_date", "floor_number", "total_area",
        "living_area", "kitchen_area", "subway_time"
    ]
    CAT_COLS = ["district", "housing_type", "house_type", "subway_type"]

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.df_clean: pd.DataFrame | None = None
        self.best_reg_name: str = ""
        self.best_reg_model: Pipeline | None = None
        self.reg_metrics: list[dict] = []
        self.clf_model: Pipeline | None = None
        self.clf_metrics: dict = {}
        self.knn_scaler: ColumnTransformer | None = None
        self.knn_model: NearestNeighbors | None = None

    def load_and_clean(self, csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path).drop_duplicates().copy()
        # Фильтруем экстремальные выбросы (1% и 99% квантили по цене и площади)
        q_p_low, q_p_hi = df["price"].quantile([0.01, 0.99])
        q_a_low, q_a_hi = df["total_area"].quantile([0.01, 0.99])
        df = df[
            (df["price"].between(q_p_low, q_p_hi))
            & (df["total_area"].between(q_a_low, q_a_hi))
            & (df["house_build_date"].between(1900, 2026))
        ].reset_index(drop=True)
        df["price_per_sqm"] = df["price"] / df["total_area"]
        df["log_price"] = np.log1p(df["price"])
        self.df_clean = df
        return df

    def _make_preprocessor(self, use_robust: bool = True) -> ColumnTransformer:
        scaler = RobustScaler() if use_robust else StandardScaler()
        return ColumnTransformer([
            ("num", scaler, self.NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.CAT_COLS),
        ])

    def fit_all(self) -> dict:
        assert self.df_clean is not None, "Сначала вызовите load_and_clean()."
        df = self.df_clean
        X = df[self.NUM_COLS + self.CAT_COLS]
        y_log = df["log_price"].values
        y_rub = df["price"].values

        X_tr, X_te, y_tr, y_te, y_rub_tr, y_rub_te = train_test_split(
            X, y_log, y_rub, test_size=0.2, random_state=self.random_state
        )
        cv = KFold(n_splits=5, shuffle=True, random_state=self.random_state)

        candidates = {
            "LinearRegression (StandardScaler)": Pipeline([
                ("prep", self._make_preprocessor(use_robust=False)),
                ("model", LinearRegression()),
            ]),
            "LinearRegression (RobustScaler)": Pipeline([
                ("prep", self._make_preprocessor(use_robust=True)),
                ("model", LinearRegression()),
            ]),
            "Polynomial (deg=2) + Ridge": Pipeline([
                ("prep", self._make_preprocessor(use_robust=True)),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("model", Ridge(alpha=100.0)),
            ]),
            "Ridge (GridSearchCV)": GridSearchCV(
                Pipeline([("prep", self._make_preprocessor(True)), ("model", Ridge())]),
                {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
                cv=cv, scoring="neg_root_mean_squared_error",
            ),
            "Lasso (GridSearchCV)": GridSearchCV(
                Pipeline([("prep", self._make_preprocessor(True)), ("model", Lasso(max_iter=5000))]),
                {"model__alpha": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]},
                cv=cv, scoring="neg_root_mean_squared_error",
            ),
            "ElasticNet (GridSearchCV)": GridSearchCV(
                Pipeline([("prep", self._make_preprocessor(True)), ("model", ElasticNet(max_iter=5000))]),
                {"model__alpha": [1e-4, 1e-3, 1e-2], "model__l1_ratio": [0.2, 0.5, 0.8]},
                cv=cv, scoring="neg_root_mean_squared_error",
            ),
            "DecisionTree (GridSearchCV)": GridSearchCV(
                Pipeline([("prep", self._make_preprocessor(True)), ("model", DecisionTreeRegressor(random_state=self.random_state))]),
                {"model__max_depth": [6, 10, 14, 18], "model__min_samples_leaf": [5, 10, 20]},
                cv=cv, scoring="neg_root_mean_squared_error",
            ),
            "RandomForest (n=150)": Pipeline([
                ("prep", self._make_preprocessor(True)),
                ("model", RandomForestRegressor(n_estimators=150, max_depth=18, min_samples_leaf=4, random_state=self.random_state, n_jobs=-1)),
            ]),
        }

        self.reg_metrics = []
        best_r2 = -1e9
        for name, est in candidates.items():
            est.fit(X_tr, y_tr)
            mdl = est.best_estimator_ if hasattr(est, "best_estimator_") else est
            pred_log = mdl.predict(X_te)
            pred_rub = np.expm1(pred_log)
            mae_m = float(mean_absolute_error(y_rub_te, pred_rub) / 1e6)
            rmse_m = float(np.sqrt(mean_squared_error(y_rub_te, pred_rub)) / 1e6)
            r2_log = float(r2_score(y_te, pred_log))
            r2_rub = float(r2_score(y_rub_te, pred_rub))
            self.reg_metrics.append({
                "Model": name,
                "Test_MAE_M": round(mae_m, 2),
                "Test_RMSE_M": round(rmse_m, 2),
                "Test_R2_log": round(r2_log, 4),
                "Test_R2_rub": round(r2_rub, 4),
            })
            if r2_log > best_r2:
                best_r2 = r2_log
                self.best_reg_name = name
                self.best_reg_model = mdl

        # --- Классификация «выгодного предложения» (цена ниже прогноза > 10%) ---
        fair_all = np.expm1(self.best_reg_model.predict(X))
        df["fair_price_base"] = fair_all
        df["is_good_deal"] = (df["price"] < 0.90 * fair_all).astype(int)

        X_clf = df[self.NUM_COLS + self.CAT_COLS + ["price"]]
        y_clf = df["is_good_deal"].values
        Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
            X_clf, y_clf, test_size=0.2, stratify=y_clf, random_state=self.random_state
        )
        prep_clf = ColumnTransformer([
            ("num", RobustScaler(), self.NUM_COLS + ["price"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.CAT_COLS),
        ])
        cv_clf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        gs_clf = GridSearchCV(
            Pipeline([("prep", prep_clf), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
            {"clf__C": [0.1, 1.0, 5.0, 10.0]},
            cv=cv_clf, scoring="f1",
        ).fit(Xc_tr, yc_tr)
        self.clf_model = gs_clf.best_estimator_
        probs = self.clf_model.predict_proba(Xc_te)[:, 1]
        preds = self.clf_model.predict(Xc_te)
        self.clf_metrics = {
            "best_C": float(gs_clf.best_params_["clf__C"]),
            "deal_share_pct": round(float(y_clf.mean() * 100), 2),
            "accuracy": round(float(accuracy_score(yc_te, preds)), 4),
            "precision": round(float(precision_score(yc_te, preds)), 4),
            "recall": round(float(recall_score(yc_te, preds)), 4),
            "f1": round(float(f1_score(yc_te, preds)), 4),
            "roc_auc": round(float(roc_auc_score(yc_te, probs)), 4),
            "pr_auc": round(float(average_precision_score(yc_te, probs)), 4),
            "confusion_matrix": confusion_matrix(yc_te, preds).tolist(),
        }

        # --- KNN для поиска 5 похожих квартир-аналогов ---
        self.knn_scaler = self._make_preprocessor(use_robust=True)
        Z_all = self.knn_scaler.fit_transform(X)
        self.knn_model = NearestNeighbors(n_neighbors=5, metric="euclidean", algorithm="brute").fit(Z_all)

        return {
            "best_reg_name": self.best_reg_name,
            "reg_metrics": self.reg_metrics,
            "clf_metrics": self.clf_metrics,
        }

    def evaluate_apartment(self, apt: Apartment, target_year: int = 2026) -> dict:
        assert self.best_reg_model is not None and self.knn_model is not None
        row = apt.to_dataframe()
        fair_base = float(np.expm1(self.best_reg_model.predict(row)[0]))
        fair_adj = MarketIndexer.adjust_price(fair_base, target_year)

        # Поиск 5 ближайших аналогов
        z_q = self.knn_scaler.transform(row)
        dists, idxs = self.knn_model.kneighbors(z_q, n_neighbors=5)
        analogs = self.df_clean.iloc[idxs[0]][
            ["district", "nearest_subway", "total_area", "floor_number", "house_build_date", "price"]
        ].copy()
        analogs["price_adj_M"] = (analogs["price"] * MarketIndexer.multiplier(target_year) / 1e6).round(2)
        analogs["distance"] = dists[0].round(3)

        verdict = "Не указана цена продавца"
        if apt.asking_price is not None:
            diff_pct = (apt.asking_price - fair_adj) / fair_adj * 100
            if diff_pct <= -10:
                verdict = f"ВЫГОДНОЕ ПРЕДЛОЖЕНИЕ ({diff_pct:.1f}% ниже рынка)"
            elif diff_pct >= 10:
                verdict = f"ЗАВЫШЕНА ЦЕНА (+{diff_pct:.1f}% выше рынка)"
            else:
                verdict = f"РЫНОЧНАЯ ЦЕНА ({diff_pct:+.1f}% от оценки)"

        return {
            "target_year": target_year,
            "fair_price_base_M": round(fair_base / 1e6, 2),
            "fair_price_adj_M": round(fair_adj / 1e6, 2),
            "price_per_sqm_k": round(fair_adj / apt.total_area / 1e3, 1),
            "verdict": verdict,
            "analogs": analogs.to_dict(orient="records"),
        }
