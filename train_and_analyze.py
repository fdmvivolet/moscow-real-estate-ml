"""
Обучение моделей, генерация графиков и сохранение артефактов проекта.
"""
import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from models import Apartment, MarketIndexer, MoscowRealEstateSystem

warnings.filterwarnings("ignore")

PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJ_DIR, "data", "moscow_raw.csv")
CHARTS_DIR = os.path.join(PROJ_DIR, "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)


def main():
    system = MoscowRealEstateSystem(random_state=42)
    df = system.load_and_clean(DATA_PATH)
    summary = system.fit_all()

    # Сохраняем обученную систему для быстрого запуска приложения
    joblib.dump(system, os.path.join(PROJ_DIR, "trained_system.joblib"))

    # --- График 1: Индекс цены м² в Москве (2018-2026) + медиана по округам ---
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    years = list(MarketIndexer.PRICE_PER_SQM_K_RUB.keys())
    vals = list(MarketIndexer.PRICE_PER_SQM_K_RUB.values())
    axes[0].plot(years, vals, marker="o", linewidth=2.5, color="tab:blue")
    axes[0].fill_between(years, vals, min(vals) * 0.9, alpha=0.15, color="tab:blue")
    axes[0].set_title("Динамика средней цены м² в Москве (2018–2026)")
    axes[0].set_xlabel("Год")
    axes[0].set_ylabel("Тыс. руб. / м²")
    axes[0].grid(True, alpha=0.4)

    dist_med = (
        df.groupby("district")["price_per_sqm"].median()
        .sort_values(ascending=True) / 1e3 * MarketIndexer.multiplier(2026)
    )
    axes[1].barh(dist_med.index, dist_med.values, color="tab:orange", alpha=0.85)
    axes[1].set_title("Медианная цена м² по округам (в ценах 2026 г.)")
    axes[1].set_xlabel("Тыс. руб. / м²")
    axes[1].grid(True, axis="x", alpha=0.4)
    p1 = os.path.join(CHARTS_DIR, "01_market_dynamics_districts.png")
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # --- График 2: Факт vs Прогноз + Остатки лучшей регрессионной модели ---
    X = df[system.NUM_COLS + system.CAT_COLS]
    pred_rub = np.expm1(system.best_reg_model.predict(X))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].scatter(df["price"] / 1e6, pred_rub / 1e6, alpha=0.25, s=10, color="tab:blue")
    lim = [0, min(df["price"].max() / 1e6, 200)]
    axes[0].plot(lim, lim, "r--", linewidth=1.5)
    axes[0].set_xlim(lim)
    axes[0].set_ylim(lim)
    axes[0].set_xlabel("Фактическая цена (млн руб., база)")
    axes[0].set_ylabel("Прогноз модели (млн руб., база)")
    axes[0].set_title(f"Факт vs Прогноз ({system.best_reg_name})")
    axes[0].grid(True, alpha=0.4)

    log_resid = df["log_price"].values - np.log1p(pred_rub)
    axes[1].hist(log_resid, bins=50, color="tab:green", alpha=0.75, edgecolor="white")
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_xlabel("Остатки в лог-шкале (log(y) - log(y_hat))")
    axes[1].set_ylabel("Количество квартир")
    axes[1].set_title("Распределение остатков регрессии")
    axes[1].grid(True, alpha=0.4)
    p2 = os.path.join(CHARTS_DIR, "02_regression_diagnostics.png")
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # --- График 3: Сравнение моделей регрессии по R2 (log) ---
    mdf = pd.DataFrame(summary["reg_metrics"]).sort_values("Test_R2_log", ascending=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.barh(mdf["Model"], mdf["Test_R2_log"], color="tab:purple", alpha=0.85)
    ax.set_xlim(max(0, mdf["Test_R2_log"].min() - 0.05), 1.0)
    ax.set_xlabel("Test R² (log-price)")
    ax.set_title("Сравнение качества регрессионных моделей на тесте")
    ax.grid(True, axis="x", alpha=0.4)
    p3 = os.path.join(CHARTS_DIR, "03_model_comparison.png")
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    # --- График 4: PR-кривая классификатора «Выгодное предложение» ---
    X_clf = df[system.NUM_COLS + system.CAT_COLS + ["price"]]
    y_clf = df["is_good_deal"].values
    probs = system.clf_model.predict_proba(X_clf)[:, 1]
    prec, rec, _ = precision_recall_curve(y_clf, probs)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(rec, prec, linewidth=2, color="tab:red", label=f"LogReg (PR-AUC = {summary['clf_metrics']['pr_auc']})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR-кривая: поиск выгодных предложений (>10% ниже рынка)")
    ax.legend()
    ax.grid(True, alpha=0.4)
    p4 = os.path.join(CHARTS_DIR, "04_good_deal_pr_curve.png")
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)

    # Пример оценки конкретной квартиры
    demo_apt = Apartment(
        district="СЗАО",
        housing_type="Вторичка",
        house_type="Монолитный",
        house_build_date=2018,
        floor_number=9,
        total_area=58.0,
        living_area=32.0,
        kitchen_area=12.0,
        subway_type="on foot",
        subway_time=8,
        asking_price=19_500_000,
    )
    demo_eval = system.evaluate_apartment(demo_apt, target_year=2026)

    out = {
        "raw_rows": 8997,
        "clean_rows": int(len(df)),
        "districts": sorted(df["district"].unique().tolist()),
        "summary": summary,
        "demo_eval": demo_eval,
        "charts": [p1, p2, p3, p4],
    }
    with open(os.path.join(PROJ_DIR, "project_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("TRAINING & ANALYSIS COMPLETE!")
    print("Best regression:", summary["best_reg_name"])
    print("Demo eval (2026):", demo_eval["fair_price_adj_M"], "M RUB |", demo_eval["verdict"])


if __name__ == "__main__":
    main()
