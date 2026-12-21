"""
Прикладной модуль практической пользы:
1) Советник по аргументированному торгу с продавцом (опирается на оценку ML и аналоги KNN).
2) Калькулятор арендной доходности и окупаемости инвестиций (2026 → 2030).
3) Скринер ТОП-N выгодных объявлений из базы.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from models import MarketIndexer


class DealAdvisor:
    """Превращает ML-прогноз цены в конкретные финансовые рекомендации."""

    @staticmethod
    def bargain_plan(
        asking_price: float,
        fair_price: float,
        analogs: list[dict] | None = None,
    ) -> dict:
        diff_rub = asking_price - fair_price
        diff_pct = (diff_rub / fair_price) * 100.0 if fair_price > 0 else 0.0

        analog_prices = [a["price_adj_M"] for a in (analogs or []) if "price_adj_M" in a]
        analog_median_m = float(np.median(analog_prices)) if analog_prices else fair_price / 1e6

        if diff_pct <= -10.0:
            action = "ПОКУПАТЬ"
            reason = f"Цена ниже рыночной оценки на {abs(diff_pct):.1f}% — высокий запас прочности."
            recommended_offer = asking_price * 0.97  # лёгкий торг -3% для быстрого выхода на сделку
        elif diff_pct <= 5.0:
            action = "ТОРГОВАТЬСЯ УМЕРЕННО"
            reason = "Цена близка к рынку — есть аргументы снизить её до нижней границы аналогов."
            recommended_offer = fair_price * 0.96
        elif diff_pct <= 18.0:
            action = "ЖЁСТКИЙ ТОРГ"
            reason = (
                f"Цена завышена на {diff_pct:.1f}%. Аргумент: медиана похожих квартир (KNN) "
                f"составляет {analog_median_m:.2f} млн ₽."
            )
            recommended_offer = fair_price * 0.97
        else:
            action = "ПРОПУСТИТЬ"
            reason = (
                f"Сильная переплата (+{diff_pct:.1f}%). Выгодно только при снижении цены "
                f"до {fair_price / 1e6:.2f} млн ₽."
            )
            recommended_offer = fair_price

        savings = max(0.0, asking_price - recommended_offer)
        return {
            "action": action,
            "reason": reason,
            "diff_pct": round(diff_pct, 1),
            "analog_median_M": round(analog_median_m, 2),
            "recommended_offer_M": round(recommended_offer / 1e6, 2),
            "potential_savings_M": round(savings / 1e6, 2),
        }

    @staticmethod
    def investment_forecast(
        purchase_price: float,
        start_year: int = 2026,
        end_year: int = 2030,
        rental_yield_pct: float = 5.5,
    ) -> dict:
        years = max(1, end_year - start_year)
        m_start = MarketIndexer.multiplier(start_year)
        m_end = MarketIndexer.multiplier(end_year)
        future_price = purchase_price * (m_end / m_start)
        capital_gain = future_price - purchase_price

        annual_rent = purchase_price * (rental_yield_pct / 100.0)
        monthly_rent = annual_rent / 12.0
        total_rent = annual_rent * years
        total_profit = capital_gain + total_rent
        total_roi_pct = (total_profit / purchase_price) * 100.0 if purchase_price > 0 else 0.0
        annual_roi_pct = total_roi_pct / years
        payback_years = 100.0 / rental_yield_pct if rental_yield_pct > 0 else float("inf")

        return {
            "start_year": start_year,
            "end_year": end_year,
            "horizon_years": years,
            "purchase_M": round(purchase_price / 1e6, 2),
            "future_price_M": round(future_price / 1e6, 2),
            "capital_gain_M": round(capital_gain / 1e6, 2),
            "monthly_rent_K": round(monthly_rent / 1e3, 1),
            "total_rent_M": round(total_rent / 1e6, 2),
            "total_profit_M": round(total_profit / 1e6, 2),
            "total_roi_pct": round(total_roi_pct, 1),
            "annual_roi_pct": round(annual_roi_pct, 1),
            "payback_years": round(payback_years, 1),
        }

    @staticmethod
    def find_top_deals(
        df: pd.DataFrame,
        district: str | None = None,
        max_price_M: float | None = None,
        target_year: int = 2026,
        top_n: int = 5,
    ) -> list[dict]:
        """Ищет наиболее привлекательные недооценённые лоты (дисконт 10–30%)."""
        if "fair_price_base" not in df.columns:
            return []
        mult = MarketIndexer.multiplier(target_year)
        sub = df.copy()
        sub["price_adj_M"] = sub["price"] * mult / 1e6
        sub["fair_adj_M"] = sub["fair_price_base"] * mult / 1e6
        sub["discount_pct"] = (sub["price"] - sub["fair_price_base"]) / sub["fair_price_base"] * 100.0

        # Отсеиваем подозрительные аномальные дисконты (>30%)
        sub = sub[sub["discount_pct"].between(-30.0, -10.0)]
        if district:
            sub = sub[sub["district"] == district]
        if max_price_M is not None:
            sub = sub[sub["price_adj_M"] <= max_price_M]

        top = sub.sort_values("discount_pct").head(top_n)
        return [
            {
                "id": int(r["id"]),
                "district": str(r["district"]),
                "nearest_subway": str(r["nearest_subway"]),
                "total_area": float(r["total_area"]),
                "floor": int(r["floor_number"]),
                "year": int(r["house_build_date"]),
                "price_M": round(float(r["price_adj_M"]), 2),
                "fair_M": round(float(r["fair_adj_M"]), 2),
                "discount_pct": round(float(r["discount_pct"]), 1),
            }
            for _, r in top.iterrows()
        ]
