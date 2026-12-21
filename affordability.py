"""
Прикладной анализ доступности жилья:
Сравнение прогноза стоимости квартиры в САО (2018 vs 2026 vs 2030)
с открытыми данными зарплат Москвы (hh.ru / Росстат).
"""
from __future__ import annotations
from models import MarketIndexer


SALARIES_RUB = {
    2018: {"hh_median": 58_000, "rosstat_avg": 81_700, "it_avg": 118_900},
    2026: {"hh_median": 98_000, "rosstat_avg": 180_000, "it_avg": 240_000},
}


def compute_affordability(price_rub: float, year: int, area_sqm: float = 55.0) -> dict:
    sals = SALARIES_RUB[year]
    price_sqm = price_rub / area_sqm
    return {
        label: {
            "salary_k": round(sal / 1e3, 1),
            "years_to_buy_100pct": round(price_rub / (sal * 12), 1),
            "salaries_per_sqm": round(price_sqm / sal, 1),
        }
        for label, sal in sals.items()
    }


def investor_retrospective(base_price_2018: float = 13_540_000.0, yield_pct: float = 5.5) -> dict:
    m18 = MarketIndexer.multiplier(2018)
    m26 = MarketIndexer.multiplier(2026)
    m30 = MarketIndexer.multiplier(2030)

    p26 = base_price_2018 * (m26 / m18)
    p30 = base_price_2018 * (m30 / m18)

    # Средний годовой арендный поток: 5.5% от средней стоимости на периоде
    avg_price_18_26 = (base_price_2018 + p26) / 2
    rent_18_26 = avg_price_18_26 * (yield_pct / 100.0) * 8

    avg_price_26_30 = (p26 + p30) / 2
    rent_26_30 = avg_price_26_30 * (yield_pct / 100.0) * 4

    profit_26 = (p26 - base_price_2018) + rent_18_26
    profit_30 = (p30 - base_price_2018) + rent_18_26 + rent_26_30

    return {
        "2018_M": round(base_price_2018 / 1e6, 2),
        "2026_M": round(p26 / 1e6, 2),
        "2030_M": round(p30 / 1e6, 2),
        "gain_26_M": round((p26 - base_price_2018) / 1e6, 2),
        "rent_18_26_M": round(rent_18_26 / 1e6, 2),
        "profit_26_M": round(profit_26 / 1e6, 2),
        "roi_26_pct": round(profit_26 / base_price_2018 * 100, 1),
        "gain_30_M": round((p30 - base_price_2018) / 1e6, 2),
        "rent_18_30_M": round((rent_18_26 + rent_26_30) / 1e6, 2),
        "profit_30_M": round(profit_30 / 1e6, 2),
        "roi_30_pct": round(profit_30 / base_price_2018 * 100, 1),
    }


if __name__ == "__main__":
    print("=== Доступность 2-комн. 55 м² в САО ===")
    print("2018 (13.54 млн ₽):", compute_affordability(13_540_000, 2018))
    print("2026 (24.71 млн ₽):", compute_affordability(24_710_000, 2026))
    print("\n=== Ретроспектива инвестора (2018 -> 2026 -> 2030) ===")
    print(investor_retrospective())
