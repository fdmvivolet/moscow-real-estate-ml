"""
Интерактивное приложение «Оценщик недвижимости Москвы»:
- Запуск в терминале:  python app.py
- Запуск в браузере:   streamlit run app.py  (если установлен streamlit)
"""
import os
import joblib
from models import Apartment, MarketIndexer
from advisor import DealAdvisor

PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJ_DIR, "trained_system.joblib")


def run_cli():
    system = joblib.load(MODEL_PATH)
    print("=== Интерактивный оценщик недвижимости Москвы ===")
    districts = sorted(system.df_clean["district"].unique().tolist())
    print("Доступные округа:", ", ".join(districts))

    district = input("Округ (например, СЗАО, ЦАО, ЮАО) [СЗАО]: ").strip() or "СЗАО"
    housing_type = input("Тип жилья (Новостройка / Вторичка) [Вторичка]: ").strip() or "Вторичка"
    house_type = input("Тип дома (Монолитный / Панельный / Кирпичный) [Монолитный]: ").strip() or "Монолитный"
    build_year = int(input("Год постройки [2018]: ").strip() or 2018)
    floor = int(input("Этаж [9]: ").strip() or 9)
    total_area = float(input("Общая площадь (м²) [58]: ").strip() or 58.0)
    living_area = float(input("Жилая площадь (м²) [32]: ").strip() or 32.0)
    kitchen_area = float(input("Площадь кухни (м²) [12]: ").strip() or 12.0)
    subway_time = int(input("Время до метро (мин) [8]: ").strip() or 8)
    target_year = int(input("Год оценки (2018–2030) [2026]: ").strip() or 2026)
    ask_raw = input("Цена продавца в млн руб. (Enter чтобы пропустить): ").strip()
    asking_price = float(ask_raw) * 1e6 if ask_raw else None

    apt = Apartment(
        district=district,
        housing_type=housing_type,
        house_type=house_type,
        house_build_date=build_year,
        floor_number=floor,
        total_area=total_area,
        living_area=living_area,
        kitchen_area=kitchen_area,
        subway_type="on foot",
        subway_time=subway_time,
        asking_price=asking_price,
    )
    res = system.evaluate_apartment(apt, target_year=target_year)
    print(f"\n--- Результат оценки ({res['target_year']} г.) ---")
    print(f"Справедливая цена: {res['fair_price_adj_M']} млн руб. (~{res['price_per_sqm_k']} тыс. руб./м²)")
    print(f"Вердикт: {res['verdict']}")
    print("\n5 ближайших квартир-аналогов (KNN):")
    for i, a in enumerate(res["analogs"], 1):
        print(
            f"  {i}. {a['district']}, м. {a['nearest_subway']}, {a['total_area']} м², "
            f"эт. {a['floor_number']}, {a['house_build_date']} г. -> {a['price_adj_M']} млн руб. (dist={a['distance']})"
        )

    # Прикладной модуль: советник по торгу и инвест-доходность
    fair_rub = res["fair_price_adj_M"] * 1e6
    deal_price = asking_price if asking_price is not None else fair_rub
    bp = DealAdvisor.bargain_plan(deal_price, fair_rub, res["analogs"])
    print("\n--- Советник по торгу ---")
    print(f"Рекомендация: {bp['action']} | {bp['reason']}")
    print(f"Рекомендуемый оффер: {bp['recommended_offer_M']} млн руб. (экономия: {bp['potential_savings_M']} млн руб.)")

    if target_year < 2030:
        inv = DealAdvisor.investment_forecast(deal_price, start_year=target_year, end_year=2030, rental_yield_pct=5.5)
        print(f"\n--- Инвест-прогноз ({inv['start_year']} -> {inv['end_year']}) ---")
        print(
            f"Ожидаемая цена к {inv['end_year']} г.: {inv['future_price_M']} млн руб. (рост: +{inv['capital_gain_M']} млн)\n"
            f"Оценка аренды: ~{inv['monthly_rent_K']} тыс. руб./мес. (за {inv['horizon_years']} г.: +{inv['total_rent_M']} млн)\n"
            f"Итоговая прибыль: +{inv['total_profit_M']} млн руб. | ROI: {inv['total_roi_pct']}% (~{inv['annual_roi_pct']}%/год)"
        )

    deals = DealAdvisor.find_top_deals(system.df_clean, district=district, target_year=target_year, top_n=3)
    if deals:
        print(f"\n--- ТОП-3 выгодных лота в базе ({district}) ---")
        for d in deals:
            print(
                f"  ID {d['id']} | м. {d['nearest_subway']}, {d['total_area']} м², эт. {d['floor']} | "
                f"{d['price_M']}M vs {d['fair_M']}M ({d['discount_pct']}%)"
            )


if __name__ == "__main__":
    run_cli()
