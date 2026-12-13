"""
Интерактивное приложение «Оценщик недвижимости Москвы»:
- Запуск в терминале:  python app.py
- Запуск в браузере:   streamlit run app.py  (если установлен streamlit)
"""
import os
import joblib
from models import Apartment, MarketIndexer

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
    target_year = int(input("Год оценки (2018–2026) [2026]: ").strip() or 2026)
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


if __name__ == "__main__":
    run_cli()
