import pandas as pd
import numpy as np
import joblib
import os

# --- КОНСТАНТЫ И ЗАГРУЗКА КОМПОНЕНТОВ ---

# !!! ИСПРАВЛЕНИЕ: Установите правильный путь к папке с моделями !!!
MODEL_DIR = ''
DATA_SOURCE = 0  # KOI по умолчанию

try:
    scaler_koi = joblib.load(os.path.join(MODEL_DIR, 'scaler_koi.pkl'))
    scaler_toi = joblib.load(os.path.join(MODEL_DIR, 'scaler_toi.pkl'))
    # X_median.index содержит эталонный порядок признаков
    X_median = joblib.load(os.path.join(MODEL_DIR, 'X_median.pkl'))
    final_features = joblib.load(os.path.join(MODEL_DIR, 'final_features.pkl'))
    stacking_model = joblib.load(os.path.join(MODEL_DIR, 'stacking_model.pkl'))
    print("Продакшн компоненты успешно загружены.")
except FileNotFoundError as e:
    print(f"Ошибка: Не удалось найти файл модели: {e}. Убедитесь, что '{MODEL_DIR}' существует.")
    # Вместо exit() лучше поднять ошибку для Flask, но для standalone скрипта оставим exit.
    exit()

# Исходные маппинги (для KOI)
rename_map_koi = {
    'koi_period': 'period', 'koi_time0bk': 'time0', 'koi_depth': 'depth', 'koi_duration': 'duration',
    'koi_prad': 'prad', 'koi_teq': 'teq', 'koi_steff': 'steff', 'koi_slogg': 'slogg', 'koi_srad': 'srad',
    'koi_score': 'score', 'koi_fpflag_nt': 'fpflag_nt', 'koi_fpflag_ss': 'fpflag_ss', 
    'koi_fpflag_co': 'fpflag_co', 'koi_fpflag_ec': 'fpflag_ec', 'koi_model_snr': 'model_snr',
    'koi_max_sngle_ev': 'max_sngle_ev', 'koi_max_mult_ev': 'max_mult_ev', 'koi_impact': 'impact',
    'koi_smet': 'smet', 'koi_smass': 'smass', 'koi_sma': 'sma', 'koi_incl': 'incl'
}

# --- ИСПРАВЛЕНИЕ: Базовый порядок колонок для скейлинга ---
# Этот список содержит порядок признаков, как они были в X при обучении скейлера.
BASE_SCALING_COLS_ORDER = X_median.index.tolist()

# --- ФУНКЦИИ ПРЕПРОЦЕССИНГА ---

def add_new_features(df):
    df = df.copy()
    # Колонка 'ror' (koi_ror) должна быть в исходных данных KOI
    df['ror'] = df.get('koi_ror', 0.01) if 'koi_ror' in df.columns else 0.01
    df['depth_over_ror'] = np.where(df['ror'] != 0, df['depth'] / df['ror'], np.nan)
    df['habitable_proxy'] = np.where(df['teq'] != 0, df['sma'].fillna(1) / (df['teq'] / 255)**2, np.nan)
    df['period_over_depth'] = np.where(df['depth'] != 0, df['period'] / df['depth'], np.nan)
    return df

# --- ГЛАВНАЯ ФУНКЦИЯ ПРЕДСКАЗАНИЯ ---

def get_prediction(input_data: dict, source: int = DATA_SOURCE):
    """Принимает словарь входных данных, возвращает предсказание и вероятность."""
    
    # 1. Создание DataFrame
    # Оборачиваем входные данные в DataFrame (одна строка)
    new_df = pd.DataFrame([input_data])
    
    # 2. Переименование, заполнение Dummy и fpflag_sum (Логика KOI)
    if source == 0:
        new_df = new_df.rename(columns=rename_map_koi, errors='ignore')
        
        # Гарантируем наличие всех переименованных признаков (как NaN)
        for target_col in rename_map_koi.values():
            if target_col not in new_df.columns:
                new_df[target_col] = np.nan

        # Добавление fpflag_sum 
        new_df['fpflag_sum'] = ((new_df.get('fpflag_nt', 0) + new_df.get('fpflag_ss', 0) + new_df.get('fpflag_co', 0) + new_df.get('fpflag_ec', 0)) > 0).astype(int)
    
    # (Логика TOI здесь пропущена, но легко добавляется, если потребуется)

    # 3. Добавление новых признаков и 'source'
    X_new = add_new_features(new_df) 
    X_new['source'] = source

    # 4. Фильтрация и ФИКСАЦИЯ ПОРЯДКА признаков (ИСПРАВЛЕНИЕ ПОРЯДКА!)
    # Формируем финальный список: эталонный порядок + 'source' (если был использован при обучении)
    # Используем BASE_SCALING_COLS_ORDER, который равен X_median.index.tolist()
    
    cols_for_scaling_final = BASE_SCALING_COLS_ORDER.copy()
    if 'source' in X_new.columns and 'source' not in cols_for_scaling_final:
        # Добавляем 'source' в конец, если его не было в медиане, но он нужен.
        cols_for_scaling_final.append('source')

    # Фильтруем X_new, используя финальный, упорядоченный список колонок
    X_new_prep = X_new[[col for col in cols_for_scaling_final if col in X_new.columns]]
    
    # 5. Скейлинг
    selected_scaler = scaler_koi if source == 0 else scaler_toi
    X_new_scaled = pd.DataFrame(selected_scaler.transform(X_new_prep), 
                                columns=X_new_prep.columns, 
                                index=X_new_prep.index)

    # 6. Обработка NaN/Inf (используем сохраненную медиану)
    median_cols = X_median.index.intersection(X_new_scaled.columns)
    X_median_subset = X_median[median_cols] 
    
    X_prod = X_new_scaled.fillna(X_median_subset)
    X_prod = X_prod.replace([np.inf, -np.inf], np.nan)
    X_prod = X_prod.fillna(X_median_subset)
    X_prod = np.clip(X_prod, -1e10, 1e10)

    # 7. Финальная выборка признаков (без 'source')
    X_prod_final = X_prod[final_features] 

    # 8. Предсказание
    prediction = stacking_model.predict(X_prod_final)[0]
    probability = stacking_model.predict_proba(X_prod_final)[0, 1]
    
    # 9. Форматирование результата
    result = "CONFIRMED" if prediction == 1 else "NOT CONFIRMED (Candidate/False Positive)"
    
    return result, f"{probability * 100:.2f}%"

if __name__ == '__main__':
    # Пример использования для тестирования
    test_data = {
        'koi_period': 30.5, 'koi_time0bk': 2455001.0, 'koi_depth': 1200.0, 'koi_duration': 4.1,
        'koi_prad': 1.5, 'koi_teq': 450, 'koi_steff': 5800, 'koi_slogg': 4.4, 'koi_srad': 1.0,
        'koi_score': 1.0, 'koi_fpflag_nt': 0, 'koi_fpflag_ss': 0, 'koi_fpflag_co': 0, 'koi_fpflag_ec': 0,
        'koi_model_snr': 50.0, 'koi_impact': 0.2, 'koi_smet': 0.1, 'koi_smass': 1.1, 'koi_sma': 0.2,
        'koi_incl': 88.0
    }
    
    try:
        pred, prob = get_prediction(test_data)
        print(f"Тестовое предсказание: {pred}, Вероятность: {prob}")
    except Exception as e:
        print(f"Ошибка при выполнении тестового предсказания: {e}")
