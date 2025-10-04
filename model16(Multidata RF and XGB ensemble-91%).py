import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt

# --- 1. Функции и Загрузка Данных ---

# Функция для добавления новых признаков
def add_new_features(df):
    df = df.copy()
    # Обработка koi_ror: если есть в колонках (KOI), берем ее, иначе 0.01 (для TOI)
    df['ror'] = df.get('koi_ror', 0.01) if 'koi_ror' in df.columns else 0.01
    df['depth_over_ror'] = np.where(df['ror'] != 0, df['depth'] / df['ror'], np.nan)
    df['habitable_proxy'] = np.where(df['teq'] != 0, df['sma'].fillna(1) / (df['teq'] / 255)**2, np.nan)
    df['period_over_depth'] = np.where(df['depth'] != 0, df['period'] / df['depth'], np.nan)
    return df

# Загрузка данных KOI и TOI (предполагаем наличие koi.csv и toi.csv)
try:
    df_koi = pd.read_csv("koi.csv", sep=',', comment='#')
    df_toi = pd.read_csv("toi.csv", sep=',', comment='#')
except FileNotFoundError:
    print("Ошибка: Убедитесь, что файлы 'koi.csv' и 'toi.csv' находятся в той же директории.")
    exit()

# Создание target
df_koi['target'] = (df_koi['koi_disposition'] == 'CONFIRMED').astype(int)
df_toi['target'] = (df_toi['tfopwg_disp'] == 'CP').astype(int)

# --- 2. Препроцессинг (Воспроизведение Вашего Кода) ---

# Переименование колонок для KOI
df_koi = df_koi.rename(columns={
    'koi_period': 'period', 'koi_time0bk': 'time0', 'koi_depth': 'depth', 'koi_duration': 'duration',
    'koi_prad': 'prad', 'koi_teq': 'teq', 'koi_steff': 'steff', 'koi_slogg': 'slogg', 'koi_srad': 'srad',
    'koi_score': 'score', 'koi_fpflag_nt': 'fpflag_nt', 'koi_fpflag_ss': 'fpflag_ss', 
    'koi_fpflag_co': 'fpflag_co', 'koi_fpflag_ec': 'fpflag_ec', 'koi_model_snr': 'model_snr',
    'koi_max_sngle_ev': 'max_sngle_ev', 'koi_max_mult_ev': 'max_mult_ev', 'koi_impact': 'impact',
    'koi_smet': 'smet', 'koi_smass': 'smass', 'koi_sma': 'sma', 'koi_incl': 'incl'
})

# Переименование колонок для TOI
df_toi = df_toi.rename(columns={
    'pl_orbper': 'period', 'pl_tranmid': 'time0', 'pl_trandep': 'depth', 'pl_trandurh': 'duration',
    'pl_rade': 'prad', 'pl_eqt': 'teq', 'st_teff': 'steff', 'st_logg': 'slogg', 'st_rad': 'srad'
})

# Dummies for TOI (заполнение отсутствующих колонок)
df_toi['impact'] = 0.5
df_toi['score'] = 0.5
df_toi['fpflag_nt'] = 0
df_toi['fpflag_ss'] = 0
df_toi['fpflag_co'] = 0
df_toi['fpflag_ec'] = 0
df_toi['model_snr'] = np.nan
df_toi['max_sngle_ev'] = np.nan
df_toi['max_mult_ev'] = np.nan
df_toi['smet'] = np.nan
df_toi['smass'] = np.nan
df_toi['sma'] = np.nan
df_toi['incl'] = np.nan

# Начальный список признаков
feature_cols = [
    'score', 'fpflag_nt', 'fpflag_ss', 'fpflag_co', 'fpflag_ec',
    'period', 'time0', 'impact', 'duration',
    'depth', 'prad', 'sma', 'incl', 'teq',
    'steff', 'slogg', 'smet', 'srad', 'smass',
    'model_snr', 'max_sngle_ev', 'max_mult_ev'
]

# Создание новых признаков
df_koi = add_new_features(df_koi)
df_toi = add_new_features(df_toi)

feature_cols += ['depth_over_ror', 'habitable_proxy', 'period_over_depth']

# Подмножество данных
available_cols = ['target'] + [col for col in feature_cols if col in df_koi.columns or col in df_toi.columns]

df_koi_subset = df_koi[available_cols].copy()
df_toi_subset = df_toi[available_cols].copy()

# Добавление 'source'
df_koi_subset['source'] = 0
df_toi_subset['source'] = 1
available_cols.append('source')

# Добавление 'fpflag_sum'
df_toi_subset['fpflag_sum'] = (df_toi['tfopwg_disp'] == 'FP').astype(int)
df_koi_subset['fpflag_sum'] = ((df_koi['fpflag_nt'] + df_koi['fpflag_ss'] + df_koi['fpflag_co'] + df_koi['fpflag_ec']) > 0).astype(int)
available_cols.append('fpflag_sum')

# Нормализация
X_koi = df_koi_subset.drop('target', axis=1)
X_toi = df_toi_subset.drop('target', axis=1)
y_koi = df_koi_subset['target']
y_toi = df_toi_subset['target']

# Обучение скейлеров (Они будут сохранены!)
scaler_koi = RobustScaler().fit(X_koi)
scaler_toi = RobustScaler().fit(X_toi)

X_koi_scaled = pd.DataFrame(scaler_koi.transform(X_koi), columns=X_koi.columns, index=X_koi.index)
X_toi_scaled = pd.DataFrame(scaler_toi.transform(X_toi), columns=X_toi.columns, index=X_toi.index)

df_koi_subset_scaled = pd.concat([X_koi_scaled, y_koi], axis=1)
df_toi_subset_scaled = pd.concat([X_toi_scaled, y_toi], axis=1)

# Объединение
df = pd.concat([df_koi_subset_scaled, df_toi_subset_scaled], ignore_index=True)

# Dropna
df = df.dropna(subset=['target'])

X = df[[col for col in available_cols if col != 'target' and col in df.columns]]
y = df['target']

# Фиксация медианы для fillna в продакшне (КРИТИЧЕСКИЙ ШАГ)
X_median = X.median() # Сохраняем медиану для fillna

# Fillna, inf
X = X.fillna(X_median)
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X_median) # Повторное заполнение, если появились NaN после замены inf
X = np.clip(X, -1e10, 1e10)

# Удаление по корреляции
corr_matrix = X.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
X = X.drop(columns=to_drop)
available_cols = [col for col in available_cols if col not in to_drop]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f'Train: {X_train.shape}, Test: {X_test.shape}')

# SMOTE
source_train = X_train['source']
mask_koi_train = source_train == 0
mask_toi_train = source_train == 1

X_train_koi = X_train[mask_koi_train].drop('source', axis=1)
y_train_koi = y_train[mask_koi_train]
X_train_toi = X_train[mask_toi_train].drop('source', axis=1)
y_train_toi = y_train[mask_toi_train]

smote_k = min(5, len(y_train_koi[y_train_koi==1])-1) if len(y_train_koi[y_train_koi==1]) > 1 else 1
smote = SMOTE(sampling_strategy=1.0, random_state=42, k_neighbors=smote_k)

if len(np.unique(y_train_koi)) > 1 and len(y_train_koi[y_train_koi==1]) > 1:
    X_train_koi_bal, y_train_koi_bal = smote.fit_resample(X_train_koi, y_train_koi)
else:
    X_train_koi_bal, y_train_koi_bal = X_train_koi, y_train_koi

# Устанавливаем k_neighbors для TOI, если требуется
smote_k_toi = min(5, len(y_train_toi[y_train_toi==1])-1) if len(y_train_toi[y_train_toi==1]) > 1 else 1
smote_toi = SMOTE(sampling_strategy=1.0, random_state=42, k_neighbors=smote_k_toi)

if len(np.unique(y_train_toi)) > 1 and len(y_train_toi[y_train_toi==1]) > 1:
    X_train_toi_bal, y_train_toi_bal = smote_toi.fit_resample(X_train_toi, y_train_toi)
else:
    X_train_toi_bal, y_train_toi_bal = X_train_toi, y_train_toi

# Сборка обратно
X_train_bal_list = [
    pd.concat([X_train_koi_bal, pd.Series(0, index=X_train_koi_bal.index, name='source').reset_index(drop=True)], axis=1),
    pd.concat([X_train_toi_bal, pd.Series(1, index=X_train_toi_bal.index, name='source').reset_index(drop=True)], axis=1)
]
X_train_bal = pd.concat(X_train_bal_list, ignore_index=True)
y_train_bal = pd.concat([y_train_koi_bal, y_train_toi_bal])

# --- 3. Обучение Моделей ---

X_train_bal_no_source = X_train_bal.drop('source', axis=1)
X_test_no_source = X_test.drop('source', axis=1)

# Transfer Learning (XGBoost)
mask_koi_bal = X_train_bal['source'] == 0
mask_toi_bal = X_train_bal['source'] == 1

xgb_transfer = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, random_state=42, scale_pos_weight=1.0)
xgb_transfer.fit(X_train_bal[mask_koi_bal].drop('source', axis=1), y_train_bal[mask_koi_bal])

if mask_toi_bal.sum() > 0:
    xgb_transfer.fit(
        X_train_bal[mask_toi_bal].drop('source', axis=1), y_train_bal[mask_toi_bal],
        eval_set=[(X_train_bal[mask_toi_bal].drop('source', axis=1), y_train_bal[mask_toi_bal])],
        early_stopping_rounds=10, verbose=False
    )

best_xgb = xgb_transfer

# RF
rf = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42)
rf.fit(X_train_bal_no_source, y_train_bal)

# Stacking (ФИНАЛЬНАЯ МОДЕЛЬ)
stacking = StackingClassifier(
    estimators=[('xgb', best_xgb), ('rf', rf)], 
    final_estimator=LogisticRegression(random_state=42), 
    cv=3
)
stacking.fit(X_train_bal_no_source, y_train_bal)

# --- 4. Оценка и Экспорт Модели ---

y_pred = stacking.predict(X_test_no_source)
y_score = stacking.predict_proba(X_test_no_source)[:, 1]

print('\n--- Оценка Модели Stacking ---')
print('Stacking ROC-AUC:', roc_auc_score(y_test, y_score))
print(classification_report(y_test, y_pred))

# Экспорт (Сохранение) компонентов
MODEL_DIR = 'production_model'
os.makedirs(MODEL_DIR, exist_ok=True)

# 1. Сохраняем скейлеры (RobustScaler)
joblib.dump(scaler_koi, os.path.join(MODEL_DIR, 'scaler_koi.pkl'))
joblib.dump(scaler_toi, os.path.join(MODEL_DIR, 'scaler_toi.pkl'))

# 2. Сохраняем медиану для обработки NaN/Inf (КРИТИЧЕСКИ ВАЖНО)
joblib.dump(X_median, os.path.join(MODEL_DIR, 'X_median.pkl'))

# 3. Сохраняем список финальных признаков
# (без 'source', так как она удаляется перед подачей в стекинг)
final_features = list(X_train_bal_no_source.columns)
joblib.dump(final_features, os.path.join(MODEL_DIR, 'final_features.pkl'))

# 4. Сохраняем финальную модель
joblib.dump(stacking, os.path.join(MODEL_DIR, 'stacking_model.pkl'))

print(f"\n✅ Все компоненты модели успешно сохранены в директории: {MODEL_DIR}")
