import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import seaborn as sns
customer = pd.read_csv("customer_master_profile_large.csv")
customer = customer.drop(["email"], axis=1)
customer.head()
customer["customer_id"].duplicated().sum()
customer["preferred_channel"].unique()
customer['preferred_channel'] = (customer['preferred_channel'].str.lower().str.replace(r'[^a-z]', '', regex=True))
customer["gender"]=customer["gender"].str.lower().str.strip()
customer["preferred_channel"].unique()
customer['dob'] = pd.to_datetime(customer['dob'], errors='coerce')
hoy = pd.to_datetime('2025-10-03')
customer['dob'] = ((hoy - customer['dob']) / pd.Timedelta(days=365.25)).round().astype("Int64")

customer.head(10)
session= pd.read_csv("digital_sessions_large.csv")
session = session.drop(['session_id', 'device_id'], axis=1)
session.head()
session['utm_campaign'] = session['utm_campaign'].str.lower()
session['utm_campaign'] = session['utm_campaign'].replace({"q1_promo":"promo_q1","promo-q1":"promo_q1"}).str.strip()
session["timestamp"]=pd.to_datetime(session["timestamp"])
session["utm_campaign"]=session["utm_campaign"].fillna("no_promo")
session.head(5)
transaction= pd.read_csv("transaction_events_large.csv",)
transaction.head(5)
transaction["timestamp"]=pd.to_datetime(transaction["timestamp"])
transaction=transaction.dropna()
today = pd.to_datetime("2025-10-04")
tx = transaction.copy()

tx_summary = (
    tx.groupby("customer_id")
    .agg(
        total_transactions=("transaction_id", "count"),
        total_spend=("transaction_amount", "sum"),
        avg_transaction_value=("transaction_amount", "mean"),
        first_transaction=("timestamp", "min"),
        last_transaction=("timestamp", "max")
    )
    .reset_index()
)

tx_summary["tenure_days"] = (today - tx_summary["first_transaction"]).dt.days
tx_summary["last_transaction_days_ago"] = (today - tx_summary["last_transaction"]).dt.days

tx_summary["avg_days_between_orders"] = tx_summary["tenure_days"] / tx_summary["total_transactions"]

tx_summary = tx_summary.drop(columns=["first_transaction", "last_transaction"])

tx_summary.head()
sessions = session.copy()
sessions["timestamp"] = pd.to_datetime(sessions["timestamp"])
sessions["utm_campaign"] = sessions["utm_campaign"].str.lower().str.replace("-", "_").fillna("no_promo")

sessions_summary = (
    sessions.groupby("customer_id")
    .agg(
        total_sessions=("session_duration_sec", "count"),
        avg_session_duration=("session_duration_sec", "mean"),
    )
    .reset_index()
)

df_clv = (
    customer
    .merge(tx_summary, on="customer_id", how="left")
    .merge(sessions_summary, on="customer_id", how="left")
)

df_clv.head(5)
df_clv.isnull().sum()

corr = df_clv.select_dtypes(include="number").corr()

plt.figure(figsize=(10,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.show()


high_corr = [(c1, c2) for c1 in corr.columns for c2 in corr.columns
             if c1 != c2 and abs(corr.loc[c1, c2]) > 0.9]
print("Pares altamente correlacionados:", high_corr)


df_clv['customer_since'] = pd.to_datetime(df_clv['customer_since'])


df_clv['alta_año'] = df_clv['customer_since'].dt.year
df_clv['alta_mes'] = df_clv['customer_since'].dt.month
df_clv['alta_dia_semana'] = df_clv['customer_since'].dt.dayofweek 


from datetime import datetime
df_clv['antiguedad_dias'] = (datetime.now() - df_clv['customer_since']).dt.days


df_clv = df_clv.drop(columns=['customer_since'])
importancias = modelo_cltv.feature_importances_

# Crear dataframe ordenado
df_importancias = pd.DataFrame({
    "feature": features_finales,
    "importance": importancias
}).sort_values(by="importance", ascending=False)

# ==========================
# Plot
# ==========================
plt.figure(figsize=(10,6))
sns.barplot(x="importance", y="feature", data=df_importancias, palette="viridis")

plt.title("Importancia de Variables - Modelo CLV (RandomForest)", fontsize=14)
plt.xlabel("Importancia")
plt.ylabel("Feature")
plt.show()

import numpy as np

# Copia del dataset para no modificar el original
X_train_log = X_train.copy()
X_test_log = X_test.copy()

# Variables a transformar
log_features = [
    'total_spend',
    'avg_transaction_value',
    'total_transactions',
    'total_sessions',
    'tenure_days',
    'last_transaction_days_ago'
]

# Aplicamos log1p (log(1+x)) para evitar problemas con ceros
for col in log_features:
    if col in X_train_log.columns:
        X_train_log[col] = np.log1p(X_train_log[col])
        X_test_log[col] = np.log1p(X_test_log[col])

print("✅ Transformación log aplicada a features monetarios y temporales")

# Entrenar XGBoost con los datos transformados
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

modelo_xgb_log = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

print("Entrenando modelo XGBoost con features log-transformados...")
modelo_xgb_log.fit(X_train_log, y_train)

# Predicciones
predicciones_log = modelo_xgb_log.predict(X_test_log)

# Evaluación
mae_log = mean_absolute_error(y_test, predicciones_log)
rmse_log = np.sqrt(mean_squared_error(y_test, predicciones_log))
r2_log = r2_score(y_test, predicciones_log)

print("\n📊 Resultados con log-transform:")
print(f"Error Absoluto Medio (MAE): ${mae_log:,.2f}")
print(f"Raíz del Error Cuadrático Medio (RMSE): ${rmse_log:,.2f}")
print(f"Coeficiente de Determinación (R²): {r2_log:.2%}")


