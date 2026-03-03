import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from pathlib import Path

np.random.seed(42)

n = 500
vibration = np.random.normal(5, 1.5, n)
temp = np.random.normal(65, 10, n)
pressure = np.random.normal(30, 5, n)

risk = ((vibration > 6.3) | (temp > 75) | ((vibration > 5.8) & (pressure > 34))).astype(int)

df = pd.DataFrame({
    'vibration': vibration,
    'temperature': temp,
    'pressure': pressure,
    'risk': risk
})

Path('data').mkdir(exist_ok=True)
Path('reports').mkdir(exist_ok=True)

df.to_csv('data/synthetic_sensor_data.csv', index=False)

X = df[['vibration', 'temperature', 'pressure']]
y = df['risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
report = classification_report(y_test, pred)

importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)

with open('reports/metrics.txt', 'w', encoding='utf-8') as f:
    f.write('=== Classification Report ===\n')
    f.write(report)
    f.write('\n=== Feature Importance ===\n')
    f.write(importance.to_string())

print('Entrenamiento completado. Revisa reports/metrics.txt')
