# Predictive Maintenance AI Starter

Proyecto inicial para portafolio: detección temprana de riesgo de falla con datos sintéticos de vibración/temperatura.

## Stack
- Python
- Pandas
- Scikit-learn

## Qué hace
1. Genera dataset sintético de sensores.
2. Entrena un modelo simple de clasificación de riesgo.
3. Exporta reporte con métricas y top variables.

## Ejecutar
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python src/train.py
```

## Salidas
- `data/synthetic_sensor_data.csv`
- `reports/metrics.txt`
