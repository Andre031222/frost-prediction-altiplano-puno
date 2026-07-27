"""
Frost Prediction Altiplano - Dashboard Web
Prediccion de Heladas en el Altiplano Peruano
DOI: 10.14569/IJACSA.2025.0160992

Modelo: XGBoost (post data-leakage correction) — version final del paper.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Carga de modelo al arrancar (una sola vez)
# ---------------------------------------------------------------------------
MODEL_DIR = Path(__file__).parent / 'model'

try:
    xgb_model  = joblib.load(MODEL_DIR / 'xgboost_corrected.pkl')
    scaler_X   = joblib.load(MODEL_DIR / 'scaler_X_corrected.pkl')
    scaler_y   = joblib.load(MODEL_DIR / 'scaler_y_corrected.pkl')
    with open(MODEL_DIR / 'safe_features.json') as f:
        SAFE_FEATURES = json.load(f)
    MODEL_LOADED = True
    print(f"[OK] Modelo XGBoost cargado — {len(SAFE_FEATURES)} features")
except Exception as exc:
    MODEL_LOADED = False
    print(f"[WARN] No se pudo cargar el modelo: {exc}")
    SAFE_FEATURES = []

# ---------------------------------------------------------------------------
# Datos estáticos
# ---------------------------------------------------------------------------
STATIONS = [
    {"id": 1,  "name": "Puno",         "lat": -15.840, "lon": -70.020, "elevation": 3825, "min_hist": -8.2},
    {"id": 2,  "name": "Juliaca",      "lat": -15.490, "lon": -70.130, "elevation": 3824, "min_hist": -9.5},
    {"id": 3,  "name": "Azangaro",     "lat": -14.890, "lon": -70.100, "elevation": 3859, "min_hist": -10.1},
    {"id": 4,  "name": "Ayaviri",      "lat": -15.250, "lon": -69.290, "elevation": 3918, "min_hist": -12.3},
    {"id": 5,  "name": "Macusani",     "lat": -14.083, "lon": -70.433, "elevation": 4345, "min_hist": -15.8},
    {"id": 6,  "name": "Mazocruz",     "lat": -16.742, "lon": -69.716, "elevation": 3990, "min_hist": -25.7},
    {"id": 7,  "name": "Lampa",        "lat": -15.350, "lon": -70.367, "elevation": 3872, "min_hist": -11.2},
    {"id": 8,  "name": "Yunguyo",      "lat": -16.250, "lon": -69.083, "elevation": 3826, "min_hist": -6.4},
    {"id": 9,  "name": "Juli",         "lat": -16.217, "lon": -69.450, "elevation": 3812, "min_hist": -7.1},
    {"id": 10, "name": "Desaguadero",  "lat": -16.566, "lon": -69.042, "elevation": 3808, "min_hist": -8.9},
    {"id": 11, "name": "Cojata",       "lat": -15.020, "lon": -69.370, "elevation": 4320, "min_hist": -14.5},
    {"id": 12, "name": "Crucero",      "lat": -14.345, "lon": -70.032, "elevation": 4130, "min_hist": -13.2},
    {"id": 13, "name": "Crucero Alto", "lat": -15.779, "lon": -70.918, "elevation": 4470, "min_hist": -18.6},
]

MODEL_CATEGORIES = {
    "Ensemble":      "hybrid",
    "XGBoost":       "ml",
    "Random Forest": "ml",
    "LSTM":          "dl",
    "CNN-1D":        "dl",
    "SVM":           "ml",
    "SARIMA+ANN":    "hybrid",
    "MLP":           "dl",
    "Prophet":       "statistical",
    "STL+ARIMA":     "statistical",
    "SARIMAX":       "statistical",
    "Holt-Winters":  "statistical",
}

MODELS_METRICS = {
    "Ensemble":      {"rmse": 1.65, "mae": 1.12, "r2": 0.931, "precision": 0.91, "recall": 0.89, "f1": 0.90, "tss": 0.87},
    "XGBoost":       {"rmse": 1.78, "mae": 1.19, "r2": 0.918, "precision": 0.89, "recall": 0.86, "f1": 0.87, "tss": 0.81},
    "Random Forest": {"rmse": 1.83, "mae": 1.24, "r2": 0.912, "precision": 0.88, "recall": 0.85, "f1": 0.86, "tss": 0.79},
    "LSTM":          {"rmse": 1.89, "mae": 1.31, "r2": 0.905, "precision": 0.87, "recall": 0.88, "f1": 0.87, "tss": 0.80},
    "CNN-1D":        {"rmse": 1.96, "mae": 1.38, "r2": 0.897, "precision": 0.86, "recall": 0.83, "f1": 0.84, "tss": 0.77},
    "SVM":           {"rmse": 2.15, "mae": 1.58, "r2": 0.871, "precision": 0.83, "recall": 0.78, "f1": 0.80, "tss": 0.71},
    "SARIMA+ANN":    {"rmse": 2.21, "mae": 1.65, "r2": 0.862, "precision": 0.84, "recall": 0.79, "f1": 0.81, "tss": 0.73},
    "MLP":           {"rmse": 2.28, "mae": 1.71, "r2": 0.848, "precision": 0.82, "recall": 0.76, "f1": 0.79, "tss": 0.70},
    "Prophet":       {"rmse": 2.31, "mae": 1.76, "r2": 0.842, "precision": 0.81, "recall": 0.75, "f1": 0.78, "tss": 0.69},
    "STL+ARIMA":     {"rmse": 2.38, "mae": 1.82, "r2": 0.836, "precision": 0.80, "recall": 0.74, "f1": 0.77, "tss": 0.67},
    "SARIMAX":       {"rmse": 2.52, "mae": 1.89, "r2": 0.821, "precision": 0.79, "recall": 0.72, "f1": 0.75, "tss": 0.65},
    "Holt-Winters":  {"rmse": 3.14, "mae": 2.41, "r2": 0.758, "precision": 0.71, "recall": 0.68, "f1": 0.69, "tss": 0.58},
}

FEATURE_IMPORTANCE = [
    {"feature": "T_min dia anterior",   "feature_en": "Previous day T_min",  "importance": 32.1},
    {"feature": "T_max lag 1 dia",      "feature_en": "T_max lag 1 day",     "importance": 15.8},
    {"feature": "Media movil 3d T_min", "feature_en": "3-day MA T_min",      "importance": 12.4},
    {"feature": "Humedad relativa",     "feature_en": "Relative Humidity",   "importance": 11.7},
    {"feature": "Presion atmosferica",  "feature_en": "Pressure",            "importance": 8.9},
    {"feature": "Amplitud termica",     "feature_en": "Diurnal Range",       "importance": 7.3},
    {"feature": "Media movil 7d T_min", "feature_en": "7-day MA T_min",      "importance": 6.2},
    {"feature": "Velocidad del viento", "feature_en": "Wind Speed",          "importance": 2.8},
    {"feature": "Mes (ciclico)",        "feature_en": "Month (seasonal)",    "importance": 1.4},
    {"feature": "Precipitacion",        "feature_en": "Precipitation",       "importance": 0.9},
]

# ---------------------------------------------------------------------------
# Rutas HTML
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    stats = {
        "rmse": 1.65, "tss": 0.87, "r2": 0.931, "improvement": 35,
        "models": 12, "stations": 13, "years": 25, "observations": 122148,
        "frost_rate": 34.1, "communities": 74,
    }
    return render_template('index.html', stats=stats)


@app.route('/study-area')
def study_area():
    return render_template('study_area.html', stations=STATIONS)


@app.route('/methodology')
def methodology():
    models_info = {
        "statistical": ["SARIMAX", "Holt-Winters", "Prophet", "STL+ARIMA"],
        "ml":          ["Random Forest", "SVM", "XGBoost"],
        "dl":          ["MLP", "LSTM", "CNN-1D"],
        "hybrid":      ["SARIMA+ANN", "Ensemble"],
    }
    return render_template('methodology.html', models_info=models_info, features=FEATURE_IMPORTANCE)


@app.route('/results')
def results():
    sorted_models = sorted(MODELS_METRICS.items(), key=lambda x: x[1]['rmse'])
    models_with_cat = [
        {"name": name, "category": MODEL_CATEGORIES.get(name, ""), **metrics}
        for name, metrics in sorted_models
    ]
    return render_template('results.html', models=models_with_cat, models_dict=MODELS_METRICS)


@app.route('/demo')
def demo():
    return render_template('demo.html', stations=STATIONS)


@app.route('/author')
def author():
    author_info = {
        "name": "Richar Andre Vilca Solorzano",
        "university": "Universidad Nacional del Altiplano",
        "faculty": "Ingeniería Estadística e Informática",
        "orcid": "0009-0003-2385-5263",
        "photo": "images/autor.jpeg",
        "paper_title": "Comparative Analysis of Statistical, Machine Learning, and Deep Learning Approaches for Frost Prediction in the Peruvian Altiplano",
        "journal": "International Journal of Advanced Computer Science and Applications (IJACSA)",
        "volume": "Vol. 16, No. 9, 2025",
        "doi": "10.14569/IJACSA.2025.0160992",
        "indexed": "SCOPUS Q3",
        "url": "https://thesai.org/Publications/ViewPaper?Volume=16&Issue=9&Code=ijacsa&SerialNo=92",
        # Orden segun el manuscrito publicado.
        "coauthors": [
            {"name": "Dina Maribel Yana Yucra", "role": "Segunda autora",
             "orcid": "0009-0003-6218-2735", "photo": "images/coautor_dina.jpg"},
            {"name": "Fred Torres Cruz", "role": "Tercer autor",
             "orcid": "0000-0003-0834-6834", "photo": "images/coautor_fred.jpg"},
        ]
    }
    return render_template('author.html', author=author_info)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@app.route('/api/stations')
def api_stations():
    return jsonify(STATIONS)


@app.route('/api/models')
def api_models():
    return jsonify(MODELS_METRICS)


@app.route('/api/feature-importance')
def api_feature_importance():
    return jsonify(FEATURE_IMPORTANCE)


def _build_feature_vector(data: dict) -> np.ndarray:
    """
    Construye el vector de 26 features que espera XGBoost (safe_features.json).

    Inputs esperados del cliente (todos con valores por defecto razonables):
      - t_max            : T_max de hoy (°C)
      - tmin_series      : lista de T_min de los últimos 7 días [lag1..lag7]
                           Si se omite, se usa t_min_yesterday como fallback para lag1.
      - t_min_yesterday  : alternativa a tmin_series[0] (retrocompat.)
      - t_max_yesterday  : T_max de ayer — default = t_max de hoy
      - humidity         : Humedad relativa de hoy (%)
      - humidity_yesterday: Humedad de ayer — default = humidity
      - pressure         : Presión de hoy (hPa)
      - pressure_yesterday: Presión de ayer — default = pressure
      - wind_speed       : Velocidad del viento (m/s)
      - date             : Fecha YYYY-MM-DD — default = hoy (para month/doy/woy)

    Features derivadas:
      - tmean            = (t_max + tmin_lag1) / 2
      - temp_range       = t_max − tmin_lag1
      - temp_deviation   = tmin_lag1 − tmean_lag1
      - tmean_lag1       = (t_max_lag1 + tmin_lag2) / 2
      - tmin_ma3/7_safe  = media de tmin_series[:3]/[:7]
      - tmean_ma3/7_safe = aproximación con t_max_lag1 y serie T_min
      - tmin_std3/7_safe = desv. est. de tmin_series[:3]/[:7]
      - tmin_diff1/2     = diferencias consecutivas

    Cuando el usuario no da la serie completa de 7 días, los valores faltantes
    se rellenan con el último disponible (extrapolación constante).
    """
    # --- inputs directos ---
    t_max = float(data.get('t_max', 15.0))

    # Serie de T_min últimos 7 días [lag1, lag2, ..., lag7]
    raw_series = data.get('tmin_series', None)
    if raw_series and len(raw_series) > 0:
        series = [float(x) for x in raw_series]
    else:
        series = [float(data.get('t_min_yesterday', 2.0))]

    # Rellenar hasta 7 elementos con el último conocido
    while len(series) < 7:
        series.append(series[-1])
    series = series[:7]

    tmin_lag1 = series[0]
    tmin_lag2 = series[1]
    tmin_lag3 = series[2]
    tmin_lag7 = series[6]

    t_max_lag1      = float(data.get('t_max_yesterday', t_max))
    rh              = float(data.get('humidity', 55.0))
    rh_lag1         = float(data.get('humidity_yesterday', rh))
    pressure        = float(data.get('pressure', 640.0))
    pressure_lag1   = float(data.get('pressure_yesterday', pressure))
    wind            = float(data.get('wind_speed', 2.5))

    # --- features derivadas ---
    tmean       = (t_max + tmin_lag1) / 2.0
    temp_range  = t_max - tmin_lag1
    tmean_lag1  = (t_max_lag1 + tmin_lag2) / 2.0
    temp_deviation = tmin_lag1 - tmean_lag1

    tmin_ma3    = float(np.mean(series[:3]))
    tmin_ma7    = float(np.mean(series[:7]))

    # tmean aproximado por día usando t_max_lag1 como proxy para todos los días anteriores
    tmean_series = [(t_max_lag1 + t) / 2.0 for t in series]
    tmean_ma3   = float(np.mean(tmean_series[:3]))
    tmean_ma7   = float(np.mean(tmean_series[:7]))

    tmin_std3   = float(np.std(series[:3], ddof=0))
    tmin_std7   = float(np.std(series[:7], ddof=0))

    tmin_diff1  = tmin_lag1 - tmin_lag2
    tmin_diff2  = tmin_lag2 - tmin_lag3

    # --- fecha ---
    date_str = data.get('date', '')
    try:
        dt = datetime.strptime(date_str, '%Y-%m-%d')
    except (ValueError, TypeError):
        dt = datetime.now()
    month      = dt.month
    day_of_year= dt.timetuple().tm_yday
    week_of_year = int(dt.strftime('%W'))   # semana 0-based (ISO ≈)

    # --- mapa completo de features ---
    feature_map = {
        'tmax':           t_max,
        'tmean':          tmean,
        'rh':             rh,
        'pressure':       pressure,
        'wind':           wind,
        'temp_range':     temp_range,
        'temp_deviation': temp_deviation,
        'month':          month,
        'day_of_year':    day_of_year,
        'week_of_year':   week_of_year,
        'tmin_lag1':      tmin_lag1,
        'tmin_lag2':      tmin_lag2,
        'tmin_lag3':      tmin_lag3,
        'tmin_lag7':      tmin_lag7,
        'tmax_lag1':      t_max_lag1,
        'tmean_lag1':     tmean_lag1,
        'rh_lag1':        rh_lag1,
        'pressure_lag1':  pressure_lag1,
        'tmin_ma3_safe':  tmin_ma3,
        'tmin_ma7_safe':  tmin_ma7,
        'tmean_ma3_safe': tmean_ma3,
        'tmean_ma7_safe': tmean_ma7,
        'tmin_std3_safe': tmin_std3,
        'tmin_std7_safe': tmin_std7,
        'tmin_diff1':     tmin_diff1,
        'tmin_diff2':     tmin_diff2,
    }

    return np.array([[feature_map[f] for f in SAFE_FEATURES]], dtype=np.float64)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.json or {}

    # --- Validación de rangos físicos ---
    try:
        t_max = float(data.get('t_max', 15.0))
        raw_series = data.get('tmin_series', None)
        tmin_lag1 = float(
            raw_series[0] if (raw_series and len(raw_series) > 0)
            else data.get('t_min_yesterday', 2.0)
        )
        humidity = float(data.get('humidity', 55.0))
        pressure = float(data.get('pressure', 640.0))
        wind     = float(data.get('wind_speed', 2.5))
    except (TypeError, ValueError) as e:
        return jsonify({'error': f'Parametro invalido: {e}'}), 400

    if t_max < tmin_lag1:
        return jsonify({
            'error': f'T_max ({t_max}°C) no puede ser menor que T_min de ayer ({tmin_lag1}°C)'
        }), 400
    if not (0 <= humidity <= 100):
        return jsonify({'error': 'Humedad debe estar entre 0% y 100%'}), 400
    if pressure < 400 or pressure > 1100:
        return jsonify({'error': 'Presion fuera de rango (400–1100 hPa)'}), 400
    if wind < 0:
        return jsonify({'error': 'Velocidad del viento no puede ser negativa'}), 400

    # --- Predicción con el modelo real ---
    if not MODEL_LOADED:
        return jsonify({'error': 'Modelo no disponible. Contacta al administrador.'}), 503

    try:
        X       = _build_feature_vector(data)
        X_sc    = scaler_X.transform(X)
        y_sc    = xgb_model.predict(X_sc)
        t_min_pred = float(scaler_y.inverse_transform(y_sc.reshape(-1, 1))[0][0])
    except Exception as exc:
        return jsonify({'error': f'Error en la prediccion: {exc}'}), 500

    t_min_pred = round(t_min_pred, 2)

    # --- Clasificación de helada ---
    is_frost = t_min_pred <= 0.0

    # Probabilidad basada en margen desde el umbral (±RMSE del modelo = 1.65°C)
    rmse = 1.65
    if t_min_pred > rmse:
        frost_prob = 0.0
    elif t_min_pred < -rmse:
        frost_prob = 100.0
    else:
        frost_prob = round((rmse - t_min_pred) / (2 * rmse) * 100, 1)
    frost_prob = max(0.0, min(100.0, frost_prob))

    if t_min_pred > 0:
        severity, level = "Sin helada",       "none"
    elif t_min_pred > -3:
        severity, level = "Helada leve",      "light"
    elif t_min_pred > -7:
        severity, level = "Helada moderada",  "moderate"
    else:
        severity, level = "Helada severa",    "severe"

    station_id = int(data.get('station_id', 1))
    station = next((s for s in STATIONS if s['id'] == station_id), STATIONS[0])

    return jsonify({
        "t_min_predicted":    t_min_pred,
        "is_frost":           is_frost,
        "frost_probability":  frost_prob,
        "severity":           severity,
        "level":              level,
        "station":            station['name'],
        "elevation":          station['elevation'],
        "model_used":         "XGBoost (post data-leakage correction)",
        "features_used":      len(SAFE_FEATURES),
        "rmse":               1.78,      # RMSE del XGBoost corregido
        "r2":                 0.918,
        "confidence_interval": [
            round(t_min_pred - 1.78, 2),
            round(t_min_pred + 1.78, 2),
        ],
    })


# ---------------------------------------------------------------------------
# Arranque
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    debug_mode = os.environ.get('FLASK_DEBUG', '0') == '1'
    app.run(debug=debug_mode, port=5000)
