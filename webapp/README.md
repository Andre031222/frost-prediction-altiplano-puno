# Frost Prediction Altiplano — web dashboard

Dashboard for the article:

> Vilca Solorzano, R. A., Yana Yucra, D. M., & Torres Cruz, F. (2025).
> Comparative Analysis of Statistical, Machine Learning, and Deep Learning
> Approaches for Frost Prediction in the Peruvian Altiplano.
> *IJACSA*, 16(9). DOI: [10.14569/IJACSA.2025.0160992](https://doi.org/10.14569/IJACSA.2025.0160992)

Live: <https://frost.ginit.dev>

---

## Quick start

```bash
cd webapp
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                                       # http://localhost:5000
```

Python 3.11. The pinned versions match the training environment — scikit-learn 1.5.2
and XGBoost 2.1.1 — because the serialized model in `model/` will not load correctly
with other versions.

There is no database. Station coordinates and the twelve models' published metrics are
embedded in `app.py`; the only runtime artifacts are the model files under `model/`,
loaded once at startup.

---

## Structure

```
webapp/
├── app.py                        Flask application: data, routes, prediction API
├── requirements.txt              pinned to the training environment
├── model/
│   ├── xgboost_corrected.pkl     XGBoost after the data-leakage fix (26 features)
│   ├── scaler_X_corrected.pkl    feature scaler
│   ├── scaler_y_corrected.pkl    target scaler
│   └── safe_features.json        the 26 leakage-free feature names
├── static/
│   ├── css/style.css             design system (CSS custom properties)
│   ├── js/main.js                shared Plotly config and fetch helper
│   └── images/                   author photos, logo, favicons, study area map, QR
└── templates/
    ├── base.html                 navbar, footer, CDN links
    ├── index.html                landing page
    ├── study_area.html           Leaflet map and station table
    ├── methodology.html          pipeline, features, model rationale
    ├── results.html              twelve-model comparison
    ├── demo.html                 interactive prediction form
    └── author.html               publication card, authors, BibTeX
```

---

## Routes

| Method | Path | Description |
|---|---|---|
| GET | `/` | Landing page with key metrics |
| GET | `/study-area` | Leaflet map, 13 stations |
| GET | `/methodology` | Pipeline and feature importance |
| GET | `/results` | Full twelve-model comparison |
| GET | `/demo` | Prediction form |
| GET | `/author` | Publication and authors |

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/api/stations` | The 13 meteorological stations with coordinates and elevation |
| GET | `/api/models` | The twelve models' metrics, sorted by RMSE |
| GET | `/api/feature-importance` | Top XGBoost feature importances |
| POST | `/api/predict` | Minimum temperature prediction and frost probability |

Example prediction:

```bash
curl -X POST https://frost.ginit.dev/api/predict \
  -H "Content-Type: application/json" \
  -d '{"station":"Puno","t_min_prev":2.5,"t_max_prev":15.0,"month":7}'
```

```json
{
  "station": "Puno",
  "elevation": 3825,
  "t_min_predicted": 0.75,
  "frost_probability": 27.3,
  "is_frost": false,
  "severity": "Sin helada",
  "confidence_interval": [-1.03, 2.53],
  "model_used": "XGBoost (post data-leakage correction)",
  "rmse": 1.78,
  "r2": 0.918,
  "features_used": 26
}
```

The demo serves the standalone XGBoost model (RMSE 1.78 °C), not the ensemble
(RMSE 1.65 °C): the ensemble needs LSTM and Random Forest artifacts that are too heavy
to serve interactively.

---

## Deployment

In production the app runs under Gunicorn behind Nginx, as a systemd unit:

```bash
gunicorn --workers 3 --bind 127.0.0.1:9003 --timeout 120 app:app
```

Nginx serves `static/` directly and proxies everything else. HTTPS via Let's Encrypt.

---

## Author photos

`static/images/` holds `autor.jpeg`, `coautor_dina.jpg` and `coautor_fred.jpg`,
square crops at 400×400. The paths are declared in the `author_info` dict in `app.py`;
`author.html` degrades gracefully if a file is missing.
