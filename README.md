# Frost Prediction in the Peruvian Altiplano

Reproducible code, data and notebooks for a twelve-model benchmark of statistical,
machine learning and deep learning approaches to daily minimum temperature and
frost prediction over the Puno Altiplano (3,808–4,470 m a.s.l.).

[![DOI](https://img.shields.io/badge/DOI-10.14569%2FIJACSA.2025.0160992-1d4ed8?style=flat-square)](https://doi.org/10.14569/IJACSA.2025.0160992)
[![IJACSA](https://img.shields.io/badge/IJACSA-Vol._16_No._9_%282025%29-64748b?style=flat-square)](https://thesai.org/Publications/ViewPaper?Volume=16&Issue=9&Code=ijacsa&SerialNo=92)
[![License: MIT](https://img.shields.io/badge/License-MIT-15803d?style=flat-square)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square)](https://www.python.org/)
[![Live demo](https://img.shields.io/badge/Live_demo-frost.ginit.dev-0f2444?style=flat-square)](https://frost.ginit.dev)

**Published in:** International Journal of Advanced Computer Science and Applications (IJACSA),
Vol. 16, No. 9, 2025 · DOI [10.14569/IJACSA.2025.0160992](https://doi.org/10.14569/IJACSA.2025.0160992)

This repository holds the code and data. The article itself is distributed by the
journal under CC BY 4.0 and is not mirrored here.

* * *

## Overview

Frost is the main climate hazard for agriculture in the Peruvian highlands: it affects
roughly 74% of rural communities in the Puno region, with up to 180 frost nights per
year and minimum temperatures down to -25.7 °C at Mazocruz. The study asks whether
machine learning and deep learning can outperform traditional statistical forecasting
under extreme high-altitude tropical conditions by enough to support an operational
early warning system.

![The 13 meteorological stations of the Puno Altiplano, coloured by elevation](figures/paper/study_area_map.png)

*The 13 stations, coloured by elevation, from Desaguadero (3,808 m) on the Bolivian
border to Crucero Alto (4,470 m). Lake Titicaca in blue.*

Twelve models are trained and evaluated on the same data, split chronologically:

| Family | Models |
|---|---|
| Statistical | SARIMAX, Holt-Winters, Prophet, STL+ARIMA |
| Machine learning | Random Forest, SVM, XGBoost |
| Deep learning | MLP, LSTM, 1D-CNN |
| Hybrid / combined | SARIMA+ANN, Ensemble (XGBoost + LSTM + RF, weighted average) |

Input is NASA POWER satellite reanalysis (2000–2025) for 13 stations, 122,148 daily
observations, expanded into 102 engineered features. The target is daily minimum
temperature (regression) and frost occurrence, defined as T_min ≤ 0 °C (classification).

* * *

## Key results

![Model performance comparison: RMSE, MAE, R² and TSS for the twelve models](figures/paper/model_performance_comparison.png)

*RMSE, MAE, R² and frost-detection TSS. Blue: machine learning and deep learning.
Red: statistical baselines.*

Test set (2024 – September 2025), 8,190 observations:

| Model | RMSE (°C) | MAE (°C) | R² | Precision | Recall | F1 | TSS |
|---|---|---|---|---|---|---|---|
| **Ensemble** | **1.65** | **1.12** | **0.931** | **0.91** | **0.89** | **0.90** | **0.87** |
| XGBoost | 1.78 | 1.19 | 0.918 | 0.89 | 0.86 | 0.87 | 0.81 |
| Random Forest | 1.83 | 1.24 | 0.912 | 0.88 | 0.85 | 0.86 | 0.79 |
| LSTM | 1.89 | 1.31 | 0.905 | 0.87 | 0.88 | 0.87 | 0.80 |
| CNN-1D | 1.96 | 1.38 | 0.897 | 0.86 | 0.83 | 0.84 | 0.77 |
| SVM | 2.15 | 1.58 | 0.871 | 0.83 | 0.78 | 0.80 | 0.71 |
| SARIMA+ANN | 2.21 | 1.65 | 0.862 | 0.84 | 0.79 | 0.81 | 0.73 |
| MLP | 2.28 | 1.71 | 0.848 | 0.82 | 0.76 | 0.79 | 0.70 |
| Prophet | 2.31 | 1.76 | 0.842 | 0.81 | 0.75 | 0.78 | 0.69 |
| STL+ARIMA | 2.38 | 1.82 | 0.836 | 0.80 | 0.74 | 0.77 | 0.67 |
| SARIMAX | 2.52 | 1.89 | 0.821 | 0.79 | 0.72 | 0.75 | 0.65 |
| Holt-Winters | 3.14 | 2.41 | 0.758 | 0.71 | 0.68 | 0.69 | 0.58 |

TSS (True Skill Score) = Recall + Specificity − 1, the standard skill metric for
meteorological event forecasting.

- The ensemble improves RMSE by 35% over the best statistical baseline and reaches
  TSS = 0.87, within the range considered usable for operational warnings.
- Every ML/DL model beats every statistical model, which answers the research question
  in the affirmative for this setting.
- LSTM recall (0.88) exceeds XGBoost (0.86): recurrent models track multi-day frost
  episodes better, even though their point error is slightly higher.
- Ensemble 95% bootstrap prediction interval: ±0.80 °C.

### What the model actually uses

![Top 15 XGBoost feature importances](figures/paper/feature_importance_xgboost.png)

Thermal memory dominates: the previous day's minimum temperature (`tmin_lag1`, 0.276)
plus the leakage-free 3- and 7-day moving averages of the minimum (`tmin_ma3_safe` 0.248,
`tmin_ma7_safe` 0.161) account for roughly two thirds of the model's gain. Nocturnal
radiative cooling in the Altiplano is strongly autocorrelated across consecutive nights.
Humidity and pressure enter only through their lags, with a small share each.

### In international context

![RMSE compared with published studies and naive baselines](figures/paper/international_benchmarking.png)

At 1.78 °C the standalone XGBoost sits below the 2 °C threshold usually taken as
agriculturally usable, close to results reported for temperate regions with denser
observation networks, and well ahead of classical ARIMA (3.20 °C) and persistence
(4.50 °C) on this data.

### On data leakage

An early version of the pipeline computed rolling statistics without shifting, so
`tmin_ma3` correlated at r = 0.966 with the target and produced an implausible RMSE of
0.116 °C. Every lag and rolling feature was rebuilt with an explicit `shift(1)`, and all
models were retrained. The numbers above come from the corrected pipeline;
[`notebooks/07_data_leakage_fix_retraining.ipynb`](notebooks/07_data_leakage_fix_retraining.ipynb)
documents the diagnosis and the fix.

* * *

## Repository structure

```
.
├── data/
│   ├── raw/nasa_power/       13 NASA POWER station files (2000-2025)
│   ├── raw/meteorological_stations_coordinates.csv
│   ├── processed/            preprocessing metadata and feature list (JSON)
│   └── README.md             variable dictionary and station table
├── notebooks/                the full analysis, in execution order
├── figures/paper/            figures published in the article
├── webapp/                   Flask dashboard and demo model
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

Trained model artifacts and intermediate result tables are not versioned: they are
regenerated by running the notebooks. The single exception is the XGBoost model served
by the web demo, kept in `webapp/model/` so the dashboard runs without retraining.

* * *

## Installation

Python 3.11 is required (the pinned scientific stack has no wheels for newer versions).

```bash
git clone https://github.com/Andre031222/frost-prediction-altiplano-puno.git
cd frost-prediction-altiplano-puno

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Verify the environment:

```bash
python -c "import numpy, pandas, sklearn, xgboost, tensorflow; print('ok')"
```

* * *

## Reproducing the results

Run the notebooks in this order. Each one writes what the next one reads.

| # | Notebook | What it does |
|---|---|---|
| 0 | `download_and_preprocess_corrected.ipynb` | Pulls the 13 stations from the NASA POWER API and builds the master table. Skip it if you use the CSVs already in `data/raw/nasa_power/`. |
| 1 | `01_data_preprocessing.ipynb` | Cleaning, physical range checks, 102 engineered features, chronological train/val/test split |
| 2 | `02_eda_analysis.ipynb` | Temporal trends, frost frequency by station and elevation, seasonal decomposition |
| 3 | `03_statistical_models.ipynb` | SARIMAX, Holt-Winters, Prophet, STL+ARIMA |
| 4 | `04_ml_models.ipynb` | Random Forest, SVM, XGBoost with hyperparameter search |
| 5 | `05_complete_models_ensemble.ipynb` | MLP, LSTM, 1D-CNN, and the weighted ensemble; full comparison |
| 6 | `06_post_hoc_analysis_validation_complete.ipynb` | Bootstrap intervals, residual diagnostics, per-station validation, international benchmarking |
| 7 | `07_data_leakage_fix_retraining.ipynb` | Leakage diagnosis and retraining of the corrected models |
| 8 | `08_FiguresforLaTeXPublication.ipynb` | Regenerates the published figures into `figures/paper/` |

Notebooks are stored without execution outputs, so a clean run reproduces every number
and figure from the article rather than displaying cached ones.

### Validation design

```
2000                    2021          2023      Sep 2025
 |-----------------------|-------------|----------|
         TRAIN                 VAL        TEST
      104,468 obs          9,490 obs   8,190 obs
```

The split is strictly chronological — no future information reaches training. Station
one-hot encoding and cyclical date encoding control for spatial and seasonal structure.

* * *

## Web application

A Flask dashboard presenting the study and running live predictions with the corrected
XGBoost model (26 features): <https://frost.ginit.dev>

```bash
cd webapp
pip install -r requirements.txt
python app.py                   # http://localhost:5000
```

In production it runs behind Gunicorn and Nginx:

```bash
gunicorn --workers 3 --bind 127.0.0.1:9003 app:app
```

The versions in `webapp/requirements.txt` are pinned to the training environment
(scikit-learn 1.5.2, XGBoost 2.1.1). Upgrading them invalidates the serialized model.

* * *

## Data

Source: [NASA POWER](https://power.larc.nasa.gov/) daily reanalysis, 0.5° × 0.5°,
endpoint `https://power.larc.nasa.gov/api/temporal/daily/point`.

| Parameter | Value |
|---|---|
| Period | 1 January 2000 – 21 September 2025 |
| Stations | 13 (Puno, Juliaca, Azángaro, Ayaviri, Macusani, Mazocruz, Lampa, Yunguyo, Juli, Desaguadero, Cojata, Crucero, Crucero Alto) |
| Elevation | 3,808 – 4,470 m a.s.l. |
| Observations | 122,148 daily records |
| Frost rate | 34.1% of days with T_min ≤ 0 °C |
| Variables | T2M_MIN, T2M_MAX, T2M, RH2M, WS2M, PS, PRECTOTCORR |

The raw station files are versioned here so the pipeline reproduces exactly, without
depending on the API staying available. See [`data/README.md`](data/README.md) for the
full variable dictionary and station coordinates. NASA POWER data is in the public domain.

* * *

## Authors

Universidad Nacional del Altiplano de Puno, Peru — Ingeniería Estadística e Informática.

Listed in the order of the published article.

| Author | ORCID |
|---|---|
| Richar Andre Vilca Solorzano | [0009-0003-2385-5263](https://orcid.org/0009-0003-2385-5263) |
| Dina Maribel Yana Yucra | [0009-0003-6218-2735](https://orcid.org/0009-0003-6218-2735) |
| Fred Torres Cruz | [0000-0003-0834-6834](https://orcid.org/0000-0003-0834-6834) |

* * *

## Citation

```bibtex
@article{vilca2025frost,
  title   = {Comparative Analysis of Statistical, Machine Learning, and Deep
             Learning Approaches for Frost Prediction in the Peruvian Altiplano},
  author  = {Vilca Solorzano, Richar Andre and
             Yana Yucra, Dina Maribel and
             Torres Cruz, Fred},
  journal = {International Journal of Advanced Computer Science and Applications},
  volume  = {16},
  number  = {9},
  year    = {2025},
  doi     = {10.14569/IJACSA.2025.0160992}
}
```

`CITATION.cff` carries the same metadata in machine-readable form.

* * *

## Limitations

- NASA POWER is reanalysis, not station measurement: local microclimate effects
  (cold air pooling in valley bottoms, lake influence near Titicaca) are smoothed out.
- The test period covers under two years, so results for rare extreme events carry
  wide uncertainty.
- Models are calibrated for the Puno Altiplano; transferring them to other high-altitude
  regions requires recalibration.
- The 0.5° grid cell is coarse relative to the distance between neighbouring stations.

* * *

## License

Code and documentation: MIT, see [LICENSE](LICENSE).
The published article is CC BY 4.0 and belongs to IJACSA.
NASA POWER data is in the public domain.

Spanish version of this document: [README_ES.md](README_ES.md).
