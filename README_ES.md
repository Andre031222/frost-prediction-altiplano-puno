# Predicción de heladas en el Altiplano peruano

Código, datos y notebooks reproducibles del estudio que compara doce modelos
estadísticos, de aprendizaje automático y de aprendizaje profundo para predecir la
temperatura mínima diaria y la ocurrencia de heladas en el Altiplano de Puno
(3,808–4,470 m s. n. m.).

[![DOI](https://img.shields.io/badge/DOI-10.14569%2FIJACSA.2025.0160992-1d4ed8?style=flat-square)](https://doi.org/10.14569/IJACSA.2025.0160992)
[![IJACSA](https://img.shields.io/badge/IJACSA-Vol._16_No._9_%282025%29-64748b?style=flat-square)](https://thesai.org/Publications/ViewPaper?Volume=16&Issue=9&Code=ijacsa&SerialNo=92)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-15803d?style=flat-square)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square)](https://www.python.org/)
[![Demo](https://img.shields.io/badge/Demo-frost.ginit.dev-0f2444?style=flat-square)](https://frost.ginit.dev)

**Publicado en:** International Journal of Advanced Computer Science and Applications
(IJACSA), Vol. 16, No. 9, 2025 · DOI [10.14569/IJACSA.2025.0160992](https://doi.org/10.14569/IJACSA.2025.0160992)

Este repositorio contiene el código y los datos. El artículo lo distribuye la revista
bajo licencia CC BY 4.0 y no se replica aquí.

* * *

## Resumen

La helada es la principal amenaza climática para la agricultura del altiplano peruano:
afecta a cerca del 74 % de las comunidades rurales de Puno, con hasta 180 noches de
helada al año y mínimas de hasta -25.7 °C en Mazocruz. El estudio responde a una
pregunta concreta: ¿pueden el aprendizaje automático y el profundo superar a los
métodos estadísticos tradicionales lo suficiente como para sostener un sistema
operativo de alerta temprana en condiciones tropicales de gran altitud?

![Las 13 estaciones meteorológicas del Altiplano de Puno, coloreadas por altitud](figures/paper/study_area_map.png)

*Las 13 estaciones, coloreadas por altitud, desde Desaguadero (3,808 m) en la frontera
con Bolivia hasta Crucero Alto (4,470 m). El lago Titicaca en azul.*

Se entrenan y evalúan doce modelos sobre los mismos datos, con partición cronológica:

| Familia | Modelos |
|---|---|
| Estadísticos | SARIMAX, Holt-Winters, Prophet, STL+ARIMA |
| Aprendizaje automático | Random Forest, SVM, XGBoost |
| Aprendizaje profundo | MLP, LSTM, 1D-CNN |
| Híbridos y combinados | SARIMA+ANN, Ensemble (XGBoost + LSTM + RF, promedio ponderado) |

La entrada es el reanálisis satelital NASA POWER (2000–2025) de 13 estaciones,
122,148 observaciones diarias, ampliadas a 102 variables derivadas. La variable
objetivo es la temperatura mínima diaria (regresión) y la ocurrencia de helada,
definida como T_mín ≤ 0 °C (clasificación).

* * *

## Resultados principales

![Comparación de los doce modelos: RMSE, MAE, R² y TSS](figures/paper/model_performance_comparison.png)

*RMSE, MAE, R² y TSS de detección de heladas. Azul: aprendizaje automático y profundo.
Rojo: modelos estadísticos de referencia.*

Conjunto de prueba (2024 – septiembre de 2025), 8,190 observaciones:

| Modelo | RMSE (°C) | MAE (°C) | R² | Precisión | Recall | F1 | TSS |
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

TSS (True Skill Score) = Recall + Especificidad − 1, la métrica de destreza habitual
en pronóstico meteorológico de eventos.

- El ensamble mejora el RMSE en un 35 % frente al mejor modelo estadístico y alcanza
  TSS = 0.87, dentro del rango considerado utilizable para alertas operativas.
- Todos los modelos de ML/DL superan a todos los estadísticos, lo que responde
  afirmativamente a la pregunta de investigación en este contexto.
- El recall de LSTM (0.88) supera al de XGBoost (0.86): los modelos recurrentes siguen
  mejor los episodios de helada de varios días, aunque su error puntual sea algo mayor.
- Intervalo de predicción bootstrap al 95 % del ensamble: ±0.80 °C.

### Qué usa realmente el modelo

![Las 15 variables más importantes según XGBoost](figures/paper/feature_importance_xgboost.png)

Domina la memoria térmica: la temperatura mínima del día anterior (`tmin_lag1`, 0.276)
más las medias móviles de 3 y 7 días de la mínima, libres de fuga (`tmin_ma3_safe` 0.248
y `tmin_ma7_safe` 0.161), concentran cerca de dos tercios de la ganancia del modelo. El
enfriamiento radiativo nocturno del Altiplano está fuertemente autocorrelacionado entre
noches consecutivas. La humedad y la presión entran solo a través de sus rezagos, con
una participación pequeña cada una.

### En contexto internacional

![RMSE frente a estudios publicados y modelos de referencia](figures/paper/international_benchmarking.png)

Con 1.78 °C, el XGBoost por sí solo queda por debajo del umbral de 2 °C que suele
tomarse como aprovechable en agricultura, cerca de los resultados publicados para
regiones templadas con redes de observación más densas, y muy por delante del ARIMA
clásico (3.20 °C) y del modelo de persistencia (4.50 °C) sobre estos datos.

### Sobre la fuga de datos

Una versión temprana del pipeline calculaba las estadísticas móviles sin desplazamiento,
por lo que `tmin_ma3` correlacionaba a r = 0.966 con el objetivo y producía un RMSE
inverosímil de 0.116 °C. Todas las variables de rezago y media móvil se reconstruyeron
con un `shift(1)` explícito y los modelos se reentrenaron. Las cifras anteriores
provienen del pipeline corregido; el notebook
[`07_data_leakage_fix_retraining.ipynb`](notebooks/07_data_leakage_fix_retraining.ipynb)
documenta el diagnóstico y la corrección.

* * *

## Estructura del repositorio

```
.
├── data/
│   ├── raw/nasa_power/       13 archivos NASA POWER por estación (2000-2025)
│   ├── raw/meteorological_stations_coordinates.csv
│   ├── processed/            metadatos de preprocesamiento y lista de variables (JSON)
│   └── README.md             diccionario de variables y tabla de estaciones
├── notebooks/                el análisis completo, en orden de ejecución
├── figures/paper/            figuras publicadas en el artículo
├── webapp/                   dashboard Flask y modelo de la demo
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

Los modelos entrenados y las tablas de resultados intermedias no se versionan: se
regeneran al ejecutar los notebooks. La única excepción es el modelo XGBoost que sirve
la demo web, guardado en `webapp/model/` para que el dashboard funcione sin reentrenar.

* * *

## Instalación

Se requiere Python 3.11 (las versiones fijadas del stack científico no tienen ruedas
para versiones más nuevas).

```bash
git clone https://github.com/Andre031222/frost-prediction-altiplano-puno.git
cd frost-prediction-altiplano-puno

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Comprobación del entorno:

```bash
python -c "import numpy, pandas, sklearn, xgboost, tensorflow; print('ok')"
```

* * *

## Reproducir los resultados

Ejecute los notebooks en este orden. Cada uno escribe lo que lee el siguiente.

| # | Notebook | Qué hace |
|---|---|---|
| 0 | `download_and_preprocess_corrected.ipynb` | Descarga las 13 estaciones de la API de NASA POWER y arma la tabla maestra. Puede omitirse si usa los CSV ya incluidos en `data/raw/nasa_power/`. |
| 1 | `01_data_preprocessing.ipynb` | Limpieza, control de rangos físicos, 102 variables derivadas y partición cronológica |
| 2 | `02_eda_analysis.ipynb` | Tendencias temporales, frecuencia de heladas por estación y altitud, descomposición estacional |
| 3 | `03_statistical_models.ipynb` | SARIMAX, Holt-Winters, Prophet, STL+ARIMA |
| 4 | `04_ml_models.ipynb` | Random Forest, SVM y XGBoost con búsqueda de hiperparámetros |
| 5 | `05_complete_models_ensemble.ipynb` | MLP, LSTM, 1D-CNN y el ensamble ponderado; comparación completa |
| 6 | `06_post_hoc_analysis_validation_complete.ipynb` | Intervalos bootstrap, diagnóstico de residuos, validación por estación, comparación internacional |
| 7 | `07_data_leakage_fix_retraining.ipynb` | Diagnóstico de la fuga de datos y reentrenamiento corregido |
| 8 | `08_FiguresforLaTeXPublication.ipynb` | Regenera las figuras publicadas en `figures/paper/` |

Los notebooks se guardan sin salidas de ejecución, de modo que una corrida limpia
reproduce cada número y cada figura del artículo en lugar de mostrar resultados
almacenados.

### Diseño de validación

```
2000                    2021          2023      sep 2025
 |-----------------------|-------------|----------|
    ENTRENAMIENTO          VALIDACIÓN    PRUEBA
      104,468 obs          9,490 obs   8,190 obs
```

La partición es estrictamente cronológica: ninguna información futura llega al
entrenamiento. La codificación one-hot por estación y la codificación cíclica de fechas
controlan la estructura espacial y estacional.

* * *

## Aplicación web

Dashboard Flask que presenta el estudio y ejecuta predicciones en vivo con el modelo
XGBoost corregido (26 variables): <https://frost.ginit.dev>

```bash
cd webapp
pip install -r requirements.txt
python app.py                   # http://localhost:5000
```

En producción corre detrás de Gunicorn y Nginx:

```bash
gunicorn --workers 3 --bind 127.0.0.1:9003 app:app
```

Las versiones de `webapp/requirements.txt` están fijadas al entorno de entrenamiento
(scikit-learn 1.5.2, XGBoost 2.1.1). Actualizarlas invalida el modelo serializado.

* * *

## Datos

Fuente: [NASA POWER](https://power.larc.nasa.gov/), reanálisis diario de 0.5° × 0.5°,
endpoint `https://power.larc.nasa.gov/api/temporal/daily/point`.

| Parámetro | Valor |
|---|---|
| Periodo | 1 de enero de 2000 – 21 de septiembre de 2025 |
| Estaciones | 13 (Puno, Juliaca, Azángaro, Ayaviri, Macusani, Mazocruz, Lampa, Yunguyo, Juli, Desaguadero, Cojata, Crucero, Crucero Alto) |
| Altitud | 3,808 – 4,470 m s. n. m. |
| Observaciones | 122,148 registros diarios |
| Tasa de heladas | 34.1 % de días con T_mín ≤ 0 °C |
| Variables | T2M_MIN, T2M_MAX, T2M, RH2M, WS2M, PS, PRECTOTCORR |

Los archivos crudos por estación se versionan aquí para que el pipeline reproduzca de
forma exacta, sin depender de que la API siga disponible. En
[`data/README.md`](data/README.md) está el diccionario completo de variables y las
coordenadas de las estaciones. Los datos de NASA POWER son de dominio público.

* * *

## Autores

Universidad Nacional del Altiplano de Puno, Perú — Ingeniería Estadística e Informática.

En el orden del artículo publicado.

| Autor | ORCID |
|---|---|
| Richar Andre Vilca Solorzano | [0009-0003-2385-5263](https://orcid.org/0009-0003-2385-5263) |
| Dina Maribel Yana Yucra | [0009-0003-6218-2735](https://orcid.org/0009-0003-6218-2735) |
| Fred Torres Cruz | [0000-0003-0834-6834](https://orcid.org/0000-0003-0834-6834) |

* * *

## Cómo citar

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

`CITATION.cff` contiene los mismos metadatos en formato legible por máquina.

* * *

## Limitaciones

- NASA POWER es reanálisis, no medición de estación: los efectos de microclima local
  (acumulación de aire frío en fondos de valle, influencia del lago Titicaca) quedan
  suavizados.
- El periodo de prueba cubre menos de dos años, por lo que los resultados sobre eventos
  extremos poco frecuentes tienen incertidumbre amplia.
- Los modelos están calibrados para el Altiplano de Puno; trasladarlos a otras regiones
  de altura exige recalibración.
- La celda de 0.5° es gruesa frente a la distancia entre estaciones vecinas.

* * *

## Licencia

Código y documentación: MIT, ver [LICENSE](LICENSE).
El artículo publicado es CC BY 4.0 y pertenece a IJACSA.
Los datos de NASA POWER son de dominio público.

English version of this document: [README.md](README.md).
