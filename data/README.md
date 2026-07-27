# Datos — Frost Prediction Altiplano

Paper: DOI [10.14569/IJACSA.2025.0160992](https://thesai.org/Publications/ViewPaper?Volume=16&Issue=9&Code=ijacsa&SerialNo=92)

## Estructura

```
data/
├── raw/
│   ├── nasa_power/                        13 estaciones NASA POWER diario 2000-2025
│   │   └── POWER_Point_Daily_*.csv        descarga original (~450 KB c/u)   [versionado]
│   └── meteorological_stations_coordinates.csv  coordenadas de las 13 estaciones [versionado]
└── processed/
    ├── feature_columns.json               lista de las 102 variables del pipeline  [versionado]
    ├── preprocessing_info.json            parámetros del escalador                 [versionado]
    ├── preprocessing_metadata.json        metadatos del split y las transformaciones [versionado]
    ├── X_train.npy / X_val.npy / X_test.npy   arrays de variables (~78/7/6 MB)  [regenerable]
    ├── y_train.npy / y_val.npy / y_test.npy   arrays objetivo                   [regenerable]
    └── train_data*.csv / val_data*.csv / test_data*.csv   splits tabulares      [regenerable]
```

Se versiona lo que hace falta para reproducir: los CSV crudos de NASA POWER, las
coordenadas y los metadatos del preprocesamiento. Las tablas maestras combinadas
(`master_data.csv`, `datos_maestros_completos.csv`) y los arrays de los splits son
derivados: los generan los notebooks 0 y 1.

## Fuente de datos

**NASA POWER (Prediction Of Worldwide Energy Resources)**  
Resolución temporal: diaria · Período: 2000-01-01 → 2025-09-21  
Variables: `T2M_MIN`, `T2M_MAX`, `T2M`, `RH2M`, `PS`, `WS2M`, `PRECTOTCORR`  
API: https://power.larc.nasa.gov/

### Estaciones (13 sitios del Altiplano de Puno, Perú)

| Estación        | Lat (°S) | Lon (°W) | Alt (m.s.n.m.) |
|-----------------|----------|----------|----------------|
| Puno            | -15.840  | -70.020  | 3825           |
| Juliaca         | -15.490  | -70.130  | 3824           |
| Azangaro        | -14.890  | -70.100  | 3859           |
| Ayaviri         | -15.250  | -69.290  | 3918           |
| Macusani        | -14.083  | -70.433  | 4345           |
| Mazocruz        | -16.742  | -69.716  | 3990           |
| Lampa           | -15.350  | -70.367  | 3872           |
| Yunguyo         | -16.250  | -69.083  | 3826           |
| Juli            | -16.217  | -69.450  | 3812           |
| Desaguadero     | -16.566  | -69.042  | 3808           |
| Cojata          | -15.020  | -69.370  | 4320           |
| Crucero         | -14.345  | -70.032  | 4130           |
| Crucero Alto    | -15.779  | -70.918  | 4470           |

## Cómo regenerar `data/processed/`

Los arrays y splits de `processed/` **no se incluyen en el repositorio** (son derivados regenerables y pesan ~270 MB). Para recrearlos:

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar notebooks en orden
jupyter notebook notebooks/download_and_preprocess_corrected.ipynb
jupyter notebook notebooks/01_data_preprocessing.ipynb
```

El notebook `01_data_preprocessing.ipynb` aplica la ingeniería de features (102 features con lags, medias móviles, desviación estándar y codificación cíclica) y genera los splits train/val/test.

> **Nota sobre fuga de datos:** la versión inicial del pipeline tenía una fuga (medias
> móviles sin `shift(1)`). El notebook `07_data_leakage_fix_retraining.ipynb` corrige el
> problema y reentrena. Los modelos resultantes son la versión final libre de fuga; el
> XGBoost corregido que sirve la webapp está en `webapp/model/`.
