# Preprocessing, EDA y Feature Engineering

Este directorio contiene los artefactos generados por el notebook
[`01_kaggle_preprocessing_eda_feature_engineering.executed.ipynb`](../../01_kaggle_preprocessing_eda_feature_engineering.executed.ipynb).
El notebook prepara los datos del reto de deteccion de afirmaciones politicas falsas para fases posteriores de modelado.

No entrena un modelo final. Su objetivo es dejar los datos limpios, explorados, transformados y exportados de forma reproducible.

## Contexto del notebook

Entradas usadas:

- `2025-26-false-political-claim-detection/train.csv`
- `2025-26-false-political-claim-detection/test_nolabel.csv`
- `sample_submission.csv` detectado durante la exploracion

Tamanos leidos por el notebook:

- Train: `(8950, 8)`
- Test: `(3836, 7)`
- Sample submission detectado: `(4070, 2)`

Columnas principales:

- Identificador: `id`
- Texto base: `statement`
- Etiqueta original: `label`
- Etiqueta binaria generada: `label_bin`
- Metadatos categoricos: `subject`, `speaker`, `speaker_job`, `state_info`, `party_affiliation`

## Trabajo realizado

### 1. Carga y configuracion

El notebook define una configuracion central con rutas, columnas, parametros de limpieza, split de validacion y parametros de TF-IDF. La salida local se fija en `outputs/preprocessing`.

Parametros principales:

- `random_state`: `42`
- `validation_size`: `0.20`
- Texto usado para TF-IDF: `text_combined`
- TF-IDF por palabras: n-gramas `(1, 2)`, `min_df=2`, `max_df=0.95`, maximo `80000` features
- TF-IDF por caracteres: n-gramas `(3, 5)`, maximo `60000` features
- Target encoding: desactivado (`use_target_encoding=false`)

### 2. Exploracion inicial

Se revisan tipos, distribuciones, longitudes del texto y cardinalidad de variables categoricas.

Distribucion de la etiqueta original:

| label | count | pct |
|---:|---:|---:|
| 1 | 5795 | 64.75 |
| 0 | 3155 | 35.25 |

El notebook detecta desbalance de clases, con ratio aproximado `1.837`.

Cardinalidad categorica inicial:

| columna | valores unicos | missing |
|---|---:|---:|
| `subject` | 3409 | 0.00% |
| `speaker` | 2634 | 0.00% |
| `speaker_job` | 1090 | 27.73% |
| `state_info` | 78 | 21.56% |
| `party_affiliation` | 24 | 0.00% |

### 3. Missing values y duplicados

Antes del procesamiento, las columnas con nulos relevantes eran:

| dataset | columna | missing |
|---|---|---:|
| train | `speaker_job` | 27.73% |
| train | `state_info` | 21.56% |
| test | `speaker_job` | 28.21% |
| test | `state_info` | 21.32% |

Tambien se detectan duplicados:

- Train: `11` statements duplicados.
- Test: `1` statement duplicado.
- Train: `3` statements duplicados tienen etiquetas contradictorias.

Este ultimo punto queda como riesgo para modelado, porque puede introducir ruido en entrenamiento/validacion.

### 4. Procesamiento de etiqueta

Se crea `label_bin` a partir de `label`:

| label | label_bin |
|---:|---:|
| 0 | 1 |
| 1 | 0 |

Distribucion final:

| label_bin | count | pct |
|---:|---:|---:|
| 0 | 3155 | 35.25 |
| 1 | 5795 | 64.75 |

### 5. Limpieza de texto

Se genera `statement_clean` de forma conservadora:

- Conversion a minusculas.
- Normalizacion unicode.
- Limpieza de entidades HTML y caracteres invisibles.
- Conservacion de puntuacion.
- Conservacion de numeros.
- Sin stemming.
- Sin lemmatization.

Tambien se crea `statement_missing`, que marca si el texto original estaba ausente. En esta ejecucion no habia statements nulos en train ni test.

### 6. Feature engineering textual

Se crean 14 variables numericas a partir del texto:

- `char_count`
- `word_count`
- `unique_word_count`
- `avg_word_length`
- `punctuation_count`
- `exclamation_count`
- `question_count`
- `uppercase_ratio`
- `digit_count`
- `digit_ratio`
- `contains_url`
- `contains_number`
- `stopword_ratio`
- `lexical_diversity`

Resumen destacado en train:

- Longitud media: `107.32` caracteres.
- Media de palabras: `18.43`.
- `37.87%` de statements contienen numeros.
- Diversidad lexica media: `0.936`.

### 7. Procesamiento categorico

Se limpian las categoricas y se crean columnas derivadas:

- `subject_clean`
- `subject_primary`
- `subject_list`
- `subject_count`
- `speaker_clean`
- `speaker_job_clean`
- `state_info_clean`
- `party_affiliation_clean`

Los nulos categoricos se sustituyen por `unknown`.

Tambien se crea `text_combined`, que concatena texto y metadatos en una unica cadena preparada para modelos NLP:

```text
statement: ... subject: ... speaker: ... job: ... state: ... party: ...
```

Cardinalidad tras la limpieza:

| columna | valores unicos |
|---|---:|
| `subject_clean` | 3409 |
| `subject_primary` | 139 |
| `speaker_clean` | 2634 |
| `speaker_job_clean` | 1017 |
| `state_info_clean` | 62 |
| `party_affiliation_clean` | 24 |

### 8. Split train/validation

Se realiza split estratificado:

- Train split: `(7160, 34)`
- Validation split: `(1790, 34)`
- Proporcion de clases conservada:
  - `label_bin=0`: `35.25%`
  - `label_bin=1`: `64.75%`

### 9. Preparacion TF-IDF y features tabulares

Se preparan tres familias de datasets:

- `classic_text_dataset`: texto (`statement` / `text_combined`) y etiqueta.
- `tabular_dataset`: features numericas + categoricas codificadas.
- `combined_dataset`: TF-IDF + features tabulares.
- `transformer_*_df`: `id`, `text_combined` y `label_bin` cuando esta disponible.

Shapes reportadas:

| matriz | shape |
|---|---|
| Word TF-IDF train | `(7160, 26029)` |
| Char TF-IDF train | `(7160, 60000)` |
| Combined TF-IDF train | `(7160, 86029)` |
| Numeric features | `(7160, 16)` |
| Tabular train | `(7160, 43)` |
| Combined TF-IDF + tabular train | `(7160, 86072)` |

Codificacion categorica:

- One-hot: `party_affiliation_clean`
- Frequency encoding: `subject_clean`, `subject_primary`, `speaker_clean`, `speaker_job_clean`, `state_info_clean`
- Target encoding: no usado en esta ejecucion.

## Ficheros generados

| fichero | tamano aprox. | contexto |
|---|---:|---|
| [`train_processed.csv`](train_processed.csv) | 6.7 MB | Train completo tras el preprocesado. Incluye columnas originales, `label_bin`, texto limpio, features textuales, categoricas limpias y `text_combined`. Util para inspeccion, depuracion y trazabilidad. |
| [`test_processed.csv`](test_processed.csv) | 2.8 MB | Test completo tras aplicar las mismas transformaciones disponibles sin etiqueta. Mantiene `id` para generar submissions. |
| [`train_features.parquet`](train_features.parquet) | 2.7 MB | Subconjunto compacto del train con columnas utiles para modelado: identificador, etiquetas, texto limpio/combinado, features numericas y categoricas limpias. Preferible para cargar rapido en pandas. |
| [`test_features.parquet`](test_features.parquet) | 1.2 MB | Subconjunto compacto del test equivalente a `train_features.parquet`, sin columnas de etiqueta. Pensado para inferencia/submission. |
| [`tfidf_vectorizer.pkl`](tfidf_vectorizer.pkl) | 4.9 MB | Artefacto serializado con `word_vectorizer`, `char_vectorizer` y la columna fuente `text_source_col`. Permite transformar nuevos textos con el mismo vocabulario TF-IDF entrenado. |
| [`encoders.pkl`](encoders.pkl) | 243 KB | Artefacto serializado con el pipeline numerico, one-hot encoder, frequency encoder, columnas numericas y columnas categoricas usadas. Permite replicar la transformacion tabular. |
| [`preprocessing_config.json`](preprocessing_config.json) | 2.2 KB | Configuracion reproducible del preprocesado: parametros, rutas, columnas generadas, columnas numericas, categoricas de baja/alta cardinalidad y opciones TF-IDF. |

## Columnas creadas

El notebook crea 26 columnas nuevas:

```text
avg_word_length
char_count
contains_number
contains_url
digit_count
digit_ratio
exclamation_count
label_bin
lexical_diversity
party_affiliation_clean
punctuation_count
question_count
speaker_clean
speaker_job_clean
state_info_clean
statement_clean
statement_missing
stopword_ratio
subject_clean
subject_count
subject_list
subject_primary
text_combined
unique_word_count
uppercase_ratio
word_count
```

## Uso recomendado en modelado

Para modelos lineales o SVM:

- Usar `tfidf_vectorizer.pkl` para transformar `text_combined`.
- Empezar con Logistic Regression o Linear SVM sobre word + char TF-IDF.

Para modelos tabulares:

- Usar `train_features.parquet` y `test_features.parquet`.
- Reutilizar `encoders.pkl` para aplicar imputacion, escalado y codificacion categorica.
- Probar LightGBM/XGBoost con las features tabulares o con la matriz combinada.

Para transformers:

- Usar `text_combined` como texto de entrada.
- Mantener `id` para reconstruir la submission final.

## Riesgos y notas

- Hay desbalance de clases: `label_bin=1` representa `64.75%`.
- Existen `3` statements duplicados con etiquetas contradictorias en train.
- `sample_submission.csv` detectado tiene `4070` filas, mientras que `test_nolabel.csv` tiene `3836`; conviene validar la plantilla final de submission antes de entregar predicciones.
- Los artefactos `.pkl` dependen de las versiones de `scikit-learn`/`joblib` usadas al generarlos.
