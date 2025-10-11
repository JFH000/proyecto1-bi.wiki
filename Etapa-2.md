# Automatización y uso de modelos de analítica de textos

---

**Objetivo de la Etapa 2**: mejorar el clasificador ODS mediante **aumentación** dirigida a la clase minoritaria, **reentrenamiento** del modelo, y exposición de una **API REST** con endpoints de **predicción** y **reentrenamiento**, acompañada de una **demo web** simple.

---

## 1) Aumentación de datos y reentrenamiento

### 1.1 Datos y modelo base

* **Conjuntos**:

  * `Datos_proyecto.xlsx` (etapa 1, usado para *train/test split*).
  * `Datos_etapa 2.xlsx` (conjunto **nuevo** de prueba externa).
* **Modelo base (etapa 1)**: `best_model_etapa1.pkl` (cargado con `joblib`).
* **Preproceso**: `utils.clean_df(...)` (normaliza textos, elimina duplicados/NaN).
* **Clases ODS**: {**1**: Fin de la pobreza, **3**: Salud y bienestar, **4**: Educación de calidad}.
* **Clase minoritaria detectada**: **ODS 1**.

> **Decisión clave (sin fuga de datos)**: el reentrenamiento **no** usa `Datos_etapa 2.xlsx` como entrenamiento; se mantiene como **prueba externa**.

---

### 1.2 Benchmark del modelo de la Etapa 1 (evaluado en `Datos_etapa 2`)

| Métrica (macro) | Antes (Etapa 1 → eval en `Datos_etapa 2`) |
| --------------- | ----------------------------------------: |
| **Accuracy**    |                                **0.9293** |
| **F1**          |                                **0.9227** |
| **Precision**   |                                **0.9431** |
| **Recall**      |                                **0.9133** |

---

### 1.3 Estrategia de aumentación (solo clase minoritaria)

* **Objetivo**: balancear **ODS 1**.
* **Generador**: `google.genai` (modelo `gemini-2.5-flash`).
* **Semillas**: muestra aleatoria (4–8) de textos **reales** de ODS 1 (para estilo, no copiar).
* **Generación**: 3 tandas (cada una en 2 llamadas para completar 400); total inicial ≈ **995** textos.
* **Limpieza/Deduplicación**: `utils.clean_df`

  * Duplicados eliminados: **500**
  * Únicos tras limpieza: **495**
* **Selección final para reentrenar**: **400** sintéticos (muestreo reproducible).
* **Etiquetado**: todos con **label=1 (ODS 1)**.

**Plantilla de prompt (resumen):**

```
Genera 200 opiniones ciudadanas breves (3-6 oraciones), en español de Colombia,
mapeadas SOLO al ODS {minoritaria} (ODS 1). >350 caracteres, sin datos personales,
variando contextos (urbano/rural). TODAS diferentes. Devuelve lista de strings.
(Se inyectan 4–8 semillas reales solo como referencia de estilo)
```

---

### 1.4 Reentrenamiento (sin fuga de datos)

* **Partición**: a partir de `Datos_proyecto.xlsx` → `train_original`, `test_original`.
* **Aumento de entrenamiento**: `df_total = train_original ⊕ 400_sintéticos_ODS1`.
* **Modelo** (pipeline sklearn):

  * `TfidfVectorizer()`
  * `LinearSVC(C=1, class_weight="balanced", random_state=42)`
* **Ajuste**: `new_model = model.fit(df_total.textos, df_total.labels)`

**Artefactos**:

* Modelo reentrenado (ejemplo del notebook): `first_model.pkl`
* Dataset combinado de referencia: `datos_originales_totales.xlsx` (original ⊕ 400 sintéticos)

---

### 1.5 Resultados

**A) Hold-out interno** (`test_original`, *weighted*):

| Métrica (*weighted*) | Después reentrenar |
| -------------------- | -----------------: |
| **Accuracy**         |         **0.9712** |
| **Precision**        |         **0.9712** |
| **Recall**           |         **0.9712** |
| **F1**               |         **0.9711** |

**B) Prueba externa** (`Datos_etapa 2.xlsx`, *macro*). Comparativa:

| Métrica (macro) | Antes (Etapa 1) | Después (con aumentación) |
| --------------- | --------------: | ------------------------: |
| **Accuracy**    |          0.9293 |                **0.9495** |
| **F1**          |          0.9227 |                **0.9453** |
| **Precision**   |          0.9431 |                **0.9484** |
| **Recall**      |          0.9133 |                **0.9432** |

**Conclusión**: La aumentación dirigida a **ODS 1** mejora todas las métricas en el conjunto externo, en especial **Recall** (+3.0 ptos) y **F1 macro** (+2.3 ptos), reduciendo sesgo hacia clases mayoritarias.

---

## 2) API y Automatización (pipeline)

### 2.1 Endpoints REST (contratos)

#### `POST /predict`

* **Entrada** (JSON):

  ```json
  {
    "instances": [
      {"textos": "La educación debería ser más accesible para todos."},
      {"textos": "Los hospitales necesitan mejor infraestructura."}
    ]
  }
  ```
* **Salida** (JSON, mismo orden):

  ```json
  {
    "predictions": [
      {"label": 4, "proba": 0.87},
      {"label": 3, "proba": 0.79}
    ],
    "model_version_path": "retrain_models/model_YYYYMMDD_HHMMSS.pkl"
  }
  ```

#### `POST /retrain`

* **Entrada** (JSON o archivo procesado por el front):

  ```json
  {
    "records": [
      {"textos": "Programa de transferencias condicionadas...", "label": 1},
      {"textos": "Mejorar atención primaria...", "label": 3}
    ]
  }
  ```

  * El front también soporta subir **.xlsx** con columnas `textos`, `label` (lo procesa con `xlsx` en el navegador y envía JSON al backend). 
* **Salida**: métricas del nuevo entrenamiento y **path de versión**:

  ```json
  {
    "precision": 0.95,
    "recall": 0.94,
    "f1": 0.945,
    "model_version_path": "retrain_models/model_YYYYMMDD_HHMMSS.pkl"
  }
  ```

> **Persistencia y versionado**: cada reentrenamiento guarda un `.pkl` con timestamp en `retrain_models/`. El backend debe actualizar el **modelo activo** para que futuras predicciones usen la última versión (ej.: puntero `ACTIVE_MODEL_PATH` o un `last_model.json`).

**Sugerencias de módulos (conforme a tu repo):**

* `pipelines.py`: creación de pipeline (TF-IDF + LinearSVC).
* `predict.py`: carga del modelo activo y predicción por lote.
* `retrain.py` / `retrain_service.py`: rutina de reentrenamiento, evaluación y guardado de versión.
* `data_store.py` / `last_model.py`: gestión de rutas y “modelo activo”.
* `utils.py`: `clean_df`, validaciones y utilidades.

> **CORS**: si el front corre en `http://localhost:5500` y backend en `http://localhost:8000`, habilita CORS en FastAPI.

### 2.2 Pipeline y logging

* **Secuencia**: preparar datos → entrenar/validar → guardar versión → actualizar activo → registrar entradas/salida/métricas.
* **Trazabilidad**: loguear: timestamp, cantidad de registros, métricas (*accuracy, precision, recall, F1*), y ruta del modelo.
* **Reproducibilidad**: fijar `random_state` y documentar versión de scikit-learn.

---

## 3) Aplicación (front) y justificación

### 3.1 Usuario/rol y proceso de negocio

* **Usuario**: analista o gestor de políticas públicas que clasifica **opiniones ciudadanas** en ODS 1/3/4 para priorización de acciones.
* **Valor**: el sistema transforma feedback libre en **señales tempranas** por ODS y permite **mejorar el modelo** con reentrenamiento de forma controlada.

### 3.2 Demo web mínima

* **Interacción**:

  1. Escriba una opinión en el **textarea** y pulse **Clasificar** → muestra **label** y **probabilidad**.
  2. Para **reentrenar**, cargue un `.xlsx`/`.json` con `textos`, `label` y pulse **Reentrenar modelo**.

  * La página incluye la librería `xlsx` y llama funciones `clasificarTexto()` / `reentrenarDesdeArchivo()` desde `script.js`. 

### 3.3 Riesgos y consideraciones

* **Sesgo** por distribución de clases → mitigado con aumentación dirigida + *class_weight*.
* **Calidad de sintéticos** → revisiones por experto/curaduría; filtros de duplicados y reglas de contenido.
* **Fuga de datos** → no mezclar `Datos_etapa 2.xlsx` en entrenamiento.

---

## 4) Resultados y evidencia

* **Mejoras (macro, prueba externa)**: Accuracy **0.9495** (+2.0 ptos), F1 **0.9453** (+2.3), Recall **0.9432** (+3.0), Precision **0.9484** (+0.5).
* **Hold-out interno (weighted)**: **0.9712** en Accuracy/Precision/Recall y **0.9711** en F1.
* **Sugerencia de video (≤5 min)**:

  1. Predicción de 2–3 opiniones y lectura de probabilidades.
  2. Reentrenamiento con lote pequeño y re-predicción mostrando cambio.
  3. Impacto potencial en priorización de políticas ODS (contexto Colombia).

---

## 5) Trabajo en equipo

* **Roles sugeridos**:

  * *Líder de proyecto* (coordinación y riesgos).
  * *Ingeniero/a de datos* (preparación, aumentación, control de calidad).
  * *Ingeniero/a de software (desarrollo)* (API, persistencia, CORS, despliegue).
  * *Ingeniero/a de software (diseño/resultados)* (métricas, demo, documentación).
* **Distribución de 100 puntos**: detallar contribuciones, horas e hitos.
* **Retos y aprendizajes**: decisiones sobre aumentación, control de duplicados, diseño de contratos `/predict` y `/retrain`.

---

## 7) Estrategias de reentrenamiento (comparativo)

1. **Acumulativo completo (implementado)**

   * **Qué es**: reentrenar con *todo* el histórico + nuevos datos (incluye sintéticos seleccionados).
   * **Ventaja**: máxima cobertura de patrones; estabilidad.
   * **Desventaja**: costo creciente; riesgo de arrastrar ruido/deriva antigua.

2. **Incremental / Online (parcial por lotes)**

   * **Qué es**: entrenar inicialmente y **actualizar** con mini-lotes (si el modelo/featureizador lo soporta: `partial_fit`, etc.).
   * **Ventaja**: eficiente con streams; adapta rápido a novedad.
   * **Desventaja**: riesgo de *catastrophic forgetting* y dependencia del orden de datos.

3. **Ventana deslizante / Ponderación por recencia**

   * **Qué es**: entrenar sólo con últimos *N* meses (o ponderar ejemplos recientes más alto).
   * **Ventaja**: sigue la distribución vigente (concept drift).
   * **Desventaja**: puede perder conocimiento de casos raros pero relevantes.

> En esta entrega se aplicó **(1) Acumulativo completo** con aumentación dirigida a ODS 1.

