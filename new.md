# Etapa 2: Automatización y Uso de Modelos de Analítica de Textos

## Resumen Ejecutivo

La Etapa 2 del proyecto se enfoca en mejorar el clasificador ODS mediante **aumentación dirigida** a la clase minoritaria, **reentrenamiento** del modelo, y exposición de una **API REST** con endpoints de predicción y reentrenamiento, acompañada de una **demo web** simple.

**Objetivo principal**: Transformar feedback libre de opiniones ciudadanas en señales tempranas por ODS para priorización de acciones en políticas públicas.

---

## 1. Aumentación de Datos y Reentrenamiento

### 1.1 Datos y Modelo Base

#### Conjuntos de Datos
- **`Datos_proyecto.xlsx`**: Conjunto original de la Etapa 1, usado para train/test split
- **`Datos_etapa 2.xlsx`**: Conjunto nuevo de prueba externa (NO usado en entrenamiento)
- **`datos_originales_totales.xlsx`**: Dataset combinado (original + 400 sintéticos)

#### Modelo Base
- **Archivo**: `best_model_etapa1.pkl` (cargado con `joblib`)
- **Pipeline**: TF-IDF Vectorizer + LinearSVC con class_weight="balanced"
- **Preproceso**: `utils.clean_df()` (normaliza textos, elimina duplicados/NaN)

#### Clases ODS
- **ODS 1**: Fin de la pobreza
- **ODS 3**: Salud y bienestar  
- **ODS 4**: Educación de calidad

#### Clase Minoritaria Detectada
- **ODS 1** identificada como clase minoritaria mediante análisis de distribución

> **Decisión metodológica clave**: El reentrenamiento NO usa `Datos_etapa 2.xlsx` como entrenamiento para evitar fuga de datos (data leakage). Se mantiene como prueba externa.

### 1.2 Benchmark del Modelo Etapa 1

**Evaluación en `Datos_etapa 2.xlsx` (métricas macro):**

| Métrica | Valor |
|---------|-------|
| **Accuracy** | 0.9293 |
| **F1** | 0.9227 |
| **Precision** | 0.9431 |
| **Recall** | 0.9133 |

### 1.3 Estrategia de Aumentación

#### Objetivo
Balancear la clase **ODS 1** mediante generación de datos sintéticos de alta calidad.

#### Metodología
- **Generador**: Google Gemini 2.5 Flash (`google.genai`)
- **Semillas**: Muestra aleatoria (4-8) de textos reales de ODS 1 para estilo
- **Generación**: 3 tandas de 200 textos cada una (total inicial ≈ 995 textos)
- **Limpieza**: Eliminación de duplicados (500 eliminados, 495 únicos)
- **Selección final**: 400 sintéticos mediante muestreo reproducible
- **Etiquetado**: Todos con label=1 (ODS 1)

#### Plantilla de Prompt
```
Genera 200 opiniones ciudadanas breves (3-6 oraciones), en español de Colombia,
mapeadas SOLO al ODS {minoritaria} (ODS 1). >350 caracteres, sin datos personales,
variando contextos (urbano/rural). TODAS diferentes. Devuelve lista de strings.
(Se inyectan 4-8 semillas reales solo como referencia de estilo)
```

### 1.4 Proceso de Reentrenamiento

#### Partición de Datos
- **Fuente**: `Datos_proyecto.xlsx` → `train_original`, `test_original`
- **Aumento**: `df_total = train_original ⊕ 400_sintéticos_ODS1`

#### Pipeline del Modelo
```python
Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LinearSVC(C=1, class_weight="balanced", random_state=42))
])
```

#### Artefactos Generados
- **Modelo reentrenado**: `first_model.pkl`
- **Dataset combinado**: `datos_originales_totales.xlsx`

### 1.5 Resultados del Reentrenamiento

#### A) Hold-out Interno (test_original, weighted)

| Métrica | Valor |
|---------|-------|
| **Accuracy** | 0.9712 |
| **Precision** | 0.9712 |
| **Recall** | 0.9712 |
| **F1** | 0.9711 |

#### B) Prueba Externa (Datos_etapa 2.xlsx, macro)

**Comparativa de mejoras:**

| Métrica | Antes (Etapa 1) | Después (con aumentación) | Mejora |
|---------|----------------|---------------------------|--------|
| **Accuracy** | 0.9293 | **0.9495** | +2.0 ptos |
| **F1** | 0.9227 | **0.9453** | +2.3 ptos |
| **Precision** | 0.9431 | **0.9484** | +0.5 ptos |
| **Recall** | 0.9133 | **0.9432** | +3.0 ptos |

**Conclusión**: La aumentación dirigida a ODS 1 mejora todas las métricas en el conjunto externo, especialmente Recall (+3.0 ptos) y F1 macro (+2.3 ptos), reduciendo el sesgo hacia clases mayoritarias.

---

## 2. API REST y Automatización

### 2.1 Arquitectura de la API

#### Framework y Tecnologías
- **FastAPI**: Framework web moderno y rápido
- **Pydantic**: Validación de datos y serialización
- **Uvicorn**: Servidor ASGI de alto rendimiento
- **CORS**: Configurado para desarrollo y producción

#### Estructura de Módulos
```
etapa2/back/
├── api.py              # Punto de entrada FastAPI
├── predict.py          # Módulo de predicción
├── retrain_service.py  # Servicio de reentrenamiento
├── pipelines.py        # Definición de pipelines ML
├── utils.py            # Utilidades de procesamiento
├── data_store.py       # Gestión de almacenamiento
└── last_model.py       # Gestión de modelos activos
```

### 2.2 Endpoints REST

#### POST /predict
**Propósito**: Clasificar uno o más textos según los ODS.

**Entrada**:
```json
{
  "instances": [
    {"textos": "La educación debería ser más accesible para todos."},
    {"textos": "Los hospitales necesitan mejor infraestructura."}
  ]
}
```

**Salida**:
```json
{
  "predictions": [
    {
      "label": 4,
      "label_name": "Educación de calidad",
      "prob": 0.87
    },
    {
      "label": 3,
      "label_name": "Salud y bienestar",
      "prob": 0.79
    }
  ]
}
```

#### POST /retrain
**Propósito**: Reentrenar el modelo con nuevos datos etiquetados.

**Entrada**:
```json
{
  "instances": [
    {"textos": "Programa de transferencias condicionadas...", "labels": 1},
    {"textos": "Mejorar atención primaria...", "labels": 3}
  ],
  "strategy": "merge_all",
  "pipeline": "svc_calibrated"
}
```

**Salida**:
```json
{
  "precision": 0.95,
  "recall": 0.94,
  "f1": 0.945,
  "model_version_path": "retrain_models/model_20251013_142500.pkl"
}
```

#### GET /health
**Propósito**: Verificar estado del servicio y modelo activo.

**Salida**:
```json
{
  "status": "ok",
  "active_model": "/app/etapa2/retrain_models/model_20251011_142927.pkl"
}
```

### 2.3 Estrategias de Reentrenamiento

#### 1. merge_all (Implementada)
- **Descripción**: Combina todos los datos históricos con los nuevos
- **Ventaja**: Máxima cobertura de patrones, estabilidad
- **Desventaja**: Costo computacional creciente

#### 2. reweight
- **Descripción**: Aplica oversampling a datos nuevos
- **Ventaja**: Mayor peso a información reciente
- **Desventaja**: Posible overfitting a datos nuevos

#### 3. online
- **Descripción**: Aprendizaje incremental con SGD
- **Ventaja**: Eficiente con streams de datos
- **Desventaja**: Riesgo de catastrophic forgetting

### 2.4 Gestión de Modelos

#### Versionado Automático
- **Formato**: `model_YYYYMMDD_HHMMSS.pkl`
- **Metadatos**: Archivos `.meta.json` con métricas y configuración
- **Persistencia**: Directorio `retrain_models/`

#### Modelo Activo
- **Gestión**: Actualización automática del modelo activo
- **Trazabilidad**: Logs de timestamp, métricas y rutas
- **Reproducibilidad**: `random_state` fijo y versionado de dependencias

---

## 3. Aplicación Web (Frontend)

### 3.1 Arquitectura del Frontend

#### Tecnologías
- **HTML5**: Estructura semántica
- **CSS3**: Tema oscuro con diseño responsivo
- **JavaScript ES6+**: Lógica de aplicación
- **SheetJS**: Procesamiento de archivos Excel

#### Componentes
```
etapa2/front/
├── index.html    # Estructura principal
├── styles.css    # Estilos y tema visual
├── script.js     # Lógica de aplicación
└── logo.png      # Imagen del proyecto
```

### 3.2 Funcionalidades

#### Clasificación de Textos
1. **Interfaz**: Textarea con placeholder de ejemplo
2. **Proceso**: Validación → Llamada API → Visualización de resultados
3. **Resultado**: Muestra ODS predicho, número y probabilidad

#### Reentrenamiento del Modelo
1. **Interfaz**: Input de archivo (.xlsx/.json)
2. **Procesamiento**: Conversión automática a formato API
3. **Validación**: Mínimo 30 registros, verificación de columnas
4. **Resultado**: Métricas de rendimiento del nuevo modelo

### 3.3 Diseño y UX

#### Paleta de Colores
- **Naranja brillante**: #FF8000 (botones principales)
- **Azul brillante**: #3E92C2 (elementos secundarios)
- **Azul suave**: #A7DDD9 (títulos y texto destacado)
- **Negro intenso**: #1D1E18 (fondo principal)
- **Gris claro**: #F5F6F8 (texto principal)

#### Características
- **Tema oscuro**: Optimizado para uso prolongado
- **Responsivo**: Adaptable a diferentes dispositivos
- **Feedback visual**: Estados hover y transiciones suaves
- **Validación en tiempo real**: Mensajes de error descriptivos

### 3.4 Procesamiento de Archivos

#### Formatos Soportados
- **JSON**: Estructura directa con campos `textos` y `labels`
- **Excel**: Mapeo automático de columnas (`textos`, `Texto`, `Comentario` → texto; `labels`, `ODS`, `Clasificacion` → etiqueta)

#### Validaciones
- Mínimo 30 registros para reentrenamiento
- Verificación de formato de archivo
- Validación de columnas requeridas
- Manejo robusto de errores

---

## 4. Containerización con Docker

### 4.1 Arquitectura de Contenedores

#### Backend Container
- **Base**: Python 3.11-slim
- **Puerto**: 8000
- **Volúmenes**: Persistencia de modelos reentrenados
- **Health checks**: Monitoreo automático

#### Frontend Container
- **Base**: Nginx Alpine
- **Puerto**: 3001
- **Configuración**: CORS y headers optimizados
- **Dependencias**: Backend para comunicación

### 4.2 Orquestación
- **Docker Compose**: Gestión de servicios
- **Red interna**: Comunicación por nombres de servicio
- **Persistencia**: Volúmenes para modelos y datos
- **Restart policies**: Recuperación automática

---

## 5. Caso de Uso y Valor de Negocio

### 5.1 Usuario Objetivo
- **Analistas de políticas públicas**
- **Gestores de programas sociales**
- **Investigadores en desarrollo social**

### 5.2 Proceso de Negocio
1. **Recolección**: Opiniones ciudadanas en canales digitales
2. **Clasificación**: Automatización de categorización por ODS
3. **Priorización**: Identificación de áreas de mayor preocupación
4. **Mejora continua**: Reentrenamiento con feedback adicional

### 5.3 Valor Agregado
- **Automatización**: Reducción de tiempo de clasificación manual
- **Escalabilidad**: Procesamiento de grandes volúmenes de datos
- **Adaptabilidad**: Mejora continua del modelo
- **Trazabilidad**: Versionado y métricas de rendimiento

---

## 6. Resultados y Evidencia

### 6.1 Mejoras Cuantitativas
- **Accuracy**: +2.0 puntos porcentuales (0.9293 → 0.9495)
- **F1 Score**: +2.3 puntos porcentuales (0.9227 → 0.9453)
- **Recall**: +3.0 puntos porcentuales (0.9133 → 0.9432)
- **Precision**: +0.5 puntos porcentuales (0.9431 → 0.9484)

### 6.2 Impacto en Clase Minoritaria
- **ODS 1**: Mejora significativa en recall (+3.0 ptos)
- **Balanceo**: Reducción del sesgo hacia clases mayoritarias
- **Calidad**: Datos sintéticos de alta calidad mediante prompting

### 6.3 Evidencia Técnica
- **Reproducibilidad**: Código versionado y documentado
- **Metodología**: Sin fuga de datos, evaluación externa rigurosa
- **Trazabilidad**: Logs completos de entrenamiento y métricas

---

## 7. Trabajo en Equipo

### 7.1 Distribución de Roles
- **Líder de proyecto**: Coordinación y gestión de riesgos
- **Ingeniero de datos**: Preparación, aumentación y control de calidad
- **Ingeniero de software (backend)**: API, persistencia y despliegue
- **Ingeniero de software (frontend)**: Interfaz, UX y integración

### 7.2 Contribuciones
- **Análisis de datos**: [PENDIENTE - COMPLETAR]
- **Aumentación de datos**: [PENDIENTE - COMPLETAR]
- **Desarrollo de API**: [PENDIENTE - COMPLETAR]
- **Frontend y UX**: [PENDIENTE - COMPLETAR]
- **Containerización**: [PENDIENTE - COMPLETAR]
- **Documentación**: [PENDIENTE - COMPLETAR]

### 7.3 Retos y Aprendizajes
- **Control de fuga de datos**: Implementación de metodología rigurosa
- **Calidad de datos sintéticos**: Optimización de prompts y validación
- **Diseño de API**: Contratos claros y versionado de modelos
- **Integración frontend-backend**: Manejo de CORS y comunicación

---

## 8. Consideraciones Técnicas

### 8.1 Limitaciones
- **Clases limitadas**: Solo ODS 1, 3, 4 implementados
- **Idioma**: Optimizado para español colombiano
- **Dependencias externas**: Google Gemini para generación de datos
- **Escalabilidad**: Reentrenamiento completo en cada actualización

### 8.2 Riesgos Mitigados
- **Sesgo de clases**: Aumentación dirigida + class_weight
- **Calidad de sintéticos**: Validación y filtros de duplicados
- **Fuga de datos**: Separación estricta de conjuntos de prueba
- **Deriva de concepto**: Reentrenamiento periódico

### 8.3 Mejoras Futuras
- **Más clases ODS**: Expansión a todos los 17 ODS
- **Aprendizaje incremental**: Implementación de estrategias online
- **Interfaz avanzada**: Dashboard de métricas y visualizaciones
- **API versionada**: Soporte para múltiples versiones de modelos

---

## 9. Instrucciones de Uso

### 9.1 Desarrollo Local
```bash
# Backend
uvicorn etapa2.back.api:app --reload --port 8000

# Frontend
python -m http.server 5500
```

### 9.2 Docker
```bash
# Construir y ejecutar
docker-compose up --build -d

# Acceder
# Frontend: http://localhost:3001
# Backend: http://localhost:8000
```

### 9.3 Pruebas
```bash
# Health check
curl http://localhost:8000/health

# Predicción
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"instances":[{"textos":"La salud necesita mejoras"}]}'
```

---

## 10. Conclusión

La Etapa 2 logra exitosamente la automatización del clasificador ODS mediante:

1. **Mejora metodológica**: Aumentación dirigida sin fuga de datos
2. **Automatización completa**: API REST con capacidades de reentrenamiento
3. **Interfaz accesible**: Demo web intuitiva para usuarios finales
4. **Containerización**: Despliegue reproducible en cualquier entorno
5. **Mejoras cuantitativas**: Incremento significativo en todas las métricas

El sistema está listo para uso en producción y puede adaptarse a nuevos datos mediante reentrenamiento controlado, proporcionando una solución escalable para la clasificación automática de opiniones ciudadanas en el contexto de los ODS.
