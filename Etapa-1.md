# Construcción de modelos de analítica de textos

## Sección 1. Documentación del proceso de aprendizaje automático
- **Tipo de aprendizaje:** Supervisado.  
- **Variable a predecir:** ODS asociado a cada opinión ciudadana (ODS 1, ODS 3, ODS 4).  
- **Posibles resultados:** Opiniones clasificadas en una de las tres categorías, con métricas de calidad que validen el desempeño.  
- **Decisiones:** Los resultados se convierten en recomendaciones sobre dónde focalizar políticas públicas (pobreza, salud o educación).  
- **Propuesta de valor:** El beneficiario es el Fondo de Población de las Naciones Unidas (UNFPA), que busca automatizar el análisis de opiniones ciudadanas y reducir la carga manual de análisis de texto.  
- **Fuentes de datos:** Conjunto de opiniones provisto en el curso (archivo {{nombre_dataset}}).  
- **Simulación de impacto:** Clasificaciones erróneas podrían llevar a priorizar de forma inadecuada políticas sociales; por lo tanto, se maximizó el *f1-macro* para garantizar balance entre clases.  
- **Uso del modelo:** Por lotes o en tiempo real, dependiendo de la integración en la aplicación.  
- **Construcción de modelos:** Se entrenaron al menos tres modelos, uno por cada integrante del grupo. El tiempo total de entrenamiento incluyó preprocesamiento, ingeniería de características y validación.  
- **Ingeniería de características:** Representación de textos mediante TF-IDF, normalización de tokens, eliminación de stopwords y lematización.

---

## Sección 2. Entendimiento y preparación de los datos
El dataset contenía opiniones ciudadanas con etiquetas correspondientes a los ODS. Se realizaron las siguientes acciones:
- Análisis exploratorio inicial para detectar desbalance de clases.  
- Limpieza de datos eliminando caracteres especiales y valores nulos.  
- Tokenización, eliminación de stopwords en español e inglés, y lematización.  
- Vectorización con TF-IDF para representar los textos como vectores numéricos.  

{{inserta_aqui_resumen_preparacion}}

---

## Sección 3. Modelado y evaluación
Se entrenaron al menos tres modelos de clasificación supervisada:
1. **{{algoritmo1}}** – trabajado por {{nombre_integrante1}}.  
2. **{{algoritmo2}}** – trabajado por {{nombre_integrante2}}.  
3. **{{algoritmo3}}** – trabajado por {{nombre_integrante3}}.  

Cada modelo se evaluó mediante validación cruzada de 5 pliegues, calculando métricas como *accuracy* y *f1-macro*.  

El mejor desempeño lo obtuvo un **LinearSVC** con balance de clases, alcanzando un *f1-macro* de **0.9812**.

---

## Sección 4. Resultados
{{pegar_aqui_el_texto_de_resultados}}

---

## Sección 5. Trabajo en equipo
- **Roles desempeñados:**
  - Líder de proyecto: {{nombre}}  
  - Líder de negocio: {{nombre}}  
  - Líder de datos: {{nombre}}  
  - Líder de analítica: {{nombre}}  

- **Distribución de tareas:**  
  Cada integrante se encargó de al menos un modelo, además de participar en limpieza de datos y documentación.  

- **Horas dedicadas:** {{detalle_horas}}  

- **Distribución de puntos (100):** {{distribucion_puntos}}  

- **Retos enfrentados:** {{descripcion_retos}}  

- **Uso de ChatGPT:** apoyo en redacción de entregables y estructuración de reportes técnicos.  

---
