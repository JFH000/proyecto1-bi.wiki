# Construcción de modelos de analítica de textos

## 1. Documentación del proceso de aprendizaje automático

[PDF Canvas](docs/canvas.pdf)

---

## 2. Entendimiento y preparación de los datos

### 2.1 Entendimiento

El dataset contiene opiniones ciudadanas con etiquetas correspondientes a los ODS. Se realizaron las siguientes acciones.

<img width="595" height="413" alt="image" src="https://github.com/user-attachments/assets/e4ab86d7-0952-41b2-9422-ff3f05ee1476" />

En el dataset no hay datos nulos ni repetidos, por lo que, no fue necesario realizar procesos de imputación ni eliminación de registros.

Para la limpieza

- Análisis exploratorio inicial para detectar desbalance de clases.
- Limpieza de datos eliminando caracteres especiales y valores nulos.
- Tokenización, eliminación de stopwords en español, y lematización.
- Vectorización con TF-IDF para representar los textos como vectores numéricos.

---

## 3. Modelado y evaluación

Se entrenaron 4 modelos de clasificación supervisada:

### 1. **KNN** – trabajado por {{nombre_integrante2}}.

### 2. **Random Forest** – trabajado por {{nombre_integrante2}}.

### 3. **Logistic Regresion** – trabajado por Juan Hernández

Es un modelo de clasificación supervisada que se utiliza para predecir la probabilidad de que una observación pertenezca a una clase determinada. A diferencia de la regresión lineal, en lugar de predecir valores continuos, aplica la función sigmoide (logística) para transformar una combinación lineal de las variables de entrada en un valor entre 0 y 1, interpretado como probabilidad. Con un umbral (por ejemplo 0.5), se decide la clase final. Es ampliamente usada por su simplicidad, eficiencia y porque permite interpretar fácilmente la importancia de cada variable en la predicción.

### 4. **LinearSVC** – trabajado por Juan Hernández.

Es un modelo de clasificación basado en las máquinas de vectores de soporte (SVM) que busca encontrar un hiperplano lineal óptimo que separe las clases en los datos. Su objetivo es maximizar el margen, es decir, la distancia entre el hiperplano y los puntos más cercanos de cada clase (llamados vectores de soporte). Al enfocarse en un límite de decisión lineal, es eficiente en problemas de alta dimensionalidad como el procesamiento de texto, y permite manejar datos desbalanceados mediante el uso de pesos en las clases.

<img width="643" height="527" alt="image" src="https://github.com/user-attachments/assets/55cb8224-2032-425e-98a7-716d7e66a8f8" />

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
