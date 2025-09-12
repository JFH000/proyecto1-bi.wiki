# Construcción de modelos de analítica de textos

## Sección 1. Documentación del proceso de aprendizaje automático
[PDF Canvas](docs/canvas.pdf)

---

## Sección 2. Entendimiento y preparación de los datos
El dataset contiene opiniones ciudadanas con etiquetas correspondientes a los ODS. Se realizaron las siguientes acciones.

<img width="595" height="413" alt="image" src="https://github.com/user-attachments/assets/e4ab86d7-0952-41b2-9422-ff3f05ee1476" />

Para el análisis 
- Análisis exploratorio inicial para detectar desbalance de clases.
- Limpieza de datos eliminando caracteres especiales y valores nulos.
- Tokenización, eliminación de stopwords en español, y lematización.
- Vectorización con TF-IDF para representar los textos como vectores numéricos.

---

## Sección 3. Modelado y evaluación
Se entrenaron 5 modelos de clasificación supervisada:
### 1. **{{Multinomial Naive Bayes}}** – trabajado por {{nombre_integrante1}}.
  
### 2. **{{Logistic Regresion}}** – trabajado por {{nombre_integrante2}}.  

### 2. **{{Decision Tree}}** – trabajado por {{nombre_integrante2}}.  

### 4. **{{KNN}}** – trabajado por {{nombre_integrante2}}.  

### 5. **{{Random Forest}}** – trabajado por {{nombre_integrante2}}.  

### 6. **LinearSVC** – trabajado por Juan Hernández.  
El LinearSVC (Support Vector Classifier lineal) es un modelo de clasificación supervisada basado en máquinas de soporte vectorial (SVM). Su objetivo principal es encontrar un hiperplano que separe de la mejor manera posible las clases en el espacio de características, maximizando el margen entre los puntos de datos más cercanos a dicho hiperplano (los llamados vectores de soporte). A diferencia de otros algoritmos, LinearSVC es especialmente eficiente cuando los datos tienen una alta dimensionalidad, como ocurre en problemas de texto donde cada palabra puede representar una característica distinta. Este modelo utiliza un parámetro de regularización C, que controla el equilibrio entre lograr un margen amplio (generalización) y clasificar correctamente todos los ejemplos de entrenamiento (ajuste). Además, permite manejar clases desbalanceadas mediante el parámetro class_weight, asignando más peso a las clases con menos ejemplos. En general, LinearSVC es rápido, escalable y adecuado para conjuntos de datos grandes y dispersos.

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
