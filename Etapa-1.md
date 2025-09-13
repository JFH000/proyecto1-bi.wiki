
# 1. Documentación del proceso de aprendizaje automático

[PDF Canvas](https://github.com/JFH000/proyecto1-bi/blob/main/docs/canvas.pdf)

---

# 2. Entendimiento y preparación de los datos

## 2.1 Entendimiento

El dataset contiene opiniones ciudadanas con etiquetas correspondientes a los ODS. Se realizaron las siguientes acciones.

<img width="595" height="413" alt="image" src="https://github.com/user-attachments/assets/e4ab86d7-0952-41b2-9422-ff3f05ee1476" />

En el dataset no hay datos nulos ni repetidos, por lo que, no fue necesario realizar procesos de imputación ni eliminación de registros.

En el dataset, la longitud de los textos se distribuyen así:

<img width="571" height="455" alt="image" src="https://github.com/user-attachments/assets/a93d0ead-c466-4898-8413-ec0e0b8daf9d" />

El texto más corto en términos de longitud es de 303 caracteres, es este:
- En 2014, Bután fue testigo del mayor número de casos de drogas jamás registrado por las autoridades (644 casos). La gran mayoría (90%) estaban relacionados con la posesión de sustancias controladas. El cannabis, que además de cultivarse también crecía en estado salvaje, fue la droga de abuso más común.

Según [help.imbd.com](https://help.imdb.com/article/contribution/contribution-information/user-review-guidelines/GABTWSNLDNFLPRRH?utm_source=chatgpt.com#) "La longitud mínima de las reseñas es de 300 caracteres para garantizar el mayor valor para nuestros usuarios". En este caso no hay opiniones con menos de 300 caracteres. Por lo que no se hace eliminación de opiniones.

El filtrado por longitud de opiniones no se realiza porque la extensión de un comentario no determina su calidad ni relevancia; de hecho, reseñas breves pueden aportar información clara y valiosa, mientras que textos extensos pueden ser redundantes o irrelevantes. Además, aplicar este criterio introduce un sesgo al favorecer ciertos estilos de escritura y puede llevar a la pérdida de información significativa.

## 2.2 Limpieza

Para la limpieza, se utilizó la libreria [nltk](https://www.nltk.org/) (Natural Language Toolkit). Una versión anterior de la limpieza se hizo utilizando [spaCy](https://spacy.io/), pero se decidió dejar nltk porque, además de ofrecer una amplia colección de herramientas básicas y corpus integrados que facilitan el preprocesamiento, en las pruebas realizadas se obtuvieron mejores ajustes y resultados más consistentes en el análisis de las opiniones.

La función limpiar_texto transforma un texto en minúsculas, elimina signos de puntuación, números y caracteres especiales, luego lo divide en tokens. Posteriormente, descarta las stopwords en español y aplica un proceso de normalización que combina stemming y lematización para reducir las palabras a su raíz o forma base. Finalmente, une los tokens resultantes en una cadena de texto limpia y lista para su análisis.

Por ejemplo, el texto más corto mencionado en el punto 2.1, limpio, quedaría:
- butan testig mayor numer ca drog jamas registr autor ca gran mayor relacion posesion sustanci control cannabis ademas cultiv crec salvaj drog abus comun

Este texto al no contener stopwords, signos, ... Queda listo para que un modelo pueda entenderlo y empezar a relacionar palabras

---

# 3. Modelado y evaluación

Se entrenaron 4 modelos de clasificación supervisada:

## 3.1 **KNN** – trabajado por {{nombre_integrante}}.

## 3.2 **Random Forest** – trabajado por {{nombre_integrante}}.

## 3.3 **Logistic Regresion** – trabajado por Juan Hernández

Es un modelo de clasificación supervisada que se utiliza para predecir la probabilidad de que una observación pertenezca a una clase determinada. A diferencia de la regresión lineal, en lugar de predecir valores continuos, aplica la función sigmoide (logística) para transformar una combinación lineal de las variables de entrada en un valor entre 0 y 1, interpretado como probabilidad. Con un umbral (por ejemplo 0.5), se decide la clase final. Es ampliamente usada por su simplicidad, eficiencia y porque permite interpretar fácilmente la importancia de cada variable en la predicción.

<img width="643" height="527" alt="image" src="https://github.com/user-attachments/assets/58c9c8f0-6efe-4b6b-9d0b-0bbe089ee5c1" />


## 3.4 **LinearSVC** – trabajado por Juan Hernández.

Es un modelo de clasificación basado en las máquinas de vectores de soporte (SVM) que busca encontrar un hiperplano lineal óptimo que separe las clases en los datos. Su objetivo es maximizar el margen, es decir, la distancia entre el hiperplano y los puntos más cercanos de cada clase (llamados vectores de soporte). Al enfocarse en un límite de decisión lineal, es eficiente en problemas de alta dimensionalidad como el procesamiento de texto, y permite manejar datos desbalanceados mediante el uso de pesos en las clases.

<img width="643" height="527" alt="image" src="https://github.com/user-attachments/assets/67f0fbec-a315-4b47-beee-2b7d46527036" />

---

# 4. Resultados

## 4.1 Descripción de los resultados obtenidos

### 4.1.1 Criterio de elección de modelos

En este caso, la selección del mejor modelo se realizará con base en el F1-score macro, métrica que permite evaluar el desempeño de manera equilibrada en contextos de clasificación multiclase o con clases desbalanceadas. A diferencia de la exactitud (accuracy), que puede verse sesgada por la clase mayoritaria, el F1-score macro calcula el F1-score de cada clase de forma independiente y luego obtiene su promedio, dándole la misma importancia a todas las clases sin considerar su tamaño. De esta manera, el modelo elegido será aquel que presente el mayor promedio del F1-score macro en los distintos pliegues de la validación cruzada (mean_test_score), lo que garantiza una evaluación más justa y representativa del rendimiento general.

Se utilizó un pipeline con los 4 modelos expuestos anteriormente (MultinomialNB, LogisticRegression, KNeighborsClassifier y RandomForestClassifier) y otros 2 (MultinomialNB y DecisionTreeClassifier). Utilizando un GridSearchCV, los modelos se evaluaron con diferentes parámetros sumando en total 565 fits, obteniendo este top 10 fits organizados por mean_test_score:

| rank_test_score | mean_test_score | std_test_score | params |
|-----------------|----------------|----------------|--------|
| 1  | 0.9796981886367518 | 0.004414435993075221  | {'clf': LinearSVC(random_state=42), 'clf__C': 1, 'clf__class_weight': 'balanced'} |
| 2  | 0.9794947577368163 | 0.004390946001626077  | {'clf': LinearSVC(random_state=42), 'clf__C': 1.1, 'clf__class_weight': 'balanced'} |
| 3  | 0.9792388258794263 | 0.0045638659276411465 | {'clf': LinearSVC(random_state=42), 'clf__C': 0.9, 'clf__class_weight': 'balanced'} |
| 4  | 0.9783676871262859 | 0.004514222604506654  | {'clf': LinearSVC(random_state=42), 'clf__C': 1.1, 'clf__class_weight': None} |
| 5  | 0.9779553070912854 | 0.0038627781253204956 | {'clf': LogisticRegression(max_iter=1000, random_state=42), 'clf__C': 10, 'clf__class_weight': 'balanced', 'clf__penalty': 'l2'} |
| 6  | 0.9779026977175451 | 0.004572967380182793  | {'clf': LinearSVC(random_state=42), 'clf__C': 1, 'clf__class_weight': None} |
| 7  | 0.9765120709991286 | 0.006810095002081201  | {'clf': LinearSVC(random_state=42), 'clf__C': 0.9, 'clf__class_weight': None} |
| 8  | 0.9761328463341503 | 0.0040071027767905444 | {'clf': LinearSVC(random_state=42), 'clf__C': 10, 'clf__class_weight': None} |
| 8  | 0.9761328463341503 | 0.0040071027767905444 | {'clf': LinearSVC(random_state=42), 'clf__C': 10, 'clf__class_weight': 'balanced'} |
| 10 | 0.9760774096007335 | 0.0069908762632192555 | {'clf': LogisticRegression(max_iter=1000, random_state=42), 'clf__C': 1, 'clf__class_weight': 'balanced', 'clf__penalty': 'l2'} |




que permita a la organización comprenderlos, 
haciendo énfasis en el análisis de las métricas de calidad arrojadas por los modelos 
utilizados y cómo aportan en la consecución de los objetivos del negocio.  

## 4.2 Análisis de las palabras identificadas para relacionar las opiniones con los ODS 

### 4.2.1 Fin de la pobreza (ODS 1)
<img width="727" height="547" alt="image" src="https://github.com/user-attachments/assets/ea976cd7-cff8-4a09-b2f3-08ca73286ab5" />


### 4.2.1 Salud y bienestar (ODS 3)

<img width="736" height="547" alt="image" src="https://github.com/user-attachments/assets/296fdf8a-385b-4aac-a4e1-01a969626a64" />


### 4.2.1 Educación de calidad (ODS 4)

<img width="722" height="548" alt="image" src="https://github.com/user-attachments/assets/ccd58d6d-9c2b-4a4d-b88d-60e41bbe938e" />

## 4.3 Datos de prueba compartidos


## 4.4 Video



---

# 5. Trabajo en equipo

## 5.1 Roles desempeñados:

  - Líder de proyecto: {{nombre}}
  - Líder de negocio: {{nombre}}
  - Líder de datos: {{nombre}}
  - Líder de analítica: {{nombre}}

## 5.2 Distribución de tareas:  
  Cada integrante se encargó de al menos un modelo, además de participar en limpieza de datos y documentación.

## 5.3 Horas dedicadas: {{detalle_horas}}

## 5.4 Distribución de puntos (100): {{distribucion_puntos}}

## 5.5 Retos enfrentados: {{descripcion_retos}}

## 5.6 Uso de IA generativa: apoyo en redacción de entregables y estructuración de reportes técnicos.

---
