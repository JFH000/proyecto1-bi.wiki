
# 0. Notebook:
[Jupyter Notebook](https://github.com/JFH000/proyecto1-bi/blob/main/etapa1/entendimiento%20de%20datos.ipynb) ejecutado con todos los pasos descritos con poca explicación (la explicación se encuentra a lo largo de esta wiki).

# 1. Documentación del proceso de aprendizaje automático

[PDF Canvas](https://github.com/JFH000/proyecto1-bi/blob/main/docs/canvas.pdf)

---

# 2. Entendimiento y preparación de los datos

## 2.1 Entendimiento

El dataset de entrenamiento cuenta con 2424 filas y 2 columnas. Las columnas tienen el nombre de textos y labels, representando noticia y categoría. Cada fila es una , por lo que hay 2424 noticias. Respecto a la categoria, esta es un número del 1 al 4 (sin incluir el 2), que representa:
| Categoría - ODS | Descripción             |
|-----|------------------------|
| 1   | Fin de la pobreza       |
| 3   | Salud y bienestar       |
| 4   | Educación de calidad    |


El dataset contiene noticias con etiquetas correspondientes a los ODS. Se realizaron las siguientes acciones.

<img width="595" height="413" alt="image" src="https://github.com/user-attachments/assets/e4ab86d7-0952-41b2-9422-ff3f05ee1476" />

Hay una desproporción muy grande en las noticias de la categoría 'Fin de la pobreza'. Puede que ciertos modelos prefieran predecir optando más por 'Educación de calidad' y 'Salud y bienestar' que por 'Fin de la pobreza' solo por tener menos registros.

En el dataset no hay noticias nulas ni repetidas, por lo que, no fue necesario realizar procesos de imputación ni eliminación de registros.

En el dataset, la longitud de los textos se distribuyen así:

<img width="571" height="455" alt="image" src="https://github.com/user-attachments/assets/a93d0ead-c466-4898-8413-ec0e0b8daf9d" />

El texto más corto en términos de longitud es de 303 caracteres, es este:
- En 2014, Bután fue testigo del mayor número de casos de drogas jamás registrado por las autoridades (644 casos). La gran mayoría (90%) estaban relacionados con la posesión de sustancias controladas. El cannabis, que además de cultivarse también crecía en estado salvaje, fue la droga de abuso más común.

Según [help.imbd.com](https://help.imdb.com/article/contribution/contribution-information/user-review-guidelines/GABTWSNLDNFLPRRH?utm_source=chatgpt.com#) "La longitud mínima de las reseñas es de 300 caracteres para garantizar el mayor valor para nuestros usuarios". En este caso no hay noticias con menos de 300 caracteres. Por lo que no se hace eliminación de noticias.

El filtrado por longitud de noticias no se realiza porque la extensión de un comentario no determina su calidad ni relevancia; de hecho, reseñas breves pueden aportar información clara y valiosa, mientras que textos extensos pueden ser redundantes o irrelevantes. Además, aplicar este criterio introduce un sesgo al favorecer ciertos estilos de escritura y puede llevar a la pérdida de información significativa.

Top 10 palabras más comunes por categoría:

<img width="703" height="394" alt="image" src="https://github.com/user-attachments/assets/2bd7c4bb-a748-4174-9c1c-481bb39b4643" />
<img width="709" height="394" alt="image" src="https://github.com/user-attachments/assets/84e76e55-2fa5-43c1-8686-bad2303ab087" />
<img width="722" height="395" alt="image" src="https://github.com/user-attachments/assets/950e0e67-7101-4f9b-9e36-c71831c9d686" />


Se nota que las palabras más frecuentes de cada categoria están fuertemente relacionadas con la categoría (educ con Educación de calidad, salud con Salud y bienestar, pobrez con Fin de la pobreza), esto puede significar un sobreajuste ya que son muy frecuentes frente a otras del top.

## 2.2 Limpieza

Para la limpieza, se utilizó la libreria [nltk](https://www.nltk.org/) (Natural Language Toolkit). Una versión anterior de la limpieza se hizo utilizando [spaCy](https://spacy.io/), pero se decidió dejar nltk porque, además de ofrecer una amplia colección de herramientas básicas y corpus integrados que facilitan el preprocesamiento, en las pruebas realizadas se obtuvieron mejores ajustes y resultados más consistentes en el análisis de las noticias.

La función limpiar_texto transforma un texto en minúsculas, elimina signos de puntuación, números y caracteres especiales, luego lo divide en tokens. Posteriormente, descarta las stopwords en español y aplica un proceso de normalización que combina stemming y lematización para reducir las palabras a su raíz o forma base. Finalmente, une los tokens resultantes en una cadena de texto limpia y lista para su análisis.

Por ejemplo, el texto más corto mencionado en el punto 2.1, limpio, quedaría:
- butan testig mayor numer ca drog jamas registr autor ca gran mayor relacion posesion sustanci control cannabis ademas cultiv crec salvaj drog abus comun

Este texto al no contener stopwords, signos, ... Queda listo para que un modelo pueda entenderlo y empezar a relacionar palabras

---

# 3. Modelado y evaluación

Se entrenaron 4 modelos de clasificación supervisada:

## 3.1 **KNN** – trabajado por Jeronimo Arnulfo Pineda.

Es un método de aprendizaje supervisado que clasifica o predice valores basándose en la proximidad entre datos. Su idea central es que un punto nuevo se asigna a la clase (en clasificación) o al valor promedio (en regresión) de sus k vecinos más cercanos, calculados mediante una métrica de distancia (como la euclidiana). Es un modelo sencillo, intuitivo y no paramétrico, lo que significa que no hace supuestos fuertes sobre la distribución de los datos, aunque puede volverse costoso en tiempo de cómputo cuando el conjunto de datos es muy grande.

| Elemento                 | Detalle                                                                 |
|---------------------------|-------------------------------------------------------------------------|
| Mejor modelo       | KNeighborsClassifier(n_neighbors=10, weights='distance')                |
| Mejores parámetros        | {'clf__n_neighbors': 10, 'clf__weights': 'distance'}                    |
| Mejor F1-macro en CV      | 0.9583491610670019                                                    |

Resultados de predicciones con los datos de test:

| Métrica              | Valor              |
|----------------------|--------------------|
| Accuracy             | 0.9471947194719472 |
| Precision (Macro)    | 0.9437944300659029 |
| Precision (Weighted) | 0.948244486515675  |
| Recall (Macro)       | 0.9407655423280423 |
| Recall (Weighted)    | 0.9471947194719472 |
| F1 (Macro)           | 0.9418708274370435 |
| F1 (Weighted)        | 0.9472394434625198 |

<img width="643" height="527" alt="image" src="https://github.com/user-attachments/assets/3d72361a-1180-4ce7-b43f-076e25c35a8f" />

El modelo alcanza un accuracy del 94.7%, lo que demuestra un desempeño sólido en la tarea de clasificación. Las métricas macro (precisión, recall y F1 alrededor del 94%) indican que el rendimiento es balanceado entre las distintas clases, sin sesgos marcados hacia alguna categoría en particular. Sin embargo, el recall macro ligeramente menor (94.0%) sugiere que el modelo puede estar dejando escapar algunos casos positivos en ciertas clases. Aun así, al mantener valores muy consistentes entre todas las métricas, se concluye que el modelo ofrece un buen equilibrio entre precisión y cobertura, siendo confiable para el problema planteado.

## 3.2 **Random Forest** – trabajado por David Elias Forero.

Random Forest es un algoritmo de aprendizaje automático basado en el método de ensamble, que combina múltiples árboles de decisión para mejorar la precisión y reducir el riesgo de sobreajuste. Funciona construyendo muchos árboles de manera independiente, cada uno entrenado con muestras aleatorias de los datos y un subconjunto aleatorio de características. Luego, para clasificar o predecir, el modelo toma el voto mayoritario (en clasificación) o el promedio (en regresión) de los resultados de todos los árboles. Gracias a esta técnica, Random Forest suele ser robusto, manejar bien datos con ruido y ofrecer buenas métricas sin necesidad de mucho ajuste de parámetros.

| Elemento                 | Detalle                                                                 |
|---------------------------|-------------------------------------------------------------------------|
| Mejor Modelo| RandomForestClassifier(class_weight='balanced', n_estimators=200, random_state=42) |
| Mejores parámetros        | {'clf__class_weight': 'balanced', 'clf__max_depth': None, 'clf__min_samples_leaf': 1, 'clf__n_estimators': 200} |
| Mejor F1-macro en CV      | 0.9692913326329851                                                      |

Resultados de predicciones con los datos de test:

| Métrica              | Valor              |
|----------------------|--------------------|
| Accuracy             | 0.9504950495049505 |
| Precision (Macro)    | 0.9496838100461004 |
| Precision (Weighted) | 0.9505846404763526 |
| Recall (Macro)       | 0.9404555224867724 |
| Recall (Weighted)    | 0.9504950495049505 |
| F1 (Macro)           | 0.9446803153642125 |
| F1 (Weighted)        | 0.9502670789778552 |

<img width="643" height="527" alt="image" src="https://github.com/user-attachments/assets/bf280ee8-b6e6-4aad-b2fa-3d7654eecd01" />

Estos resultados muestran que el modelo tiene un accuracy del 95%, lo cual indica un desempeño global alto. Las métricas macro (precisión, recall y F1 alrededor del 94–95%) reflejan un rendimiento bastante equilibrado entre todas las clases, aunque con una ligera caída en el recall macro (94%), lo que sugiere que en algunas clases puede estar dejando pasar ciertos casos. Las métricas weighted, muy cercanas al accuracy, confirman que el buen desempeño se mantiene considerando la distribución de las clases.

## 3.3 **Logistic Regresion** – trabajado por Juan Hernández

Es un modelo de clasificación supervisada que se utiliza para predecir la probabilidad de que una observación pertenezca a una clase determinada. A diferencia de la regresión lineal, en lugar de predecir valores continuos, aplica la función sigmoide (logística) para transformar una combinación lineal de las variables de entrada en un valor entre 0 y 1, interpretado como probabilidad. Con un umbral, se decide la clase final. Es ampliamente usada por su simplicidad, eficiencia y porque permite interpretar fácilmente la importancia de cada variable en la predicción.

| Elemento                 | Detalle                                                                 |
|---------------------------|-------------------------------------------------------------------------|
| Mejor Modelo       | LogisticRegression(C=10, class_weight='balanced', max_iter=1000, random_state=42) |
| Mejores parámetros        | {'clf__C': 10, 'clf__class_weight': 'balanced', 'clf__penalty': 'l2'}   |
| Mejor F1-macro en CV      | 0.9779553070912854                                                      |

Resultados de predicciones con los datos de test:

| Métrica              | Valor              |
|----------------------|--------------------|
| Accuracy             | 0.9735973597359736 |
| Precision (Macro)    | 0.9696278978343565 |
| Precision (Weighted) | 0.9736666317504136 |
| Recall (Macro)       | 0.968832671957672  |
| Recall (Weighted)    | 0.9735973597359736 |
| F1 (Macro)           | 0.9692058772431685 |
| F1 (Weighted)        | 0.9736065612711705 |


<img width="643" height="527" alt="image" src="https://github.com/user-attachments/assets/6ff0f869-a17c-4b89-8d9f-5861634d49eb" />

Con estos resultados se puede concluir que el modelo presenta un rendimiento sobresaliente y consistente. El accuracy de 97.36% refleja una alta capacidad para clasificar correctamente la mayoría de las instancias. Las métricas macro (precisión, recall y F1 cercanas al 97%) muestran que el desempeño se mantiene equilibrado entre todas las clases. Por otro lado, las métricas ponderadas (weighted) confirman que el modelo mantiene este buen desempeño considerando la proporción de cada clase en los datos. En conjunto, estas métricas sugieren que el modelo no solo es preciso, sino también justo y generalizable, lo que lo convierte en una opción sólida para la clasificación en este problema.

## 3.4 **LinearSVC** – trabajado por Juan Hernández.

Es un modelo de clasificación basado en las máquinas de vectores de soporte (SVM) que busca encontrar un hiperplano lineal óptimo que separe las clases en los datos. Su objetivo es maximizar el margen, es decir, la distancia entre el hiperplano y los puntos más cercanos de cada clase (llamados vectores de soporte). Al enfocarse en un límite de decisión lineal, es eficiente en problemas de alta dimensionalidad como el procesamiento de texto, y permite manejar datos desbalanceados mediante el uso de pesos en las clases.

| Elemento                 | Detalle                                                                 |
|---------------------------|-------------------------------------------------------------------------|
| Modelo seleccionado       | LinearSVC(C=1, class_weight='balanced', random_state=42)                |
| Mejores parámetros        | {'clf__C': 1, 'clf__class_weight': 'balanced'}                          |
| Mejor F1-macro en CV      | 0.9796981886367518                                                      |

Resultados de predicciones con los datos de test:

| Métrica              | Valor              |
|----------------------|--------------------|
| Accuracy             | 0.966996699669967  |
| Precision (Macro)    | 0.9637783410027801 |
| Precision (Weighted) | 0.9669615796782439 |
| Recall (Macro)       | 0.9594080687830688 |
| Recall (Weighted)    | 0.966996699669967  |
| F1 (Macro)           | 0.9614868802930822 |
| F1 (Weighted)        | 0.9669006009935848 |


<img width="643" height="527" alt="image" src="https://github.com/user-attachments/assets/a2423aed-cd44-4eae-9240-e1adea63056a" />

El modelo alcanza un accuracy cercano al 97%, lo que indica un desempeño global muy alto en la clasificación. Además, las métricas macro (precision, recall y F1 alrededor del 96%) muestran que el modelo mantiene un rendimiento equilibrado entre las diferentes clases, sin favorecer de manera significativa a alguna en particular. Por su parte, las métricas weighted confirman que el buen desempeño también se sostiene considerando el desbalance de clases en el dataset. En conjunto, estos resultados sugieren que el modelo generaliza bien y es confiable para la tarea de clasificación en este problema.

---

# 4. Resultados

## 4.1 Descripción de los resultados obtenidos

### 4.1.1 Criterio de elección de modelos

En este caso, la selección del mejor modelo se realizará con base en el F1-score macro, métrica que permite evaluar el desempeño de manera equilibrada en contextos de clasificación multiclase o con clases desbalanceadas. A diferencia de la exactitud (accuracy), que puede verse sesgada por la clase mayoritaria, el F1-score macro calcula el F1-score de cada clase de forma independiente y luego obtiene su promedio, dándole la misma importancia a todas las clases sin considerar su tamaño. De esta manera, el modelo elegido será aquel que presente el mayor promedio del F1-score macro en los distintos pliegues de la validación cruzada (mean_test_score), lo que garantiza una evaluación más justa y representativa del rendimiento general.

### 4.1.2 Ejecución de fits de modelos

Se utilizó un pipeline con los 4 modelos expuestos anteriormente (LinearSVC, LogisticRegression, KNeighborsClassifier y RandomForestClassifier) y otros 2 (MultinomialNB y DecisionTreeClassifier). Utilizando un GridSearchCV, los modelos se evaluaron con diferentes parámetros sumando en total 565 fits, obteniendo este top 10 fits organizados por mean_test_score:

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

### 4.1.3 Mejor fit

**Mejor Fit**
| Paso           | Parámetro                    | Valor                             |
|----------------|-------------------------------------|----------------------------------|
| Mejor parámetro| clf                                  | LinearSVC(random_state=42)       |
| Mejor parámetro| clf__C                               | 1                                |
| Mejor parámetro| clf__class_weight                    | 'balanced'                       |


**Resultados del mejor fit**
| Métrica           | Valor              |
|------------------|------------------|
| F1-macro (train) | 1.0              |
| F1-macro (CV mean)| 0.9796981886367518 |
| F1-macro (test)  | 0.9614868802930822 |

### 4.1.4 Análisis de resultados

La diferencia entre train (1.0) y test (0.96) indica que el modelo memoriza parcialmente los datos de entrenamiento, lo cual es normal debido a que los textos presentan palabras comunes muy distintivas (en el punto 4.2 se verá el peso que le da el modelo a las palabras más comunes)

La caída de 0.04 puntos no es alarmante, pero sí es evidencia de que el train es demasiado perfecto.

El CV y el test son altos (>0.95), lo que indica que el modelo mantiene un rendimiento excelente en datos no vistos, aunque hay un ligero decrecimiento que confirma la presencia de algo de sobreajuste.

El f1 es tan alto debido a que las categorías de ODS tienen vocabulario muy discriminante (revisar top 10 palabras de cada categoría en el punto 2.1).


## 4.2 Análisis de las palabras identificadas
<img width="727" height="471" alt="image" src="https://github.com/user-attachments/assets/e8dafb07-6c88-4c02-aaf8-0858c9162f01" />
<img width="736" height="471" alt="image" src="https://github.com/user-attachments/assets/b67d4603-7f55-4616-b2bc-2b6e1f242d8d" />
<img width="722" height="471" alt="image" src="https://github.com/user-attachments/assets/70f5f71a-3d7d-47fd-a5b5-953da2d142c2" />

Comparando estos gráficos de barra con los hechos en el punto 2.1, se nota que la palabra con mayor peso es la más frecuente, pero esto no pasa con las otras palabras más frecuentes. Esto indica el sobreajuste del modelo debido a que los datos son muy perfectos.

## 4.3 Datos de prueba compartidos

[Excel con la predicción del archivo 'Datos_proyecto.xlsx'](https://github.com/JFH000/proyecto1-bi/blob/main/data/datos_clasificados.xlsx)

Se utilizó Gemini para encontrar posibles errores en la predicción. Estas fueron algunas de las clasificaciones erróneas:

| Noticia | Categoría Predicha (LinearSVC) | Categoría Correcta (Gemini)| ¿Predicción Correcta? |
|---------|----------------------------|-----------------------------|----------------------|
| "Tenga en cuenta que todos los programas antipobreza tienen condiciones, incluso aquellos caracterizados como 'incondicionales'. Nuestro enfoque está en las condiciones de comportamiento vinculadas a los programas antipobreza. Las condiciones más utilizadas son aquellas que incentivan la creación de activos físicos (generalmente a nivel comunitario) o la acumulación de capital humano en términos de educación o salud." | Salud y bienestar | Fin de la pobreza | ❌ Incorrecta |
| "Los recursos aún son limitados en este sector. Los servicios privados con fines de lucro y comunitarios (religiosos y seculares) son los principales proveedores directos de jardines de infancia y grupos de juego. A pesar del crecimiento significativo en este sector, todavía hay una serie de desafíos para la provisión de un servicio más universal y consistente para los niños en edad preescolar." | Salud y bienestar | Educación de calidad | ❌ Incorrecta |
| "Los enfoques comunitarios de la medicina y la educación médica también beneficiarían a la región y mejorarían los resultados de aprendizaje de los estudiantes. Los estudiantes de medicina pasarán mucho menos tiempo en los hospitales y mucho más tiempo en las comunidades. Los estudiantes aprenderán desde una etapa temprana a trabajar en equipos multidisciplinarios junto a enfermeras, trabajadores sociales, psicólogos y otros profesionales de la salud afines." | Educación de calidad | Salud y bienestar | ❌ Incorrecta |
| "También se espera que las escuelas promuevan una buena salud mental para los alumnos..." | Educación de calidad | Salud y bienestar | ❌ Incorrecta |

Y también midió algunas estadísticas en base a sus resultados:
| Categoría            | F1-score | Análisis |
|----------------------|----------|----------|
| Fin de la pobreza    | 0.973    | El modelo tuvo un excelente rendimiento en esta categoría, con un solo error de clasificación. |
| Salud y bienestar    | 0.919    | El modelo tuvo un rendimiento muy sólido, aunque mostró cierta confusión con otras categorías, especialmente al confundir un artículo sobre educación con uno de salud y viceversa. |
| Educación de calidad | 0.964    | El modelo se desempeñó de manera excepcional en esta categoría, logrando un alto F1-score. Solo un artículo fue incorrectamente clasificado como educación cuando en realidad era sobre salud, y dos artículos de salud fueron incorrectamente clasificados como educación. |


Nota: Al ser un modelo de IA, puede cometer errores, por lo que estos resultados no son fiables frente a la clasificación real de las noticias. Se envió el promt para tener una opinión de la clasificación hecha con el modelo elegido.

## 4.4 Video

https://github.com/user-attachments/assets/994172a1-0fe7-49bd-848b-48cf6ae52de3

---

# 5. Trabajo en equipo

## 5.1 Roles desempeñados:

  - Líder de proyecto: Juan Felipe Hernández Páez
  - Líder de negocio: Jerónimo Arnulfo Pineda Cano
  - Líder de datos: David Elias Forero Cobos
  - Líder de analítica: Juan Felipe Hernández Páez

## 5.2 Distribución de tareas:  
  Cada integrante se encargó de al menos un modelo, además de participar en limpieza de datos y documentación.

  - David Elias Forero Cobos se encargó del modelo Random Forest.
  - Juan Felipe Hernández Páez se encargó del modelo Logistic Regression y Linear SVG.
  - Jerónimo Arnulfo Pineda Cano se encargó del modelo KNN.

La limpieza de datos fue realizada en conjunto.

## 5.3 Horas dedicadas:

  - David Elias Forero Cobos tuvo un promedio de 3 horas semanales dedicadas al proyecto.
  - Juan Felipe Hernández Páez tuvo un promedio de 4 horas semanales dedicadas al proyecto.
  - Jerónimo Arnulfo Pineda Cano tuvo un promedio de 3 horas semanales dedicadas al proyecto.

## 5.4 Distribución de puntos (100):

  - David Elias Forero Cobos = 33
  - Juan Felipe Hernández Páez = 34
  - Jerónimo Arnulfo Pineda Cano = 33

## 5.5 Retos enfrentados:

Como equipo, nuestro principal reto fue definir qué modelos y herramientas podrían ser mejores para ayudarnos a alcanzar los objetivos de nuestro cliente.

## 5.6 Uso de IA generativa: 
Se utilizó IA Generativa para:
- Apoyo en la redacción de decisiones
- Escritura de tablas en Markdown
- Entender parámetros de modelos utilizados
- Evaluación de predicciones (punto 4.3)
- Aprender y aplicar buenas prácticas de la ciencia de datos
---
