# Construcción de modelos de analítica de textos

## Sección 1. Documentación del proceso de aprendizaje automático
[PDF Canvas](docs/canvas.pdf)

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
