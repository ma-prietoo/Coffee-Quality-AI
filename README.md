# ☕ Coffee Quality AI

## Sistema de apoyo al control de calidad de granos de café verde arábica mediante visión por computador y aprendizaje profundo

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![ExecuTorch](https://img.shields.io/badge/ExecuTorch-Optimization-512BD4?style=for-the-badge)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)

![Accuracy](https://img.shields.io/badge/Test_Accuracy-87.75%25-success)
![F1 Macro](https://img.shields.io/badge/Test_F1_Macro-87.74%25-success)
![Agreement](https://img.shields.io/badge/ExecuTorch_Agreement-100%25-success)
![Speedup](https://img.shields.io/badge/Inference_Speedup-2.865x-blue)
![Dataset](https://img.shields.io/badge/Dataset-8000_images-brown)

---

## Información académica

| Información | Descripción |
|---|---|
| Universidad | Universidad Nacional de Colombia |
| Sede | Manizales |
| Programa | Ingeniería Electrónica |
| Asignatura | Procesamiento Digital de Imágenes |
| Proyecto | Proyecto final |
| Periodo académico | 2026-2 |
| Tarea de visión por computador | Clasificación multiclase de imágenes |
| Nombre del proyecto | Coffee Quality AI |

### Integrantes

- María de los Ángeles Prieto Ortega.
- [Nombre del integrante].
- [Nombre del integrante].
- [Nombre del integrante].

---

## Tabla de contenido

1. [Descripción del proyecto](#1-descripción-del-proyecto)
2. [Planteamiento del problema](#2-planteamiento-del-problema)
3. [Objetivos](#3-objetivos)
4. [Justificación de la tarea de visión por computador](#4-justificación-de-la-tarea-de-visión-por-computador)
5. [Dataset USK-Coffee](#5-dataset-usk-coffee)
6. [Metodología](#6-metodología)
7. [Preprocesamiento de imágenes](#7-preprocesamiento-de-imágenes)
8. [Arquitectura MobileNetV2](#8-arquitectura-mobilenetv2)
9. [Configuración del entrenamiento](#9-configuración-del-entrenamiento)
10. [Función de pérdida y métricas](#10-función-de-pérdida-y-métricas)
11. [Resultados del entrenamiento](#11-resultados-del-entrenamiento)
12. [Evaluación del modelo](#12-evaluación-del-modelo)
13. [Exportación con ExecuTorch](#13-exportación-con-executorch)
14. [Benchmark de rendimiento](#14-benchmark-de-rendimiento)
15. [Aplicación interactiva](#15-aplicación-interactiva)
16. [Estructura del repositorio](#16-estructura-del-repositorio)
17. [Reproducibilidad y ejecución](#17-reproducibilidad-y-ejecución)
18. [Limitaciones](#18-limitaciones)
19. [Trabajo futuro](#19-trabajo-futuro)
20. [Cumplimiento de los entregables](#20-cumplimiento-de-los-entregables)
21. [Conclusiones](#21-conclusiones)
22. [Referencias](#22-referencias)

---

# 1. Descripción del proyecto

**Coffee Quality AI** es un sistema de clasificación automática de granos de café verde arábica desarrollado mediante técnicas de procesamiento digital de imágenes, visión por computador y aprendizaje profundo.

El sistema utiliza una arquitectura de red neuronal convolucional MobileNetV2, adaptada mediante transferencia de aprendizaje, para identificar cuatro categorías de granos de café:

- Defect.
- Longberry.
- Peaberry.
- Premium.

El modelo fue entrenado utilizando el dataset USK-Coffee, compuesto por 8.000 imágenes RGB distribuidas equitativamente entre las cuatro categorías.

Posteriormente, el modelo entrenado fue exportado mediante ExecuTorch utilizando el backend XNNPACK, con el propósito de evaluar su eficiencia computacional en CPU y facilitar una futura implementación en dispositivos con recursos limitados.

Finalmente, se desarrolló una aplicación interactiva mediante Gradio que permite cargar una fotografía individual de un grano de café y visualizar su categoría predicha junto con las probabilidades asociadas a cada clase.

## Principales resultados

| Indicador | Resultado |
|---|---:|
| Imágenes utilizadas | 8.000 |
| Categorías | 4 |
| Parámetros del modelo | 2.228.996 |
| Épocas de entrenamiento | 30 |
| Mejor época | 26 |
| F1 Macro de validación | 93,8936 % |
| Accuracy de test | 87,7500 % |
| F1 Macro de test | 87,7351 % |
| Predicciones correctas | 1.404 de 1.600 |
| Concordancia PyTorch–ExecuTorch | 100 % |
| Reducción de latencia | 65,09 % |
| Reducción de RAM pico | 24,68 % |
| Reducción de RAM incremental | 61,36 % |
| Reducción del tamaño del archivo | 2,98 % |
| Factor de aceleración | 2,865× |

---

# 2. Planteamiento del problema

La clasificación de granos de café verde constituye una actividad importante dentro de los procesos de selección y control de calidad del café antes de su tostado.

Tradicionalmente, la inspección visual depende de la experiencia del personal encargado de identificar características relacionadas con la forma, tamaño, color, textura y presencia de defectos visibles.

Este procedimiento puede presentar dificultades asociadas a:

- Tiempo requerido para la inspección manual.
- Dependencia de la experiencia del evaluador.
- Variabilidad en los criterios de clasificación.
- Fatiga durante jornadas prolongadas de selección.
- Similitud visual entre diferentes categorías.
- Dificultad para mantener una clasificación consistente.

Ante esta problemática, se propone desarrollar una herramienta de apoyo basada en visión por computador que permita reconocer automáticamente las características visuales de los granos de café.

Coffee Quality AI busca contribuir a la automatización de la inspección visual mediante un modelo de aprendizaje profundo capaz de clasificar imágenes individuales de granos de café verde.

El sistema se plantea como un prototipo académico de apoyo a productores, laboratorios de calidad y centros de beneficio, sin sustituir completamente la evaluación realizada por personal especializado.

---

# 3. Objetivos

## 3.1. Objetivo general

Desarrollar un sistema de apoyo al control de calidad de granos de café verde arábica mediante técnicas de visión por computador y aprendizaje profundo, utilizando una arquitectura MobileNetV2 optimizada mediante ExecuTorch para la clasificación automática de imágenes individuales.

## 3.2. Objetivos específicos

- Analizar y preparar el dataset USK-Coffee para una tarea de clasificación multiclase.
- Verificar la integridad, distribución y consistencia de las imágenes.
- Implementar técnicas de preprocesamiento y aumento de datos.
- Adaptar MobileNetV2 mediante transferencia de aprendizaje.
- Entrenar el modelo utilizando PyTorch y aceleración mediante GPU.
- Evaluar el rendimiento mediante Accuracy, Precision, Recall y F1 Macro.
- Analizar los errores de clasificación mediante una matriz de confusión.
- Exportar el modelo entrenado mediante ExecuTorch.
- Comparar el consumo de memoria y los tiempos de inferencia del modelo original y exportado.
- Implementar una aplicación interactiva para realizar predicciones sobre imágenes individuales.
- Garantizar la reproducibilidad del proyecto mediante documentación, configuraciones y código fuente.

---

# 4. Justificación de la tarea de visión por computador

La tarea seleccionada corresponde a **clasificación multiclase de imágenes**.

Cada imagen del dataset USK-Coffee contiene un grano individual asociado a una de las cuatro categorías establecidas por los autores.

Por esta razón, el problema puede formularse como la asignación de una etiqueta a una imagen completa:

$$
f_{\theta}(I) \rightarrow
\{Defect, Longberry, Peaberry, Premium\}
$$

Donde:

- $I$ representa la imagen de entrada.
- $\theta$ representa los parámetros aprendidos por la red neuronal.
- $f_{\theta}$ representa el modelo de clasificación.

## Comparación con otras tareas

| Tarea | Aplicación | Selección |
|---|---|---|
| Clasificación | Asignar una categoría a una imagen completa | Seleccionada |
| Detección de objetos | Identificar y localizar múltiples objetos mediante cajas delimitadoras | No requerida |
| Segmentación semántica | Clasificar los píxeles de una imagen | No requerida |

La clasificación fue seleccionada porque:

1. Cada fotografía contiene un grano individual.
2. Las categorías son mutuamente excluyentes dentro del esquema de etiquetado.
3. No se requiere localizar múltiples granos.
4. No se necesitan máscaras de segmentación.
5. El dataset dispone de etiquetas por imagen.
6. Permite implementar una solución computacionalmente eficiente.

---

# 5. Dataset USK-Coffee

## 5.1. Descripción

Para el desarrollo del proyecto se utilizó el dataset **USK-Coffee**, presentado por Febriana y colaboradores en 2022.

El conjunto contiene fotografías de granos de café verde arábica recolectados en Banda Aceh, Indonesia.

Sitio oficial:

[USK-Coffee Dataset](https://coffee.comvislab-usk.org/)

El acceso al conjunto de datos fue solicitado a los responsables del dataset.

## 5.2. Categorías de clasificación

| Etiqueta | Categoría | Descripción |
|---:|---|---|
| 0 | Defect | Granos con defectos visibles, deformaciones, roturas u otras alteraciones. |
| 1 | Longberry | Granos caracterizados principalmente por su forma alargada. |
| 2 | Peaberry | Granos de apariencia generalmente pequeña y redondeada, conocidos como caracolillo. |
| 3 | Premium | Granos pertenecientes a la categoría Premium según el esquema del dataset. |

Las categorías corresponden a las etiquetas originales de USK-Coffee y no representan por sí solas una certificación comercial o sensorial de calidad.

## 5.3. Muestras del dataset

![Muestras del dataset](figures/dataset_samples.png)

## 5.4. Distribución de los datos

Se conservó la distribución original de entrenamiento, validación y prueba.

| Categoría | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Defect | 1.200 | 400 | 400 | 2.000 |
| Longberry | 1.200 | 400 | 400 | 2.000 |
| Peaberry | 1.200 | 400 | 400 | 2.000 |
| Premium | 1.200 | 400 | 400 | 2.000 |
| **Total** | **4.800** | **1.600** | **1.600** | **8.000** |
| **Porcentaje** | **60 %** | **20 %** | **20 %** | **100 %** |

El dataset presenta una distribución balanceada, con 2.000 imágenes por categoría.

Por esta razón, no fue necesario aplicar sobremuestreo, submuestreo ni ponderaciones inversas a la frecuencia de las clases.

## 5.5. Auditoría e integridad del dataset

Antes del entrenamiento se realizó una inspección completa de las imágenes.

| Característica | Resultado |
|---|---|
| Archivos analizados | 8.000 |
| Imágenes válidas | 8.000 |
| Imágenes corruptas | 0 |
| Resolución original | 256 × 256 píxeles |
| Modo de color | RGB |
| Formato | JPEG |
| Hashes SHA-256 únicos | 8.000 |
| Duplicados exactos | 0 |
| Duplicados exactos entre categorías | 0 |
| Duplicados exactos entre particiones | 0 |

La auditoría permitió comprobar la ausencia de archivos binariamente idénticos entre entrenamiento, validación y prueba.

Sin embargo, esta verificación no garantiza la ausencia de fotografías visualmente similares o imágenes diferentes correspondientes a un mismo grano.

Los resultados de la auditoría se encuentran disponibles en:

- [Auditoría del dataset](results/dataset_audit.json)
- [Distribución del dataset](results/dataset_distribution.csv)
- [Configuración del dataset](config/dataset_config.json)

---

# 6. Metodología

La metodología implementada comprende cinco etapas principales:

```mermaid
flowchart TD
    A["USK-Coffee Dataset - 8000 imágenes"] --> B["Auditoría y análisis exploratorio"]
    B --> C["Preprocesamiento y Data Augmentation"]
    C --> D["ImageFolder y DataLoaders"]
    D --> E["MobileNetV2 preentrenada"]
    E --> F["Feature Extraction - 5 épocas"]
    F --> G["Fine-Tuning - 25 épocas"]
    G --> H["Selección del mejor modelo - Época 26"]
    H --> I["Evaluación independiente - Test"]
    I --> J["Exportación ExecuTorch FP32"]
    J --> K["Benchmark CPU"]
    K --> L["Verificación de concordancia"]
    L --> M["Aplicación interactiva Gradio"]
```

Cada etapa se desarrolla en un notebook independiente de Google Colab, permitiendo conservar una estructura modular, documentada y reproducible.

---

# 7. Preprocesamiento de imágenes

Las imágenes originales presentan una resolución de 256 × 256 píxeles.

Para garantizar la compatibilidad con MobileNetV2, se redimensionaron a 224 × 224 píxeles.

## 7.1. Transformaciones de entrenamiento

| Transformación | Configuración |
|---|---|
| Resize | 224 × 224 |
| RandomHorizontalFlip | Probabilidad de 0,5 |
| RandomRotation | Entre -15° y +15° |
| Interpolación | Bilineal |
| Relleno de rotación | RGB (230, 230, 230) |
| ToTensor | Conversión a tensor |
| Normalize | Normalización ImageNet |

El aumento de datos se aplicó exclusivamente al conjunto de entrenamiento.

Durante la inspección visual inicial se identificaron bordes negros artificiales generados por las rotaciones aleatorias.

Para reducir este efecto se utilizó un relleno gris claro, cercano al fondo original de las fotografías, junto con interpolación bilineal.

![Data Augmentation](figures/augmentation_corrected.png)

## 7.2. Transformaciones de validación y prueba

En los conjuntos de validación y prueba se utilizaron únicamente transformaciones deterministas:

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

No se aplicaron transformaciones aleatorias durante la evaluación.

## 7.3. Normalización

La normalización se realizó utilizando los valores de media y desviación estándar de ImageNet.

| Canal | Media | Desviación estándar |
|---|---:|---:|
| Rojo | 0.485 | 0.229 |
| Verde | 0.456 | 0.224 |
| Azul | 0.406 | 0.225 |

La operación de normalización se expresa como:

$$
x_{normalizado}=\frac{x-\mu}{\sigma}
$$

## 7.4. Dataset y DataLoaders

Se utilizó `ImageFolder` de torchvision para cargar las imágenes organizadas por categorías.

Posteriormente, se implementaron DataLoaders de PyTorch.

| Parámetro | Train | Validation | Test |
|---|---:|---:|---:|
| Imágenes | 4.800 | 1.600 | 1.600 |
| Batch size | 32 | 32 | 32 |
| Shuffle | True | False | False |
| Num workers | 2 | 2 | 2 |
| Drop last | False | False | False |
| Lotes por época | 150 | 50 | 50 |

El tensor de entrada durante el entrenamiento presenta las dimensiones:

```text
[32, 3, 224, 224]
```

Correspondientes al formato NCHW:

- N: número de imágenes.
- C: canales de color.
- H: altura.
- W: anchura.

---

# 8. Arquitectura MobileNetV2

## 8.1. Justificación de la arquitectura

Se seleccionó MobileNetV2 debido a su equilibrio entre capacidad de clasificación y eficiencia computacional.

La arquitectura resulta adecuada para el proyecto porque:

- Permite utilizar transferencia de aprendizaje.
- Posee una cantidad relativamente reducida de parámetros.
- Utiliza convoluciones separables en profundidad.
- Incorpora bloques residuales invertidos.
- Permite extraer características espaciales relevantes.
- Facilita la exportación mediante ExecuTorch.
- Resulta apropiada para explorar aplicaciones en dispositivos con recursos limitados.

La arquitectura fue seleccionada por su adecuación a los objetivos del proyecto. No se realizó una comparación experimental con otras arquitecturas, por lo que no se afirma que sea la mejor arquitectura posible para USK-Coffee.

## 8.2. Adaptación del modelo

Se utilizaron los pesos preentrenados:

```python
MobileNet_V2_Weights.IMAGENET1K_V2
```

El clasificador original de 1.000 categorías fue sustituido por una capa lineal de cuatro salidas.

```python
model.classifier[1] = nn.Linear(
    in_features=1280,
    out_features=4
)
```

Se conservó el Dropout original de 0,2.

## 8.3. Flujo de la arquitectura

```mermaid
flowchart TD
    A["Imagen RGB - 224 x 224"] --> B["Capas convolucionales"]
    B --> C["Bloques Inverted Residual"]
    C --> D["Extracción de características"]
    D --> E["Global Average Pooling"]
    E --> F["Vector de 1280 características"]
    F --> G["Dropout - 0.2"]
    G --> H["Linear - 1280 a 4"]
    H --> I["Logits"]
    I --> J["Softmax durante inferencia"]
    J --> K["Defect"]
    J --> L["Longberry"]
    J --> M["Peaberry"]
    J --> N["Premium"]
```

## 8.4. Parámetros del modelo

| Característica | Cantidad |
|---|---:|
| Parámetros totales | 2.228.996 |
| Parámetros entrenables inicialmente | 5.124 |
| Parámetros congelados inicialmente | 2.223.872 |
| Porcentaje entrenable inicial | 0,23 % |
| Parámetros entrenables durante Fine-Tuning | 2.228.996 |

---

# 9. Configuración del entrenamiento

El entrenamiento se realizó mediante transferencia de aprendizaje y se dividió en dos etapas.

## 9.1. Feature Extraction

Durante las primeras cinco épocas se mantuvo congelado el extractor de características de MobileNetV2.

Únicamente se actualizaron los parámetros de la nueva capa clasificadora.

Adicionalmente, el extractor se mantuvo en modo evaluación para conservar las estadísticas internas de Batch Normalization.

## 9.2. Fine-Tuning

Durante las siguientes 25 épocas se descongelaron todos los parámetros del modelo.

Se utilizó una tasa de aprendizaje inferior, permitiendo adaptar gradualmente las características convolucionales al dominio específico de los granos de café.

## 9.3. Hiperparámetros

| Parámetro | Feature Extraction | Fine-Tuning |
|---|---:|---:|
| Épocas | 5 | 25 |
| Learning rate | 0.001 | 0.0001 |
| Batch size | 32 | 32 |
| Weight decay | 0.0001 | 0.0001 |
| Dropout | 0.2 | 0.2 |
| Optimizador | AdamW | AdamW |
| Función de pérdida | CrossEntropyLoss | CrossEntropyLoss |
| Métrica principal | F1 Macro | F1 Macro |
| Extractor de características | Congelado | Entrenable |

## 9.4. Configuración experimental

| Característica | Configuración |
|---|---|
| Entorno | Google Colab |
| Framework | PyTorch |
| GPU | NVIDIA Tesla T4 |
| Semilla aleatoria | 42 |
| Precisión | Float32 |
| Total de épocas | 30 |
| Mejor época | 26 |
| Tiempo acumulado de entrenamiento | 1.001,80 segundos |
| PyTorch durante entrenamiento | 2.14.1+cu130 |
| Torchvision durante entrenamiento | 0.29.1+cu130 |
| CUDA | 13.0 |

El mejor modelo fue seleccionado utilizando el mayor F1 Macro obtenido en validación.

---

# 10. Función de pérdida y métricas

## 10.1. CrossEntropyLoss

Se utilizó CrossEntropyLoss debido a que el problema corresponde a una clasificación multiclase con cuatro categorías mutuamente excluyentes.

$$
\mathcal{L}_{CE}=
-\frac{1}{N}
\sum_{n=1}^{N}
\sum_{c=1}^{C}
y_{n,c}\log(p_{n,c})
$$

Donde:

- $N$ es el número de muestras.
- $C$ es el número de categorías.
- $y_{n,c}$ representa la etiqueta real.
- $p_{n,c}$ representa la probabilidad predicha.

Durante el entrenamiento se utilizaron directamente los logits producidos por la red neuronal, dado que CrossEntropyLoss incorpora internamente la operación necesaria de LogSoftmax.

## 10.2. Optimizador AdamW

AdamW fue seleccionado como algoritmo de optimización para actualizar los parámetros entrenables de la red neuronal.

Se utilizó una configuración de Weight Decay de 0.0001 como mecanismo adicional de regularización.

## 10.3. Accuracy

Representa la proporción de imágenes correctamente clasificadas respecto al total de imágenes evaluadas.

$$
Accuracy=
\frac{Predicciones\ correctas}
{Total\ de\ predicciones}
$$

## 10.4. Precision

$$
Precision=\frac{TP}{TP+FP}
$$

Indica qué proporción de las predicciones realizadas para una categoría corresponde realmente a dicha categoría.

## 10.5. Recall

$$
Recall=\frac{TP}{TP+FN}
$$

Indica qué proporción de las muestras reales de una categoría fue reconocida correctamente.

Esta métrica resulta especialmente importante para la categoría Defect.

## 10.6. F1-score

$$
F1=
2\frac{Precision\cdot Recall}
{Precision+Recall}
$$

## 10.7. F1 Macro

Se seleccionó F1 Macro como métrica principal debido a que permite asignar la misma importancia a cada una de las cuatro categorías.

$$
F1_{Macro}=
\frac{1}{C}\sum_{c=1}^{C}F1_c
$$

En este proyecto:

$$
F1_{Macro}=
\frac{F1_D+F1_L+F1_{Pe}+F1_{Pr}}{4}
$$

Las métricas fueron calculadas considerando todas las predicciones de cada época y no mediante el promedio independiente de las métricas de cada batch.

---

# 11. Resultados del entrenamiento

## 11.1. Curvas de pérdida

![Train Loss vs Validation Loss](figures/loss_curves.png)

La curva de pérdida permite analizar el comportamiento de CrossEntropyLoss durante las etapas de entrenamiento y validación.

## 11.2. Curvas de F1 Macro

![Train F1 Macro vs Validation F1 Macro](figures/f1_curves.png)

El entrenamiento inicial del clasificador permitió alcanzar aproximadamente un 80,4 % de F1 Macro en validación.

Posteriormente, el Fine-Tuning permitió incrementar el rendimiento hasta un 93,8936 %.

## 11.3. Curvas de Accuracy

![Train Accuracy vs Validation Accuracy](figures/accuracy_curves.png)

## 11.4. Resultados de la mejor época

El mejor modelo fue obtenido durante la época 26.

| Métrica | Train | Validation |
|---|---:|---:|
| Loss | 0,020745 | 0,195006 |
| Accuracy | 99,2292 % | 93,8750 % |
| F1 Macro | 99,2293 % | 93,8936 % |

La diferencia entre las métricas de entrenamiento y validación evidencia una brecha de generalización de aproximadamente 5,34 puntos porcentuales en F1 Macro.

Durante las últimas épocas se observaron indicios de sobreajuste, debido a que el rendimiento de entrenamiento continuó aumentando mientras la validación presentó una tendencia de estabilización.

Por esta razón, se conservaron los pesos correspondientes al mayor F1 Macro de validación, en lugar de utilizar necesariamente los pesos de la última época.

Los resultados completos se encuentran en:

- [Historial del entrenamiento](results/training_history.csv)
- [Resumen del entrenamiento](results/training_summary.json)
- [Modelo entrenado](models/best_mobilenetv2.pth)

---

# 12. Evaluación del modelo

La evaluación definitiva se realizó utilizando las 1.600 imágenes correspondientes al conjunto independiente de prueba.

No se realizaron actualizaciones de los parámetros durante esta etapa.

## 12.1. Resultados globales

| Métrica | Resultado |
|---|---:|
| Test Loss | 0,433988 |
| Accuracy | 87,7500 % |
| F1 Macro | 87,7351 % |
| Precision Macro | 88,3533 % |
| Recall Macro | 87,7500 % |
| Predicciones correctas | 1.404 |
| Predicciones incorrectas | 196 |
| Total de imágenes | 1.600 |
| Tasa de error | 12,25 % |

## 12.2. Comparación entre entrenamiento, validación y prueba

| Métrica | Train | Validation | Test |
|---|---:|---:|---:|
| Loss | 0,020745 | 0,195006 | 0,433988 |
| Accuracy | 99,2292 % | 93,8750 % | 87,7500 % |
| F1 Macro | 99,2293 % | 93,8936 % | 87,7351 % |

La diferencia entre validación y test fue de aproximadamente 6,16 puntos porcentuales en F1 Macro.

Los resultados muestran que el modelo presenta una capacidad de generalización favorable, aunque todavía existen oportunidades de mejora relacionadas con el sobreajuste y las diferencias visuales entre categorías.

## 12.3. Rendimiento por categoría

| Categoría | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Defect | 93,11 % | 77,75 % | 84,74 % | 400 |
| Longberry | 93,98 % | 93,75 % | 93,87 % | 400 |
| Peaberry | 79,19 % | 93,25 % | 85,65 % | 400 |
| Premium | 87,12 % | 86,25 % | 86,68 % | 400 |
| **Macro Average** | **88,35 %** | **87,75 %** | **87,74 %** | **1.600** |

![Métricas por categoría](figures/metrics_per_class.png)

## 12.4. Matriz de confusión

![Matriz de confusión](figures/confusion_matrix.png)

| Clase real / predicha | Defect | Longberry | Peaberry | Premium |
|---|---:|---:|---:|---:|
| Defect | **311** | 20 | 46 | 23 |
| Longberry | 1 | **375** | 19 | 5 |
| Peaberry | 4 | 0 | **373** | 23 |
| Premium | 18 | 4 | 33 | **345** |

## 12.5. Análisis de resultados por categoría

### Longberry

Presentó el mejor rendimiento individual, con un F1-score del 93,87 %.

Su forma alargada puede constituir una característica visual distintiva que favorece su clasificación.

### Defect

Obtuvo una Precision del 93,11 %, pero un Recall del 77,75 %.

De los 400 granos defectuosos evaluados, 311 fueron reconocidos correctamente y 89 fueron clasificados como otras categorías.

Esta es una de las principales limitaciones del sistema desde la perspectiva del control de calidad.

### Peaberry

Presentó un Recall del 93,25 %, acompañado de una Precision del 79,19 %.

Este comportamiento indica que el modelo reconoce la mayoría de las muestras Peaberry, aunque también asigna incorrectamente esta categoría a imágenes de otras clases.

### Premium

Obtuvo un F1-score del 86,68 %, con confusiones principalmente relacionadas con las categorías Peaberry y Defect.

## 12.6. Análisis de errores

| Clase real | Clase predicha | Cantidad |
|---|---|---:|
| Defect | Peaberry | 46 |
| Premium | Peaberry | 33 |
| Defect | Premium | 23 |
| Peaberry | Premium | 23 |
| Defect | Longberry | 20 |
| Longberry | Peaberry | 19 |
| Premium | Defect | 18 |
| Otros errores | Diferentes categorías | 14 |
| **Total** | | **196** |

![Predicciones incorrectas](figures/incorrect_predictions.png)

## 12.7. Análisis complementario de granos defectuosos

Agrupando Longberry, Peaberry y Premium como categorías no defectuosas según el esquema del dataset, se obtiene el siguiente análisis complementario:

| Indicador | Resultado |
|---|---:|
| Verdaderos positivos | 311 |
| Verdaderos negativos | 1.177 |
| Falsos positivos | 23 |
| Falsos negativos | 89 |
| Accuracy binaria | 93,00 % |
| Sensibilidad a defectos | 77,75 % |
| Especificidad | 98,08 % |

Este análisis no modifica la tarea original de clasificación multiclase.

Permite comprender la utilidad del sistema como herramienta de apoyo a la inspección visual, así como la necesidad de mantener supervisión humana.

---

# 13. Exportación con ExecuTorch

## 13.1. Objetivo

La exportación mediante ExecuTorch tiene como propósito optimizar la ejecución del modelo y facilitar su futura implementación en dispositivos con recursos computacionales limitados.

Se utilizó el modelo correspondiente a la época 26, sin modificar sus parámetros entrenados.

## 13.2. Configuración de exportación

| Característica | Configuración |
|---|---|
| Arquitectura | MobileNetV2 |
| Modelo original | best_mobilenetv2.pth |
| Modelo exportado | coffee_quality.pte |
| Precisión | Float32 |
| Backend | XNNPACK |
| Dispositivo | CPU |
| Batch size | 1 |
| Dimensiones de entrada | [1, 3, 224, 224] |
| Dimensiones de salida | [1, 4] |
| Cuantización | No aplicada |

## 13.3. Procedimiento de exportación

```mermaid
flowchart TD
    A["Modelo MobileNetV2 entrenado"] --> B["torch.export.export"]
    B --> C["ExportedProgram - ATen"]
    C --> D["Conversión a Edge Dialect"]
    D --> E["XnnpackPartitioner"]
    E --> F["to_executorch"]
    F --> G["coffee_quality.pte"]
    G --> H["ExecuTorch Runtime"]
    H --> I["Inferencia en CPU"]
```

El procedimiento utiliza las herramientas de captura del grafo, transformación al dialecto Edge, particionado de operadores y serialización del modelo.

## 13.4. Archivos del modelo

| Formato | Archivo |
|---|---|
| PyTorch | [best_mobilenetv2.pth](models/best_mobilenetv2.pth) |
| ExecuTorch | [coffee_quality.pte](models/coffee_quality.pte) |

## 13.5. Verificación de concordancia predictiva

Se evaluaron las mismas 1.600 imágenes de prueba utilizando el modelo original de PyTorch y el modelo exportado mediante ExecuTorch.

Ambos modelos fueron ejecutados en CPU, utilizando precisión Float32, el mismo preprocesamiento y un tamaño de lote unitario.

| Indicador | Resultado |
|---|---:|
| Imágenes comparadas | 1.600 |
| Predicciones coincidentes | 1.600 |
| Predicciones diferentes | 0 |
| Concordancia predictiva | 100 % |
| Concordancia numérica allclose | 100 % |
| Error absoluto máximo aproximado | 0,00018215 |
| Error absoluto medio aproximado | 0,00001928 |

## 13.6. Comparación de rendimiento predictivo

| Métrica | PyTorch CPU | ExecuTorch CPU |
|---|---:|---:|
| Accuracy | 87,7500 % | 87,7500 % |
| F1 Macro | 87,7351 % | 87,7351 % |
| Precision Macro | 88,3533 % | 88,3533 % |
| Recall Macro | 87,7500 % | 87,7500 % |
| Aciertos | 1.404 | 1.404 |
| Errores | 196 | 196 |

![Comparación de matrices de confusión](figures/executorch_confusion_comparison.png)

La exportación conservó todas las categorías predichas por el modelo original sobre el conjunto de prueba.

Esto no significa que el modelo tenga un Accuracy del 100 %, sino que ambos entornos de ejecución producen las mismas decisiones de clasificación para las imágenes evaluadas.

---

# 14. Benchmark de rendimiento

Se realizaron experimentos para comparar la eficiencia computacional del modelo original de PyTorch y el modelo exportado mediante ExecuTorch.

## 14.1. Condiciones experimentales

| Parámetro | Configuración |
|---|---|
| Dispositivo | CPU |
| Precisión | Float32 |
| Batch size | 1 |
| Entrada | [1, 3, 224, 224] |
| Inferencias de calentamiento | 30 |
| Inferencias medidas | 200 por modelo |
| Repeticiones de memoria | 3 por modelo |
| Hilos configurados en PyTorch | 1 |
| Tiempo de preprocesamiento | Excluido |
| Tiempo de carga inicial | Excluido del benchmark de latencia |

Para las mediciones de memoria se utilizaron procesos independientes y se registró la memoria residente RSS mediante psutil.

## 14.2. Comparación del tamaño de los archivos

| Modelo | Tamaño |
|---|---:|
| PyTorch | 8,7390 MiB |
| ExecuTorch | 8,4788 MiB |
| **Reducción** | **2,9780 %** |

La reducción es moderada debido a que la exportación conserva los parámetros en precisión Float32, sin aplicar cuantización.

## 14.3. Benchmark de latencia

![Benchmark de latencia](figures/latency_benchmark.png)

| Estadística | PyTorch | ExecuTorch |
|---|---:|---:|
| Media | 52,2425 ms | 18,2372 ms |
| Mediana | 51,3145 ms | 14,4738 ms |
| Desviación estándar | 9,2462 ms | 6,0591 ms |
| Mínimo | 39,3900 ms | 12,9035 ms |
| Máximo | 80,7245 ms | 36,0892 ms |
| Percentil 95 | 68,4961 ms | 27,9460 ms |

La reducción porcentual del tiempo de inferencia se calcula como:

$$
R_T=
\frac{T_{PyTorch}-T_{ExecuTorch}}
{T_{PyTorch}}\times100
$$

El factor de aceleración se calcula mediante:

$$
Speedup=
\frac{T_{PyTorch}}{T_{ExecuTorch}}
$$

### Resultados

- **Reducción de latencia: 65,09 %.**
- **Factor de aceleración: 2,865×.**

ExecuTorch permitió reducir considerablemente el tiempo promedio de inferencia en CPU bajo las condiciones experimentales evaluadas.

## 14.4. Benchmark de memoria RAM

![Benchmark de memoria RAM](figures/memory_benchmark.png)

| Indicador | PyTorch | ExecuTorch | Reducción |
|---|---:|---:|---:|
| RAM pico | 730,6589 MiB | 550,3073 MiB | 24,68 % |
| Incremento de RAM | 48,1315 MiB | 18,6003 MiB | 61,36 % |

La memoria RAM pico corresponde al mayor consumo residente observado durante la carga y ejecución del modelo.

El incremento de memoria corresponde a la diferencia entre la memoria pico observada y la memoria inicial de cada proceso.

$$
\Delta M=M_{pico}-M_{inicial}
$$

La reducción porcentual de memoria se obtiene mediante:

$$
R_M=
\frac{M_{PyTorch}-M_{ExecuTorch}}
{M_{PyTorch}}\times100
$$

Estas mediciones incluyen los recursos utilizados por los respectivos entornos de ejecución de Python.

Por tanto, no representan directamente el consumo que tendría una implementación nativa de ExecuTorch sobre hardware embebido.

## 14.5. Comparación entre experimentos

Se realizaron dos experimentos de optimización durante el desarrollo del proyecto.

| Indicador | Experimento inicial | Experimento final |
|---|---:|---:|
| Latencia PyTorch | 29,4306 ms | 52,2425 ms |
| Latencia ExecuTorch | 13,2752 ms | 18,2372 ms |
| Reducción de latencia | 54,89 % | 65,09 % |
| Factor de aceleración | 2,217× | 2,865× |
| Reducción de RAM pico | 19,78 % | 24,68 % |
| Reducción de RAM incremental | 61,31 % | 61,36 % |

Los tiempos absolutos pueden variar debido a las condiciones del entorno de ejecución de Google Colab.

Las cifras principales de este repositorio corresponden al experimento final, evitando combinar resultados de diferentes ejecuciones como si correspondieran a una única prueba.

## 14.6. Resumen de optimización

| Indicador | Ganancia obtenida |
|---|---:|
| Reducción del tamaño del archivo | 2,98 % |
| Reducción de latencia | 65,09 % |
| Reducción de RAM pico | 24,68 % |
| Reducción de RAM incremental | 61,36 % |
| Factor de aceleración | 2,865× |
| Concordancia predictiva | 100 % |
| Pérdida observada de Accuracy | 0 puntos porcentuales |
| Pérdida observada de F1 Macro | 0 puntos porcentuales |

Los resultados evidencian que la exportación mediante ExecuTorch permitió obtener mejoras computacionales sin modificar las decisiones de clasificación del modelo original en las 1.600 imágenes evaluadas.

Los registros experimentales se encuentran disponibles en:

- [Resumen del benchmark](results/benchmark_summary.json)
- [Mediciones de latencia](results/latency_runs.csv)
- [Estadísticas de latencia](results/latency_statistics.csv)
- [Mediciones de memoria](results/memory_benchmark_runs.csv)
- [Resumen de memoria](results/memory_benchmark_summary.csv)
- [Evaluación comparativa](results/executorch_evaluation.csv)
- [Predicciones de ExecuTorch](results/executorch_predictions.csv)

---

# 15. Aplicación interactiva

Se desarrolló una aplicación interactiva mediante Gradio para realizar inferencias utilizando el modelo exportado con ExecuTorch.

## 15.1. Funcionamiento

```mermaid
flowchart TD
    A["Usuario carga una fotografía"] --> B["Conversión a RGB"]
    B --> C["Resize 224 x 224"]
    C --> D["Conversión a tensor"]
    D --> E["Normalización ImageNet"]
    E --> F["ExecuTorch Runtime"]
    F --> G["MobileNetV2 - coffee_quality.pte"]
    G --> H["Logits"]
    H --> I["Softmax"]
    I --> J["Predicción y probabilidades"]
```

## 15.2. Características de la aplicación

- Carga de fotografías individuales.
- Inferencia utilizando el modelo exportado.
- Ejecución mediante CPU.
- Visualización de la categoría predicha.
- Presentación de las probabilidades de las cuatro clases.
- Conservación del preprocesamiento utilizado durante el entrenamiento.
- Posibilidad de ejecución desde Google Colab.
- Preparación para publicación en Hugging Face Spaces.

## 15.3. Demostración

![Aplicación Coffee Quality AI](figures/demo_interface.png)

### Google Colab

La aplicación puede ejecutarse mediante el notebook:

[05 - Coffee Quality AI Demo](notebooks/05_Coffee_Quality_AI_Demo.ipynb)

El enlace público generado mediante Gradio es temporal y depende de que el entorno de ejecución permanezca activo.

### Hugging Face Spaces

La aplicación se encuentra preparada para su publicación.

**Estado:** publicación pendiente de confirmar.

<!-- Agregar aquí el enlace permanente del Space una vez publicado. -->

## 15.4. Recomendaciones para realizar predicciones

Para obtener resultados acordes con el dominio de entrenamiento, se recomienda utilizar:

- Una fotografía de un solo grano de café verde.
- Fondo claro y uniforme.
- Iluminación adecuada.
- Imagen enfocada.
- Grano completamente visible.
- Ausencia de elementos adicionales.

El modelo no fue entrenado para clasificar fotografías con múltiples granos de café, recipientes completos, plantas de café o granos tostados.

Las probabilidades obtenidas mediante Softmax no representan una garantía de clasificación correcta ni una certificación de calidad.

---

# 16. Estructura del repositorio

```text
Coffee-Quality-AI/
│
├── notebooks/
│   ├── 01_Coffee_Quality_AI_Dataset.ipynb
│   ├── 02_Coffee_Quality_AI_Training.ipynb
│   ├── 03_Coffee_Quality_AI_Evaluation.ipynb
│   ├── 04_Coffee_Quality_AI_ExecuTorch.ipynb
│   └── 05_Coffee_Quality_AI_Demo.ipynb
│
├── config/
│   └── dataset_config.json
│
├── models/
│   ├── best_mobilenetv2.pth
│   └── coffee_quality.pte
│
├── results/
│   ├── dataset_audit.json
│   ├── dataset_distribution.csv
│   ├── training_history.csv
│   ├── training_summary.json
│   ├── evaluation_summary.json
│   ├── classification_report.csv
│   ├── confusion_matrix.csv
│   ├── confusion_matrix_normalized.csv
│   ├── classification_errors.csv
│   ├── test_predictions.csv
│   ├── latency_runs.csv
│   ├── latency_statistics.csv
│   ├── memory_benchmark_runs.csv
│   ├── memory_benchmark_summary.csv
│   ├── executorch_evaluation.csv
│   ├── executorch_predictions.csv
│   └── benchmark_summary.json
│
├── figures/
│   ├── dataset_samples.png
│   ├── augmentation_corrected.png
│   ├── loss_curves.png
│   ├── f1_curves.png
│   ├── accuracy_curves.png
│   ├── metrics_per_class.png
│   ├── confusion_matrix.png
│   ├── incorrect_predictions.png
│   ├── latency_benchmark.png
│   ├── memory_benchmark.png
│   ├── executorch_confusion_comparison.png
│   └── demo_interface.png
│
├── app/
│   ├── app.py
│   └── requirements.txt
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# 17. Reproducibilidad y ejecución

## 17.1. Tecnologías utilizadas

| Tecnología | Aplicación |
|---|---|
| Python | Lenguaje de programación |
| PyTorch | Implementación y entrenamiento |
| Torchvision | Modelos y transformaciones |
| NumPy | Procesamiento numérico |
| Pandas | Organización de resultados |
| Matplotlib | Visualización de resultados |
| Scikit-learn | Métricas de evaluación |
| Pillow | Carga y procesamiento de imágenes |
| ExecuTorch | Exportación y ejecución optimizada |
| XNNPACK | Backend de aceleración |
| Psutil | Medición de memoria |
| Gradio | Aplicación interactiva |
| Google Colab | Entorno experimental |
| Google Drive | Almacenamiento de datos y modelos |
| GitHub | Control de versiones y documentación |

## 17.2. Obtener el dataset

Solicitar acceso al conjunto de datos mediante el sitio oficial:

https://coffee.comvislab-usk.org/

El dataset original debe conservar la siguiente estructura:

```text
USK-Coffee/
├── train/
│   ├── defect/
│   ├── longberry/
│   ├── peaberry/
│   └── premium/
├── val/
│   ├── defect/
│   ├── longberry/
│   ├── peaberry/
│   └── premium/
└── test/
    ├── defect/
    ├── longberry/
    ├── peaberry/
    └── premium/
```

El dataset completo no se incluye en este repositorio debido a que su redistribución está sujeta a las condiciones establecidas por sus autores.

## 17.3. Preparar Google Drive

Ubicar el dataset y los archivos del proyecto dentro de Google Drive utilizando la siguiente organización:

```text
MyDrive/
├── USK-Coffee/
└── Coffee_Quality_AI/
    ├── config/
    ├── models/
    ├── results/
    ├── figures/
    └── app/
```

Los notebooks utilizan estas rutas como configuración inicial:

```python
DRIVE_DATASET_PATH = "/content/drive/MyDrive/USK-Coffee"

PROJECT_PATH = "/content/drive/MyDrive/Coffee_Quality_AI"
```

Durante la ejecución, los archivos del dataset se copian al almacenamiento local de Google Colab para reducir el costo de acceso a las imágenes.

## 17.4. Orden de ejecución

| Notebook | Descripción | Entorno recomendado |
|---|---|---|
| [01 - Dataset](notebooks/01_Coffee_Quality_AI_Dataset.ipynb) | Auditoría, análisis exploratorio y preprocesamiento | CPU |
| [02 - Training](notebooks/02_Coffee_Quality_AI_Training.ipynb) | Arquitectura, transferencia de aprendizaje y entrenamiento | GPU |
| [03 - Evaluation](notebooks/03_Coffee_Quality_AI_Evaluation.ipynb) | Evaluación y análisis de errores | CPU o GPU |
| [04 - ExecuTorch](notebooks/04_Coffee_Quality_AI_ExecuTorch.ipynb) | Exportación, memoria, latencia y concordancia | CPU |
| [05 - Demo](notebooks/05_Coffee_Quality_AI_Demo.ipynb) | Aplicación interactiva y despliegue | CPU |

Los notebooks deben ejecutarse en el orden indicado cuando se desea reproducir el proyecto desde su etapa inicial.

Se recomienda utilizar entornos independientes para entrenamiento y exportación, debido a las posibles diferencias de compatibilidad entre las dependencias de PyTorch y ExecuTorch.

## 17.5. Reutilizar el modelo entrenado

El notebook de entrenamiento permite recuperar los archivos generados previamente mediante la configuración:

```python
RETRAIN = False
```

Para reutilizar los resultados existentes deben estar disponibles:

```text
best_mobilenetv2.pth
training_history.csv
training_summary.json
dataset_config.json
```

Esto permite recuperar el modelo entrenado y generar las gráficas sin repetir las 30 épocas.

## 17.6. Reproducir el entrenamiento

Para realizar un nuevo entrenamiento se debe configurar:

```python
RETRAIN = True
```

Se recomienda utilizar una carpeta experimental independiente para evitar sobrescribir los pesos y resultados originales.

El entrenamiento utiliza una semilla aleatoria de 42 y configuraciones orientadas a favorecer la reproducibilidad.

No obstante, los resultados pueden presentar pequeñas variaciones dependiendo del hardware, las versiones de las librerías y las condiciones del entorno de ejecución.

## 17.7. Configuración de etiquetas

La correspondencia entre las salidas de la red neuronal y las categorías se encuentra almacenada en `dataset_config.json`.

```json
{
    "defect": 0,
    "longberry": 1,
    "peaberry": 2,
    "premium": 3
}
```

Esta configuración debe conservarse durante el entrenamiento, evaluación, exportación e inferencia.

---

# 18. Limitaciones

Aunque los resultados obtenidos son favorables para un prototipo académico, el sistema presenta las siguientes limitaciones:

1. El modelo fue entrenado para clasificar fotografías individuales de granos de café verde arábica.

2. No permite identificar múltiples granos dentro de una misma imagen.

3. No realiza detección de objetos ni segmentación semántica.

4. No identifica subcategorías específicas de defectos.

5. El Recall de la categoría Defect fue del 77,75 %, por lo que algunos granos defectuosos pueden clasificarse como otras categorías.

6. Se identificaron indicios de sobreajuste durante las últimas épocas de entrenamiento.

7. Las imágenes fuera del dominio de entrenamiento pueden producir predicciones incorrectas, incluso con probabilidades elevadas.

8. El dataset contiene imágenes obtenidas en Indonesia, por lo que se requieren evaluaciones adicionales antes de aplicar el modelo a granos producidos en Colombia.

9. La clasificación visual no sustituye la evaluación sensorial, la medición de humedad ni las pruebas de inocuidad.

10. La ausencia de duplicados exactos no garantiza la ausencia de fotografías diferentes de un mismo grano.

11. Los resultados de memoria y latencia dependen del entorno computacional utilizado.

12. La configuración del número de hilos de PyTorch no garantiza una configuración idéntica de hilos internos de XNNPACK.

13. No se realizaron pruebas sobre dispositivos embebidos físicos.

14. Las probabilidades de Softmax no fueron calibradas para representar garantías de clasificación correcta.

Por estas razones, Coffee Quality AI se presenta como una herramienta de apoyo a la inspección visual y no como un sistema autónomo certificado de control de calidad.

---

# 19. Trabajo futuro

Como posibles líneas de continuación del proyecto se plantean:

- Evaluar la capacidad de generalización utilizando imágenes de café colombiano.
- Ampliar el dataset mediante fotografías obtenidas en condiciones reales.
- Mejorar el reconocimiento de granos defectuosos.
- Estudiar técnicas adicionales de regularización.
- Evaluar métodos de calibración de probabilidades.
- Analizar imágenes fuera del dominio de entrenamiento.
- Incorporar detección o segmentación para clasificar múltiples granos.
- Estudiar técnicas de cuantización INT8.
- Evaluar el modelo sobre dispositivos embebidos.
- Integrar el sistema en una estación de inspección visual.
- Desarrollar mecanismos de separación automatizada de granos.

Estas actividades corresponden a posibles trabajos futuros y no hacen parte de los experimentos realizados en la versión actual.

---

# 20. Cumplimiento de los entregables

| Requerimiento | Evidencia | Estado |
|---|---|---|
| Solución a un problema real | Coffee Quality AI | Completado |
| Clasificación de imágenes | MobileNetV2 | Completado |
| Modelo entrenado | best_mobilenetv2.pth | Completado |
| Train Loss vs Validation Loss | loss_curves.png | Completado |
| Train Metric vs Validation Metric | f1_curves.png | Completado |
| Justificación de arquitectura | Notebook 02 y README | Completado |
| Justificación de Loss y métricas | Notebook 02 y README | Completado |
| Reporte de evaluación | Notebook 03 | Completado |
| Matriz de confusión | confusion_matrix.png | Completado |
| Exportación con ExecuTorch | coffee_quality.pte | Completado |
| Comparación de memoria | memory_benchmark.png | Completado |
| Comparación de latencia | latency_benchmark.png | Completado |
| Verificación de concordancia | Notebook 04 | Completado |
| Aplicación interactiva | Notebook 05 - Gradio | Completado |
| Hugging Face Space | Aplicación preparada | Pendiente de publicación |
| Repositorio reproducible | GitHub | En organización |
| README | README.md | Documentado |
| Presentación final | Sustentación académica | Pendiente |
| Evaluación aleatoria en vivo | Aplicación interactiva | Pendiente de sustentación |

---

# 21. Conclusiones

El desarrollo de Coffee Quality AI permitió implementar una solución de visión por computador orientada a la clasificación automática de granos de café verde arábica.

La utilización del dataset USK-Coffee permitió trabajar con una base de datos balanceada, compuesta por 8.000 imágenes distribuidas en cuatro categorías.

La arquitectura MobileNetV2 presentó un equilibrio favorable entre capacidad de clasificación y eficiencia computacional, permitiendo aplicar transferencia de aprendizaje y realizar posteriormente la exportación mediante ExecuTorch.

Durante el entrenamiento se obtuvo un F1 Macro de validación del 93,8936 %, mientras que la evaluación independiente sobre test permitió alcanzar un Accuracy del 87,75 % y un F1 Macro del 87,7351 %.

El análisis de la matriz de confusión permitió identificar las principales dificultades del modelo, particularmente en el reconocimiento de granos defectuosos y en las similitudes visuales entre diferentes categorías.

La exportación mediante ExecuTorch conservó el 100 % de las categorías predichas sobre las 1.600 imágenes evaluadas, obteniendo una reducción de latencia del 65,09 %, una reducción de memoria RAM pico del 24,68 % y una reducción de memoria incremental del 61,36 % en el experimento final.

Estos resultados demuestran que es posible mejorar la eficiencia computacional del modelo sin modificar sus decisiones de clasificación en el conjunto de prueba.

Finalmente, la implementación de una aplicación interactiva mediante Gradio permitió integrar las etapas de preprocesamiento, inferencia y visualización de resultados en un prototipo funcional.

Coffee Quality AI constituye una herramienta académica de apoyo al control de calidad del café, con posibilidades de ampliación hacia aplicaciones de inspección visual automatizada y sistemas embebidos.

---

# 22. Referencias

## Dataset

- Febriana et al. (2022). *USK-Coffee Dataset*. IEEE.
- Sitio oficial del dataset: https://coffee.comvislab-usk.org/

## Material académico

Universidad Nacional de Colombia, Sede Manizales.

Asignatura: Procesamiento Digital de Imágenes, periodo 2026-2.

Materiales utilizados durante el desarrollo del proyecto:

- Clase 6 - Redes neuronales convolucionales y Deep Learning.
- Clase 9 - Clasificación de imágenes.
- Clase 12 - Exportación mediante ExecuTorch.
- Clase 12 - Hugging Face Spaces.
- Parte 2 - Ejecución de aplicaciones interactivas mediante Gradio y Google Colab.
- Propuesta aprobada del proyecto final Coffee Quality AI.

## Referencia técnica

- PyTorch. *Getting Started with ExecuTorch — MobileNetV2*, referencia técnica incluida en la propuesta del proyecto.

---

## Agradecimientos

Se agradece a los responsables del dataset USK-Coffee por facilitar el acceso a las imágenes utilizadas durante el desarrollo del proyecto.

Asimismo, se reconoce el acompañamiento académico de la asignatura Procesamiento Digital de Imágenes de la Universidad Nacional de Colombia, Sede Manizales.

---

## Uso académico y disponibilidad de los datos

Este proyecto fue desarrollado con fines académicos.

Los derechos correspondientes al dataset USK-Coffee pertenecen a sus respectivos autores.

El acceso y la redistribución de las imágenes originales están sujetos a las condiciones establecidas por los responsables del dataset.

La publicación del código, modelos y evidencias debe respetar dichas condiciones.

---

<div align="center">

### Coffee Quality AI

**Visión por computador aplicada al control de calidad del café**

MobileNetV2 · PyTorch · ExecuTorch · Gradio

Universidad Nacional de Colombia  
Sede Manizales  
Procesamiento Digital de Imágenes — 2026-2

☕ 🇨🇴

</div>
