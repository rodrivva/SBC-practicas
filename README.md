# Sistemas Basados en el Conocimiento (SBC) — UCLM

Prácticas universitarias de la asignatura **Sistemas Basados en el Conocimiento** (*Grado en Ingeniería Informática · Mención en Computación, Universidad de Castilla-La Mancha*).

> **Demo interactiva en vivo:** explora el simulador C4.5 vs. Motor Difuso Mamdani, el árbol interactivo con post-poda Laplace y los benchmarks completos en **[www.rodrigodiazq.com/ai-lab/#sbc-fuzzy-c45](https://www.rodrigodiazq.com/ai-lab/#sbc-fuzzy-c45)**.

**Autores:** Rodrigo Díaz Quintanar & José María Romero Tendero  
**Dataset:** [UCI Adult / Census Income](https://archive.ics.uci.edu/dataset/2/adult) (`32.561` muestras de entrenamiento · `16.281` de test · 14 variables predictoras: 6 continuas y 8 discretas · clasificación binaria desbalanceada `<=50K` / `>50K`, baseline Zero-R `75,92%`).

---

## Estructura del repositorio

```text
SBC-practicas/
├── Práctica 1/
│   ├── Practica_1_2025.ipynb      # Estudio CART (scikit-learn) + implementación C4.5 desde cero
│   ├── adult.csv
│   └── adult_test.csv
└── Practica 2/
    ├── Practica_2_2026.ipynb      # FuzzyEncoder + Árbol Difuso + SBRDL Mamdani (scikit-fuzzy)
    ├── ControlDifusoExample.ipynb # Ejemplo base de control difuso
    ├── adult.csv
    └── adult_test.csv
```

---

## Práctica 1 — Árboles de Decisión: C4.5 desde cero vs. `scikit-learn`

### Qué se implementó
- **Estudio comparativo en `scikit-learn` (`DecisionTreeClassifier` / CART)**: análisis sistemático de `criterion` (`gini` vs `entropy`), `max_depth` y `min_samples_leaf`, evidenciando el sobreajuste del árbol sin limitar (`99,99%` train / `81,14%` test · `9.315` nodos) frente al punto óptimo (`max_depth=10`, `min_samples_leaf=6` → **`86,18%` test · `0,660` F1 · `473` nodos**).
- **Clasificador `C45Classifier` desde cero** heredando de `BaseEstimator` y `ClassifierMixin` (`fit`, `predict`, `score`):
  - **Variables discretas**: ramificación múltiple nativa (sin *One-Hot Encoding*) y *fallback* a la clase mayoritaria del nodo para categorías no vistas en entrenamiento.
  - **Variables continuas**: bipartición binaria (`<= umbral` / `> umbral`) con optimización de búsqueda evaluando únicamente **fronteras donde cambia la etiqueta de clase** tras ordenar los valores.
  - **Métricas de impureza desde cero**: Error de Clasificación, Índice Gini y Entropía Condicional.
  - **Post-poda *bottom-up* con suavizado de Laplace** (`_prune_tree`): estima el error pesimista de colapsar cada subárbol a una hoja frente al error ponderado de sus hijos.
  - **Selección de características (`fnlwgt`)**: al detectar que el peso censal `fnlwgt` generaba **8.620 cortes candidatos en un solo nodo raíz** y empeoraba la generalización, su eliminación redujo drásticamente el tiempo de entrenamiento y mejoró el rendimiento en test.

### Resumen de resultados en Test (`16.281` muestras)

| Modelo / Configuración | Accuracy Train | Accuracy Test | F1-Score Test (`>50K`) | Nodos | Profundidad |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-R Baseline (siempre `<=50K`) | 75,92% | 75,92% | 0,000 | 1 | 0 |
| `scikit-learn` CART (sin limitar — sobreajuste) | 99,99% | 81,14% | 0,614 | 9.315 | 52 |
| `C45Classifier` propio · Solo discretas (sin poda) | 85,28% | 82,65% | 0,587 | 2.701 | 8 |
| `C45Classifier` propio · Solo discretas (**poda Laplace**) | 84,64% | 82,89% | 0,592 | **1.505** (*-44,3%*) | 7 |
| `C45Classifier` propio · Mixto sin `fnlwgt` (**poda Laplace**) | 88,34% | 85,09% | 0,635 | **1.726** (*-19,8%*) | 8 |
| `C45Classifier` propio · Mixto sin `fnlwgt` (sin poda) | 88,69% | **85,15%** | **0,649** | 2.151 | 8 |
| `scikit-learn` CART (óptimo: `entropy`, `depth=10`, `leaf=6`) | 86,50% | **86,18%** | **0,660** | 473 | 10 |

---

## Práctica 2 — Sistemas Basados en Reglas Difusas tipo Mamdani (SBRDL)

### Arquitectura implementada
1. **Variables lingüísticas y fuzzificación (`NumericFuzzyVariable`, `DiscreteFuzzyVariable`, `FuzzyEncoder`)**:
   - Transformación de variables continuas en conjuntos difusos triangulares uniformes (`['Low', 'Mid', 'High']`) mediante `scikit-fuzzy` (`automf` e interpolación de pertenencia $\mu(x)$ con `fuzzify` vectorizado en NumPy).
   - Codificación puntual (`0` / `1`) para variables discretas dentro del mismo universo de discurso.
2. **Árbol de decisión difuso (`C45Classifier` + `Node.class_distribution`)**:
   - Entrenamiento sobre el dataset fuzzificado almacenando la distribución de probabilidad de clases en cada nodo hoja (**`82,10%` accuracy en test** con `max_depth=2`).
3. **Motor de inferencia Mamdani (`TreeRuleBasedSystem`)**:
   - **Extracción automática de reglas** (`_extract_rules`): traduce cada camino raíz → hoja en una regla lingüística legible (`SI relationship ES Husband Y education ES Bachelors ENTONCES >50K`) y construye el `ControlSystem` con T-norma `min` y S-norma `max`.
   - **Inferencia recursiva ponderada sobre el árbol difuso** (`predict` / `_partial_predict`): evalúa todas las ramas activas acumulando el mínimo grado de pertenencia y ponderando por la distribución en hojas — clasifica las **16.281 muestras de test en `0,13 s`** (`82,10%` accuracy).
   - **Pruebas de robustez fuera de dominio**: verificación explícita ante categorías inéditas y valores numéricos extremos (p. ej. `age = 150`, saturando suavemente en la pertenencia máxima de `High`).

---

## Stack & Reproducción

- **Lenguaje y librerías:** Python 3, NumPy, Pandas, SciPy, Scikit-Learn, Scikit-Fuzzy, Matplotlib, Seaborn.
- **Ejecución:** abrir `Práctica 1/Practica_1_2025.ipynb` o `Practica 2/Practica_2_2026.ipynb` en Jupyter Notebook / VS Code con las dependencias instaladas:

```bash
pip install numpy pandas scipy scikit-learn scikit-fuzzy matplotlib seaborn
```
