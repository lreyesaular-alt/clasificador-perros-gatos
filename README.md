# Clasificador de perros y gatos con EfficientNetB0 🐶🐱

Proyecto de clasificación de imágenes desarrollado con Python, TensorFlow y Keras, utilizando una red neuronal convolucional basada en EfficientNetB0.

## Objetivo

Construir un modelo de aprendizaje profundo capaz de distinguir imágenes de perros y gatos.

## Dataset

Se utiliza el conjunto de datos *Dogs vs. Cats*, con 1.000 imágenes seleccionadas para este proyecto:

- 500 imágenes de gatos.
- 500 imágenes de perros.

Las imágenes se redimensionan a 224 × 224 píxeles.

El conjunto se divide en un 80 % para entrenamiento y un 20 % para validación.

Las fotografías no se incluyen en el repositorio debido a su tamaño.

## Modelo

Se utiliza EfficientNetB0 mediante dos enfoques:

1. **Entrenamiento desde cero:** EfficientNetB0 sin pesos preentrenados (`weights=None`).
2. **Transfer learning:** EfficientNetB0 con pesos de ImageNet y la base convolucional congelada.

La arquitectura incorpora una capa `GlobalAveragePooling2D`, una capa densa de 128 neuronas con activación ReLU y una salida de dos neuronas con activación softmax.

## Resultados

| Modelo | Precisión de validación |
|---|---:|
| EfficientNetB0 desde cero | 50,5 % |
| EfficientNetB0 con transfer learning (test independiente) | **100 %** |

Además de la validación, se evaluó el mejor modelo con 100 imágenes independientes (50 gatos y 50 perros), obteniendo una precisión del 100 %.

## Tecnologías

- Python 3.11
- TensorFlow
- Keras
- Matplotlib
- NumPy

## Estructura principal

```text
clasificador-perros-gatos/
├── data/
│   └── train/
│       ├── cat/
│       └── dog/
├── models/
│   ├── mejor_modelo.keras
│   └── modelo_final.keras
├── src/
│   ├── clasificador.py
│   ├── modelo.py
│   └── entrenar.py
├── requirements.txt
└── README.md
```

## Instalación

Se recomienda utilizar Python 3.11 y crear un entorno virtual.

```bash
python -m venv .venv
```

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

## Preparación de los datos

Descargar el conjunto de datos *Dogs vs. Cats* y organizar las imágenes JPEG en las carpetas `data/train/cat/` y `data/train/dog/`.

El código de entrenamiento utiliza estas carpetas para identificar las dos clases.

## Ejecución

Visualizar nueve imágenes de cada categoría:

```bash
python src/clasificador.py
```

Entrenar el modelo:

```bash
python src/entrenar.py
```

El entrenamiento utiliza `ModelCheckpoint` y `EarlyStopping` para guardar el mejor modelo y controlar el proceso de aprendizaje.

Los modelos se guardan en la carpeta `models/`.

## Conclusión

El aprendizaje por transferencia permitió mejorar considerablemente la precisión de validación respecto al entrenamiento desde cero, demostrando la utilidad de aprovechar modelos previamente entrenados cuando se dispone de un conjunto reducido de imágenes.

Proyecto realizado como parte de la formación de **4Geeks Academy**.