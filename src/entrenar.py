
from pathlib import Path

from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.utils import image_dataset_from_directory

from modelo import crear_modelo


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "train"
MODELS_DIR = BASE_DIR / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Cargar imágenes y reservar un 20 % para validación
entrenamiento = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(224, 224),
    batch_size=16,
    label_mode="categorical",
)

validacion = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(224, 224),
    batch_size=16,
    label_mode="categorical",
)

print("Categorías:", entrenamiento.class_names)

# Construir nuestro modelo
modelo = crear_modelo()

# Guardar la mejor versión durante el entrenamiento
callbacks = [
    ModelCheckpoint(
        MODELS_DIR / "mejor_modelo.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    ),
]

# Entrenar
historial = modelo.fit(
    entrenamiento,
    validation_data=validacion,
    epochs=5,
    callbacks=callbacks,
)

# Evaluar
perdida, precision = modelo.evaluate(validacion)
print(f"Precisión de validación: {precision:.2%}")

# Guardar el modelo final
modelo.save(MODELS_DIR / "modelo_final.keras")
print("Entrenamiento terminado. Modelos guardados.")
