from keras.applications import EfficientNetB0
from keras.models import Sequential
from keras.layers import Dense, GlobalAveragePooling2D


def crear_modelo():
    base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3)
    )

    # Conservamos lo aprendido durante el preentrenamiento.
    base.trainable = False

    modelo = Sequential([
        base,
        GlobalAveragePooling2D(),
        Dense(128, activation="relu"),
        Dense(2, activation="softmax")
    ])

    modelo.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return modelo


if __name__ == "__main__":
    modelo = crear_modelo()
    modelo.summary()