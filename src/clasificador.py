
from pathlib import Path
import matplotlib.pyplot as plt

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Crear la carpeta de modelos si no existe
MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("🐶🐱 Clasificador de perros y gatos")
print(f"Carpeta de datos: {DATA_DIR}")
print(f"Carpeta de modelos: {MODELS_DIR}")


def mostrar_imagenes(categoria):
    """Muestra las primeras 9 imágenes de una categoría."""

    carpeta = DATA_DIR / "train" / categoria
    imagenes = sorted(carpeta.glob("*.jpg"))[:9]

    if len(imagenes) < 9:
        print(f"⚠️ No hay suficientes imágenes en {carpeta}")
        return

    fig, ejes = plt.subplots(3, 3, figsize=(9, 9))

    nombre = "Perros 🐶" if categoria == "dog" else "Gatos 🐱"
    fig.suptitle(f"Primeras 9 imágenes: {nombre}", fontsize=16)

    for eje, imagen in zip(ejes.flat, imagenes):
        foto = plt.imread(imagen)
        eje.imshow(foto)
        eje.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    mostrar_imagenes("dog")
    mostrar_imagenes("cat")
