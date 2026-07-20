from skimage.measure import label, regionprops
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np # Import numpy for the inversion
import position

# Obtener la placa detectada
plate = position.plate_image

if plate is None:
    raise Exception("No se encontró ninguna placa. Ejecuta primero position.py")

# INVERTIR LA IMAGEN: 
# Los caracteres negros se vuelven True (blanco/fondo) y el fondo blanco se vuelve False (negro)
plate_inverted = plate == 0 

# Etiquetar los caracteres usando la imagen invertida
label_image = label(plate_inverted)

fig, ax = plt.subplots(figsize=(10, 4))
# Sigue mostrando la placa original para mejor visualización
ax.imshow(plate, cmap="gray") 

characters = []

# Dimensiones de la placa
plate_height = plate.shape[0]
plate_width = plate.shape[1]

for region in regionprops(label_image):

    # Eliminar ruido
    if region.area < 30:
        continue

    min_row, min_col, max_row, max_col = region.bbox

    height = max_row - min_row
    width = max_col - min_col

    ratio = height / width

    # Condiciones típicas para un carácter
    if (
        height > plate_height * 0.35 and
        height < plate_height * 0.95 and
        width > plate_width * 0.02 and
        width < plate_width * 0.20 and
        ratio > 1.2
    ):

        # Guardar el recorte de la placa original
        character = plate[min_row:max_row, min_col:max_col]
        characters.append((min_col, character))

        rect = patches.Rectangle(
            (min_col, min_row),
            width,
            height,
            edgecolor="red",
            linewidth=2,
            fill=False
        )

        ax.add_patch(rect)

plt.title("Caracteres detectados")
plt.axis("off")
plt.show()

# Ordenar caracteres de izquierda a derecha
characters = sorted(characters, key=lambda x: x[0])

# Mostrar cada carácter
for i, (_, character) in enumerate(characters):
    plt.figure(figsize=(2, 3))
    plt.imshow(character, cmap="gray")
    plt.title(f"Carácter {i+1}")
    plt.axis("off")
    plt.show()