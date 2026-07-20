from skimage import measure
from skimage.measure import regionprops
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import gray

# Etiquetar regiones conectadas
label_image = measure.label(gray.binary_image)

# Dimensiones esperadas de la placa
plate_dimensions = (
    0.18 * label_image.shape[0],   # Alto mínimo
    0.25 * label_image.shape[0],   # Alto máximo
    0.25 * label_image.shape[1],   # Ancho mínimo
    0.45 * label_image.shape[1]    # Ancho máximo
)

min_height, max_height, min_width, max_width = plate_dimensions

plate_like_objects = []
plate_objects_coordinates = []

plate_image = None

fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.imshow(gray.gray_image, cmap="gray")

for region in regionprops(label_image):

    if region.area < 1000:
        continue

    min_row, min_col, max_row, max_col = region.bbox

    region_height = max_row - min_row
    region_width = max_col - min_col

    # Ignorar regiones de la parte superior
    if min_row < label_image.shape[0] * 0.35:
        continue

    ratio = region_width / region_height

    if (min_height <= region_height <= max_height and
        min_width <= region_width <= max_width and
        2.0 <= ratio <= 4.5):

        # Guardar la placa detectada
        plate_image = gray.binary_image[min_row:max_row, min_col:max_col]

        plate_like_objects.append(plate_image)
        plate_objects_coordinates.append(
            (min_row, min_col, max_row, max_col)
        )

        rect = patches.Rectangle(
            (min_col, min_row),
            region_width,
            region_height,
            edgecolor="red",
            linewidth=2,
            fill=False
        )

        ax1.add_patch(rect)

        break

plt.title("Placa detectada")
plt.axis("off")
plt.show()

if plate_image is None:
    print("No se detectó ninguna placa.")
else:
    print("Placa detectada correctamente.")