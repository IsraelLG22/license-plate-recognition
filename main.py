import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from skimage.measure import label, regionprops
from skimage.transform import resize
import joblib
import position  

# --- 1. CARGAR EL MODELO ---
current_dir = os.path.dirname(os.path.realpath(__file__))
model_path = os.path.join(current_dir, 'models', 'svc', 'svc.pkl')

if not os.path.exists(model_path):
    raise Exception(f"No se encontró el modelo en {model_path}. ¡Entrena el modelo primero!")

print("Detectando placa...")
model = joblib.load(model_path)

# --- 2. OBTENER LA PLACA ---
plate = position.plate_image
if plate is None:
    raise Exception("No se encontró ninguna placa. Ejecuta primero position.py")

# --- 3. SEGMENTACIÓN DE CARACTERES ---
plate_inverted = plate == 0 
label_image = label(plate_inverted)

fig, ax = plt.subplots(figsize=(10, 4))
ax.imshow(plate, cmap="gray")

characters = []
plate_height, plate_width = plate.shape

for region in regionprops(label_image):
    if region.area < 30:
        continue
        
    min_row, min_col, max_row, max_col = region.bbox
    height = max_row - min_row
    width = max_col - min_col
    ratio = height / width

    if (height > plate_height * 0.35 and height < plate_height * 0.95 and
        width > plate_width * 0.02 and width < plate_width * 0.20 and ratio > 1.2):
        
        # Recortar el carácter invertido
        character = plate_inverted[min_row:max_row, min_col:max_col]
        characters.append((min_col, character))
        
        # Dibujar rectángulo en la visualización
        rect = patches.Rectangle((min_col, min_row), width, height, edgecolor="red", linewidth=2, fill=False)
        ax.add_patch(rect)

plt.title("Caracteres detectados")
plt.axis("off")
plt.show(block=False) 
plt.pause(2) 

# RECONOCIMIENTO 
# Ordenar caracteres de izquierda a derecha usando su coordenada X (min_col)
characters = sorted(characters, key=lambda x: x[0])
plate_text = ""

for i, (_, char_image) in enumerate(characters):
    resized_char = resize(char_image, (20, 20), anti_aliasing=False)
    
    binary_char = resized_char > 0.5 
    
    flattened_char = binary_char.reshape(-1)
    
    # Realizar la predicción
    prediction = model.predict([flattened_char])[0]
    plate_text += prediction

#  RESULTADO 
print(f"\n=====================================")
print(f" PLACA : {plate_text} ")
print(f"=====================================\n")

plt.show() 