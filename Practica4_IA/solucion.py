import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Crear una imagen de prueba (Cuadrado blanco en fondo negro)
imagen = np.zeros((300, 300), dtype=np.uint8)
cv2.rectangle(imagen, (50, 50), (250, 250), 255, -1)

# 2. Aplicar Filtro Gaussiano (Suavizado)
suavizada = cv2.GaussianBlur(imagen, (5, 5), 0)

# 3. Detección de Bordes (Canny)
bordes = cv2.Canny(suavizada, 50, 150)

# 4. Detección de Esquinas (Harris)
imagen_color = cv2.cvtColor(imagen, cv2.COLOR_GRAY2RGB)
esquinas = cv2.cornerHarris(np.float32(imagen), 2, 3, 0.04)
imagen_color[esquinas > 0.01 * esquinas.max()] = [255, 0, 0] # Rojo

# 5. Mostrar resultados en pantalla
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(imagen, cmap='gray')
plt.title('Original')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(bordes, cmap='gray')
plt.title('Bordes Detectados')
plt.axis('off')

plt.show()