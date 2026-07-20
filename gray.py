from skimage.io import imread
from skimage.filters import threshold_otsu
import matplotlib.pyplot as plt

car_image = imread('LicensePlate.jpg', as_gray=True)

gray_image = car_image*255
fig, (ax1, ax2) = plt.subplots(1, 2)
ax1.imshow(gray_image, cmap='gray')
thresh = threshold_otsu(gray_image)
binary_image = gray_image > thresh
ax2.imshow(binary_image, cmap='gray')
