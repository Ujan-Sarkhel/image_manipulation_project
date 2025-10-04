import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

base_dir = os.path.dirname(os.path.dirname(__file__))   
output_dir = os.path.join(base_dir, "output_images")

os.makedirs(output_dir, exist_ok=True)

image_path = "image_manipulation_project/scripts/example.jpg"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Could not load {image_path}. Check if it's in the same folder as this script.")

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

plt.imshow(gray_image, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")
plt.show()

cropped_image = image[100:300, 200:400]

src=cv2.imread(image_path)
rotated = cv2.rotate(src, cv2.ROTATE_90_CLOCKWISE)
cv2.imshow("45 deg clockwise rotated", rotated)
cv2.waitKey(0)
cv2.destroyAllWindows

brightness_matrix = np.ones(image.shape, dtype="uint8") * 50
bright_image = cv2.add(image, brightness_matrix)

cv2.imwrite(os.path.join(output_dir, "gray_image.jpg"), gray_image)
cv2.imwrite(os.path.join(output_dir, "cropped_image.jpg"), cropped_image)
cv2.imwrite(os.path.join(output_dir, "rotated_image.jpg"), rotated)
cv2.imwrite(os.path.join(output_dir, "bright_image.jpg"), bright_image)

print("✅ All images processed and saved in 'output_images' folder!")
