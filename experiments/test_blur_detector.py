
import cv2
from src.blur_detector import calculate_sharpness

for i in range(1, 6):
    path = f"data/patches/tissue{i}.jpg"
    image = cv2.imread(path)

    features = calculate_sharpness(image)

    print(f"\nTissue {i}")
    print(f"Laplacian variance: {features['laplacian_variance']:.2f}")
    print(f"Sobel mean: {features['sobel_mean']:.2f}")
