
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

image_paths = [
    f"data/patches/tissue{i}.jpg"
    for i in range(1, 6)
]

blur_levels = {
    "Sharp": (0, 0),
    "Very Mild": (3, 0.5),
    "Mild": (5, 1),
    "Medium": (7, 1.5),
    "Moderate": (9, 2),
    "Strong": (15, 4)
}

def calculate_metrics(img):
    laplacian = cv2.Laplacian(img, cv2.CV_64F)
    laplacian_variance = laplacian.var()

    sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_mean = gradient_magnitude.mean()

    fft = np.fft.fftshift(np.fft.fft2(img))
    magnitude = np.abs(fft)

    h, w = img.shape
    cy, cx = h // 2, w // 2

    y, x = np.ogrid[:h, :w]
    radius = min(h, w) * 0.15
    high_frequency_mask = (x - cx)**2 + (y - cy)**2 > radius**2

    total_energy = np.sum(magnitude**2)
    high_frequency_energy = np.sum(magnitude[high_frequency_mask]**2)

    high_frequency_ratio = high_frequency_energy / (total_energy + 1e-10)

    return laplacian_variance, sobel_mean, high_frequency_ratio


results = []

for path in image_paths:
    image = cv2.imread(path)

    if image is None:
        raise FileNotFoundError(f"Could not load {path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    for level, (kernel, sigma) in blur_levels.items():

        if level == "Sharp":
            processed = gray
        else:
            processed = cv2.GaussianBlur(
                gray, (kernel, kernel), sigma
            )

        lap, sobel, hf = calculate_metrics(processed)

        results.append({
            "image": Path(path).name,
            "blur_level": level,
            "gaussian_sigma": sigma,
            "laplacian_variance": lap,
            "sobel_mean": sobel,
            "high_frequency_ratio": hf,
            "label": 0 if level == "Sharp" else 1
        })

df = pd.DataFrame(results)

output_path = "experiments/blur_features.csv"
df.to_csv(output_path, index=False)

print("\nFEATURE EXTRACTION COMPLETED")
print("-" * 60)
print(f"Total samples: {len(df)}")
print(f"Sharp samples: {(df['label'] == 0).sum()}")
print(f"Blurred samples: {(df['label'] == 1).sum()}")
print(f"\nSaved to: {output_path}")

print("\nFEATURE DATASET PREVIEW")
print(df.head(10).to_string(index=False))
