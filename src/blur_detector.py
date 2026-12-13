
import cv2
import numpy as np
BLUR_CUTOFF=400

def calculate_sharpness(image):
    if image is None:
        raise ValueError("Invalid image.")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_variance = laplacian.var()

    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_mean = gradient_magnitude.mean()

    return {
        "laplacian_variance": float(laplacian_variance),
        "sobel_mean": float(sobel_mean)
    }

def detect_blur(image):
    features = calculate_sharpness(image)
    score = features["laplacian_variance"]

    status = "Blurry" if score < BLUR_CUTOFF else "Sharp"

    return {
        "status": status,
        "sharpness_score": score
    }
