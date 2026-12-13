import cv2
from pathlib import Path
from src.blur_detector import calculate_sharpness

sharp_scores = []   # scores of the original (sharp) patches
blur_scores = []    # scores of the blurred copies

for path in sorted(Path("data/patches").glob("*.jpg")):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    sharp_scores.append(calculate_sharpness(gray)["laplacian_variance"])
    for sigma in [1.0, 2.0, 4.0]:
        blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
        blur_scores.append(calculate_sharpness(blurred)["laplacian_variance"])

print(f"Lowest sharp score   : {min(sharp_scores):.0f}")
print(f"Highest blurred score: {max(blur_scores):.0f}\n")

print("Cutoff | sharp correct | blurred caught")
for cutoff in [200, 300, 400, 500, 600]:
    sharp_ok = sum(s >= cutoff for s in sharp_scores)
    blur_ok = sum(s < cutoff for s in blur_scores)
    print(f"{cutoff:>6} | {sharp_ok:>3} of {len(sharp_scores)} | {blur_ok:>3} of {len(blur_scores)}")