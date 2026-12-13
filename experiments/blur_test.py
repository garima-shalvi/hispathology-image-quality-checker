import cv2
from pathlib import Path
from src.blur_detector import calculate_sharpness

CUTOFF = 400   # score below this = we call it blurry

sharp_ok = 0       # sharp patches correctly called sharp
sharp_total = 0
blur_caught = 0    # blurred patches correctly called blurry
blur_total = 0

for path in sorted(Path("data/patches").glob("*.jpg")):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    # 1) the original patch should be called SHARP
    score = calculate_sharpness(gray)["laplacian_variance"]
    sharp_total += 1
    if score >= CUTOFF:
        sharp_ok += 1
    else:
        print(f"{path.name}: original wrongly called blurry (score {score:.0f})")

    # 2) blurred copies should be called BLURRY
    for sigma in [1.0, 2.0, 4.0]:
        blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
        score = calculate_sharpness(blurred)["laplacian_variance"]
        blur_total += 1
        if score < CUTOFF:
            blur_caught += 1
        else:
            print(f"{path.name}: sigma {sigma} blur missed (score {score:.0f})")

print(f"\nSharp patches correct : {sharp_ok} of {sharp_total}")
print(f"Blurred patches caught: {blur_caught} of {blur_total}")