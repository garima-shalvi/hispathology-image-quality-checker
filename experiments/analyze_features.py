
import pandas as pd

df = pd.read_csv("experiments/blur_features.csv")

features = [
    "laplacian_variance",
    "sobel_mean",
    "high_frequency_ratio"
]

print("\nFEATURE DISTRIBUTION ANALYSIS")
print("=" * 75)

for feature in features:
    print(f"\n{feature.upper()}")
    print("-" * 60)

    sharp = df[df["label"] == 0][feature]
    blurred = df[df["label"] == 1][feature]

    print(f"Sharp samples   : min={sharp.min():.6f}, max={sharp.max():.6f}, mean={sharp.mean():.6f}")
    print(f"Blurred samples : min={blurred.min():.6f}, max={blurred.max():.6f}, mean={blurred.mean():.6f}")

    overlap = max(0, min(sharp.max(), blurred.max()) - max(sharp.min(), blurred.min()))

    if overlap > 0:
        print("Range overlap   : YES")
    else:
        print("Range overlap   : NO")

print("\n" + "=" * 75)

print("\nFEATURE CORRELATION")
print("=" * 75)

print(
    df[["laplacian_variance", "sobel_mean", "high_frequency_ratio"]]
    .corr()
    .round(3)
)
