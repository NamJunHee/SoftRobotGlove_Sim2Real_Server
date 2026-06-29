import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os

# ---- Input path ----
path = "./results_30_11_2025_17_58_07_weight_37/pringles/24_06_2024_12_24_22"
data = np.load(os.path.join(path, "tsne_depth_recon_features.npz"))

X = data["feats"]        # [N, D]
domains = data["domains"]    # 0 = Sim, 1 = Real
intentions = data["intentions"]  # 0/1/2

# ---- Create output folder if needed ----
save_dir = os.path.join(path, "tsne_plots")
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "tsne_depth_recon.png")

print(f"Saving t-SNE plot to {save_path}")

# ---- Run t-SNE ----
tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate=200,
    random_state=0,
    init="pca"
)
X_2d = tsne.fit_transform(X)

# ---- Plot ----
plt.figure(figsize=(8, 6))

markers = {0: "o", 1: "s", 2: "^"}  # None, Grasp, Release
colors = {0: "tab:blue", 1: "tab:orange"}  # Sim, Real

for d in [0, 1]:
    for inten in [0, 1, 2]:
        mask = (domains == d) & (intentions == inten)
        if mask.sum() == 0:
            continue
        label = ("Sim" if d == 0 else "Real") + f" - {inten}"
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
                    marker=markers[inten],
                    label=label,
                    alpha=0.6)

plt.legend()
plt.title("t-SNE of Depth Reconstruction Output (pooled seq: 16x14x14)")
plt.xlabel("Dim 1")
plt.ylabel("Dim 2")
plt.tight_layout()

# ---- Save instead of show ----
plt.savefig(save_path, dpi=300)
plt.close()

print("Done!")
