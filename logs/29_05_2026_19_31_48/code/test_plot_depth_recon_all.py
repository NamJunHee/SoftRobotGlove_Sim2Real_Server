import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os

# ---- Input paths ----
paths = [
    "./results_30_11_2025_17_58_07_weight_37/intention_data_noisy_trials/5_trials",
    "./results_30_11_2025_17_58_07_weight_37/pringles/24_06_2024_12_24_22",
]

all_feats = []
all_domains = []
all_intentions = []

for path in paths:
    npz_path = os.path.join(path, "tsne_depth_recon_all_features.npz")
    print(f"Loading: {npz_path}")
    data = np.load(npz_path)

    all_feats.append(data["feats"])
    all_domains.append(data["domains"])
    all_intentions.append(data["intentions"])

X = np.concatenate(all_feats, axis=0)
domains = np.concatenate(all_domains, axis=0)
intentions = np.concatenate(all_intentions, axis=0)

print("Total samples:", X.shape[0], " feature dim:", X.shape[1])

save_dir = "./tsne_plots_merged"
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "tsne_depth_all_recon_merged.png")

tsne = TSNE(
    n_components=3,
    perplexity=30,
    learning_rate=200,
    random_state=0,
    init="pca"
)
X_2d = tsne.fit_transform(X)

plt.figure(figsize=(8, 6))

markers = {0: "o", 1: "s", 2: "^"}
colors = {0: "tab:blue", 1: "tab:orange"}  # not used but fine
intent_text = {0: "None", 1: "Grasp", 2: "Release"}

for d in [0, 1]:
    for inten in [0, 1, 2]:
        mask = (domains == d) & (intentions == inten)
        if mask.sum() == 0:
            continue

        label = ("Sim" if d == 0 else "Real") + f" - {intent_text[inten]}"
        plt.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            marker=markers[inten],
            label=label,
            alpha=0.6,
        )

plt.xlim(-80, 80)
plt.ylim(-80, 80)
plt.legend()
plt.title("t-SNE of Depth Reconstruction Output (pooled seq: 16×14×14) — Sim & Real merged")
plt.xlabel("Dim 1")
plt.ylabel("Dim 2")
plt.tight_layout()
plt.savefig(save_path, dpi=300)
plt.close()

print("Done!")
