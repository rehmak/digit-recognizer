"""
Train a small neural network to recognise handwritten digits, then export it
so it can run directly in the browser (no server needed).

Dataset: UCI "Optical Recognition of Handwritten Digits" (1,797 images,
8x8 pixels, values 0-16), shipped with scikit-learn.

Run:  python train.py
Writes web/model.json (weights for the browser) and charts/metrics to outputs/.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

SEED = 42
digits = load_digits()
X, y = digits.data / 16.0, digits.target          # scale pixels to 0..1

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED)


def shift(images, dx, dy):
    """Move every 8x8 image by (dx, dy) pixels, filling the gap with zeros."""
    imgs = images.reshape(-1, 8, 8)
    out = np.zeros_like(imgs)
    xs, xd = (slice(0, 8 - dx), slice(dx, 8)) if dx >= 0 else (slice(-dx, 8), slice(0, 8 + dx))
    ys, yd = (slice(0, 8 - dy), slice(dy, 8)) if dy >= 0 else (slice(-dy, 8), slice(0, 8 + dy))
    out[:, yd, xd] = imgs[:, ys, xs]
    return out.reshape(-1, 64)


# Data augmentation: people never draw perfectly centred, so we also train on
# copies of each image shifted by one pixel in each direction.
aug_X, aug_y = [X_train], [y_train]
for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
    aug_X.append(shift(X_train, dx, dy))
    aug_y.append(y_train)
X_aug, y_aug = np.vstack(aug_X), np.concatenate(aug_y)

# Baseline: a linear model, to show what the hidden layer adds
baseline = LogisticRegression(max_iter=2000).fit(X_train, y_train)
base_acc = accuracy_score(y_test, baseline.predict(X_test))

# The neural network: 64 inputs -> 128 hidden neurons (ReLU) -> 10 outputs (softmax)
mlp = MLPClassifier(hidden_layer_sizes=(128,), activation="relu", alpha=1e-2,
                    max_iter=600, random_state=SEED)
mlp.fit(X_aug, y_aug)
pred = mlp.predict(X_test)
acc = accuracy_score(y_test, pred)

# Robustness check: how does each model cope when test digits are shifted?
X_test_shift = shift(X_test, 1, 1)
rob_base = accuracy_score(y_test, baseline.predict(X_test_shift))
rob_mlp = accuracy_score(y_test, mlp.predict(X_test_shift))

print(f"Training images: {len(X_train)} (x5 with augmentation = {len(X_aug)}) | Test images: {len(X_test)}")
print(f"Logistic regression baseline accuracy: {base_acc:.2%}")
print(f"Neural network accuracy:               {acc:.2%}")
print(f"On test digits shifted by 1 pixel: baseline {rob_base:.2%}, neural network {rob_mlp:.2%}")
print("\nPer-digit results (neural network):")
print(classification_report(y_test, pred, digits=3))

# Export weights so JavaScript can run the exact same network
model = {
    "layers": [
        {"W": mlp.coefs_[0].round(5).tolist(), "b": mlp.intercepts_[0].round(5).tolist(), "activation": "relu"},
        {"W": mlp.coefs_[1].round(5).tolist(), "b": mlp.intercepts_[1].round(5).tolist(), "activation": "softmax"},
    ],
    "input": "8x8 image, row by row, values 0..1",
    "test_accuracy": round(acc, 4),
}
json.dump(model, open("web/model.json", "w"), separators=(",", ":"))

json.dump({"baseline_accuracy": base_acc, "mlp_accuracy": acc,
           "shifted_baseline": rob_base, "shifted_mlp": rob_mlp,
           "train": len(X_train), "test": len(X_test)},
          open("outputs/metrics.json", "w"), indent=2)

# Charts
cm = confusion_matrix(y_test, pred)
fig, ax = plt.subplots(figsize=(6, 5.2))
ax.imshow(cm, cmap="Blues")
for i in range(10):
    for j in range(10):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#0b1f4b", fontsize=10)
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xlabel("Predicted digit"); ax.set_ylabel("True digit")
ax.set_title(f"Confusion matrix: {acc:.1%} accuracy on {len(y_test)} test digits")
fig.tight_layout(); fig.savefig("outputs/confusion_matrix.png", dpi=130); plt.close(fig)

wrong = np.where(pred != y_test)[0][:8]
fig, axes = plt.subplots(1, len(wrong), figsize=(1.4 * len(wrong), 2))
for ax, i in zip(np.atleast_1d(axes), wrong):
    ax.imshow(X_test[i].reshape(8, 8), cmap="gray_r"); ax.axis("off")
    ax.set_title(f"true {y_test[i]}\nsaid {pred[i]}", fontsize=9)
fig.suptitle("Some digits the network got wrong", fontsize=10)
fig.tight_layout(); fig.savefig("outputs/mistakes.png", dpi=130); plt.close(fig)
print("Saved web/model.json and outputs/")
