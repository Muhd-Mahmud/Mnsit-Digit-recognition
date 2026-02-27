"""
MNIST Digit Recognition
=======================
Preprocesses images, trains multiple ML models, evaluates and visualizes results.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
)
import time

print("=" * 60)
print("       MNIST Digit Recognition Pipeline")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. LOAD DATA  (sklearn's built-in 8x8 digits)
# ─────────────────────────────────────────────
print("\n[1/5] Loading MNIST-style dataset...")
digits = load_digits()
X, y = digits.data, digits.target          # (1797, 64), labels 0-9

print(f"      Total samples : {X.shape[0]}")
print(f"      Image shape   : 8 x 8 pixels (64 features)")
print(f"      Classes       : {np.unique(y).tolist()}")

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
print("\n[2/5] Preprocessing...")

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalise pixel values to [0, 1]
X_train_norm = X_train / 16.0
X_test_norm  = X_test  / 16.0

# StandardScaler for models that benefit from it (SVM, MLP)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_norm)
X_test_sc  = scaler.transform(X_test_norm)

print(f"      Training samples : {X_train.shape[0]}")
print(f"      Testing  samples : {X_test.shape[0]}")
print(f"      Pixel range after normalisation: [0, 1]")

# ─────────────────────────────────────────────
# 3. TRAIN MODELS
# ─────────────────────────────────────────────
print("\n[3/5] Training models...\n")

models = {
    "Random Forest"      : (RandomForestClassifier(n_estimators=200, random_state=42), X_train_norm,  X_test_norm),
    "SVM (RBF kernel)"   : (SVC(kernel='rbf', C=10, gamma=0.01, random_state=42),     X_train_sc,    X_test_sc),
    "MLP Neural Network" : (MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300,
                                          random_state=42, early_stopping=True),       X_train_sc,    X_test_sc),
}

results = {}
for name, (model, Xtr, Xte) in models.items():
    t0 = time.time()
    model.fit(Xtr, y_train)
    elapsed = time.time() - t0
    preds   = model.predict(Xte)
    acc     = accuracy_score(y_test, preds)
    results[name] = {"model": model, "preds": preds, "acc": acc,
                     "Xte": Xte, "time": elapsed}
    print(f"  {name:<22}  Accuracy: {acc*100:.2f}%   ({elapsed:.2f}s)")

# Best model
best_name = max(results, key=lambda k: results[k]["acc"])
best      = results[best_name]
print(f"\n  ✓  Best model: {best_name}  ({best['acc']*100:.2f}%)")

# ─────────────────────────────────────────────
# 4. DETAILED EVALUATION (best model)
# ─────────────────────────────────────────────
print(f"\n[4/5] Detailed evaluation — {best_name}")
print("-" * 60)
print(classification_report(y_test, best["preds"],
                             target_names=[str(i) for i in range(10)]))

# ─────────────────────────────────────────────
# 5. VISUALISATION
# ─────────────────────────────────────────────
print("[5/5] Generating visualisation...")

fig = plt.figure(figsize=(20, 18))
fig.patch.set_facecolor('#0f172a')

title_kw  = dict(color='white', fontweight='bold')
label_kw  = dict(color='#94a3b8', fontsize=10)

# ── Title ──────────────────────────────────────────
fig.suptitle("MNIST Digit Recognition", fontsize=22,
             color='white', fontweight='bold', y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig,
                       hspace=0.5, wspace=0.35,
                       top=0.93, bottom=0.04)

# ── Panel A: Sample digits ─────────────────────────
ax_samples = [fig.add_subplot(gs[0, j]) for j in range(3)]
# We'll pack 10 sample images into a 2×5 mini-grid drawn manually
ax_main_sample = fig.add_subplot(gs[0, :])
ax_main_sample.set_facecolor('#1e293b')
ax_main_sample.set_title("Sample Training Images", **title_kw, fontsize=13)
ax_main_sample.axis('off')
# Remove individual sub-axes
for a in ax_samples:
    a.remove()

inner = gridspec.GridSpecFromSubplotSpec(2, 5, subplot_spec=gs[0, :],
                                         hspace=0.1, wspace=0.1)
for digit in range(10):
    idx    = np.where(y_train == digit)[0][0]
    ax_img = fig.add_subplot(inner[digit // 5, digit % 5])
    ax_img.imshow(X_train[idx].reshape(8, 8), cmap='plasma', interpolation='nearest')
    ax_img.set_title(f"Digit {digit}", color='white', fontsize=9)
    ax_img.axis('off')
    ax_img.set_facecolor('#1e293b')

# ── Panel B: Model Accuracy Comparison ────────────
ax_bar = fig.add_subplot(gs[1, 0])
ax_bar.set_facecolor('#1e293b')
names  = list(results.keys())
accs   = [results[n]["acc"] * 100 for n in names]
colors = ['#38bdf8', '#34d399', '#f472b6']
bars   = ax_bar.barh(names, accs, color=colors, height=0.55)
ax_bar.set_xlim(90, 100)
ax_bar.set_xlabel("Accuracy (%)", **label_kw)
ax_bar.set_title("Model Comparison", **title_kw, fontsize=11)
ax_bar.tick_params(colors='#94a3b8')
for spine in ax_bar.spines.values():
    spine.set_edgecolor('#334155')
ax_bar.set_facecolor('#1e293b')
for bar, acc in zip(bars, accs):
    ax_bar.text(acc + 0.05, bar.get_y() + bar.get_height()/2,
                f"{acc:.2f}%", va='center', color='white', fontsize=9)

# ── Panel C: Confusion Matrix ──────────────────────
ax_cm = fig.add_subplot(gs[1, 1:])
ax_cm.set_facecolor('#1e293b')
cm    = confusion_matrix(y_test, best["preds"])
disp  = ConfusionMatrixDisplay(confusion_matrix=cm,
                                display_labels=range(10))
disp.plot(ax=ax_cm, colorbar=False, cmap='Blues')
ax_cm.set_title(f"Confusion Matrix — {best_name}", **title_kw, fontsize=11)
ax_cm.tick_params(colors='#94a3b8')
for spine in ax_cm.spines.values():
    spine.set_edgecolor('#334155')
plt.setp(ax_cm.get_xticklabels(), color='#94a3b8')
plt.setp(ax_cm.get_yticklabels(), color='#94a3b8')
ax_cm.set_xlabel("Predicted Label", color='#94a3b8')
ax_cm.set_ylabel("True Label", color='#94a3b8')

# ── Panel D: Per-class accuracy ────────────────────
ax_cls = fig.add_subplot(gs[2, 0])
ax_cls.set_facecolor('#1e293b')
per_class = cm.diagonal() / cm.sum(axis=1) * 100
bars2 = ax_cls.bar(range(10), per_class, color='#38bdf8',
                   edgecolor='#0f172a', linewidth=0.5)
ax_cls.set_xticks(range(10))
ax_cls.set_xlabel("Digit", **label_kw)
ax_cls.set_ylabel("Accuracy (%)", **label_kw)
ax_cls.set_title("Per-Class Accuracy", **title_kw, fontsize=11)
ax_cls.set_ylim(85, 101)
ax_cls.tick_params(colors='#94a3b8')
for spine in ax_cls.spines.values():
    spine.set_edgecolor('#334155')
for bar, val in zip(bars2, per_class):
    ax_cls.text(bar.get_x() + bar.get_width()/2, val + 0.2,
                f"{val:.0f}%", ha='center', color='white', fontsize=7)

# ── Panel E: Misclassified examples ───────────────
ax_misc_title = fig.add_subplot(gs[2, 1:])
ax_misc_title.axis('off')
ax_misc_title.set_facecolor('#1e293b')
ax_misc_title.set_title("Misclassified Examples", **title_kw, fontsize=11)

wrong_idx = np.where(best["preds"] != y_test)[0]
n_show    = min(10, len(wrong_idx))
inner2 = gridspec.GridSpecFromSubplotSpec(2, 5, subplot_spec=gs[2, 1:],
                                           hspace=0.4, wspace=0.2)
for i in range(n_show):
    idx    = wrong_idx[i]
    ax_e   = fig.add_subplot(inner2[i // 5, i % 5])
    ax_e.imshow(X_test[idx].reshape(8, 8), cmap='plasma', interpolation='nearest')
    ax_e.set_title(f"T:{y_test[idx]} P:{best['preds'][idx]}",
                   color='#f87171', fontsize=8)
    ax_e.axis('off')
    ax_e.set_facecolor('#1e293b')

out_path = "mnist_digit_recognition.png"
plt.savefig(out_path, dpi=150, bbox_inches='tight',
            facecolor='#0f172a', edgecolor='none')
plt.close()
print(f"      Saved → {out_path}")

# ── Final summary ──────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL RESULTS SUMMARY")
print("=" * 60)
for name in results:
    acc = results[name]["acc"]
    print(f"  {name:<22}  {acc*100:.2f}%")
print(f"\n  Best Model : {best_name}")
print(f"  Accuracy   : {best['acc']*100:.2f}%")
print(f"  Errors     : {(best['preds'] != y_test).sum()} / {len(y_test)}")
print("=" * 60)
