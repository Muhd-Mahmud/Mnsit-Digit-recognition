# 🔢 MNIST Digit Recognition

A machine learning pipeline that preprocesses handwritten digit images and trains multiple classification models to recognize digits from **0 to 9** with up to **98.33% accuracy**.

---

## 📌 Project Overview

This project tackles the classic computer vision problem of handwritten digit classification. Using a structured ML pipeline, it compares three different algorithms — Random Forest, Support Vector Machine, and a Multilayer Perceptron Neural Network — to identify the best-performing model and provide a full evaluation with visualizations.

---

## 🗂️ Project Structure

```
mnist-digit-recognition/
│
├── mnist_recognition.py          # Main pipeline script
├── mnist_digit_recognition.png   # Output visualization
└── README.md
```

---

## ⚙️ Pipeline Steps

### 1. Data Loading
- Uses the **sklearn digits dataset** — 1,797 samples of 8×8 grayscale handwritten digit images
- 10 classes representing digits **0 through 9**
- Each image is represented as a flat array of **64 pixel features**

### 2. Preprocessing
- **Train/Test Split** — 80% training, 20% testing with stratification for balanced class distribution
- **Pixel Normalization** — pixel values scaled to the `[0, 1]` range
- **StandardScaler** — applied for models sensitive to feature magnitude (SVM, MLP)

### 3. Model Training
Three models are trained and benchmarked:

| Model | Description |
|---|---|
| **Random Forest** | 200 decision trees with majority voting |
| **SVM (RBF Kernel)** | Support Vector Machine with radial basis function kernel (C=10, γ=0.01) |
| **MLP Neural Network** | Two-layer network with 256 and 128 hidden units, early stopping enabled |

### 4. Evaluation
- Accuracy score on the held-out test set
- Full **classification report** (precision, recall, F1-score per class)
- **Confusion matrix** to identify common misclassifications
- **Per-class accuracy** breakdown for all 10 digits

### 5. Visualization
A comprehensive dashboard is generated including:
- Sample training images for each digit class
- Model accuracy comparison bar chart
- Confusion matrix heatmap
- Per-class accuracy bar chart
- Misclassified examples with true vs. predicted labels

---

## 📊 Results

| Model | Accuracy |
|---|---|
| Random Forest | 96.39% |
| MLP Neural Network | 96.39% |
| **SVM (RBF Kernel)** ✅ | **98.33%** |

The **SVM with RBF kernel** achieved the best performance — only **6 misclassifications out of 360** test samples. Digits 0, 2, 3, and 5 reached **100% accuracy**, with digits 8 and 9 being the most challenging due to their visual similarity.

---

## 🛠️ Tech Stack

- **Python 3**
- **scikit-learn** — ML models, preprocessing, evaluation metrics
- **NumPy** — numerical operations
- **Matplotlib** — visualizations

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install scikit-learn numpy matplotlib
```

### Run the Pipeline

```bash
python mnist_recognition.py
```

The script will train all three models, print evaluation results to the console, and save the visualization as `mnist_digit_recognition.png`.

---

## 📈 Sample Output

```
============================================================
       MNIST Digit Recognition Pipeline
============================================================

[1/5] Loading MNIST-style dataset...
      Total samples : 1797
      Image shape   : 8 x 8 pixels (64 features)
      Classes       : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

[2/5] Preprocessing...
      Training samples : 1437
      Testing  samples : 360

[3/5] Training models...
  Random Forest           Accuracy: 96.39%
  SVM (RBF kernel)        Accuracy: 98.33%  ✓ Best
  MLP Neural Network      Accuracy: 96.39%

[4/5] Detailed evaluation — SVM (RBF kernel)
...
```

---

## 🔭 Future Improvements

- Upgrade to the **full MNIST dataset** (70,000 samples at 28×28 resolution) via `tensorflow.keras.datasets` or `torchvision`
- Implement a **Convolutional Neural Network (CNN)** for higher accuracy (99%+)
- Add **hyperparameter tuning** with GridSearchCV or Optuna
- Export the trained model using **joblib** for deployment
- Build a simple **web demo** using Streamlit or Gradio where users can draw a digit and get a live prediction

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙋 Author

Built as part of a machine learning practice project exploring image classification fundamentals.
