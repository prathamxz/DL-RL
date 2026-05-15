# Practical 2 — CNN for MNIST Digit Classification

## What This Does
Builds a Convolutional Neural Network (CNN) to classify handwritten digits (0–9) from the MNIST dataset.  
Trains for 12 epochs and shows a Confusion Matrix of predictions.

## Output
- Prints: Test Accuracy
- Prints: Full Classification Report (precision, recall, F1 for each digit)
- Saves: `output_plot.png` — Confusion Matrix heatmap

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_2` folder → **Open in Terminal**

### Step 2 — Create a virtual environment
```cmd
python -m venv venv
```

### Step 3 — Activate the virtual environment
```cmd
venv\Scripts\activate
```

### Step 4 — Install dependencies
```cmd
pip install tensorflow scikit-learn matplotlib seaborn numpy
```

### Step 5 — Run the script
```cmd
python dl_assignment_02_cnn_mnist.py
```

> **Note:** First run will automatically download the MNIST dataset (~11 MB). Internet required.  
> Training takes 5–15 minutes depending on your CPU.

---

## Files
| File | Description |
|---|---|
| `dl_assignment_02_cnn_mnist.py` | Main Python script |
| `output_plot.png` | Generated after running the script |

## Libraries Used
`tensorflow`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
