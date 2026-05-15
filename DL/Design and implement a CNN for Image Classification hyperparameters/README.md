# Practical 4 — CNN with Hyperparameter Tuning on MNIST

## What This Does
Trains a CNN on MNIST with tuned hyperparameters — including data augmentation, dropout, and a custom learning rate.  
Compares training vs validation accuracy across 20 epochs.

## Output
- Prints: Test Accuracy
- Saves: `output_plot.png` — Training vs Validation Accuracy chart

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_4` folder → **Open in Terminal**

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
pip install tensorflow scikit-learn matplotlib numpy
```

### Step 5 — Run the script
```cmd
python dl_assignment_04_cnn_hyperparams.py
```

> **Note:** First run will download MNIST (~11 MB). Internet required.  
> Training runs for 20 epochs — takes 10–20 minutes on CPU.

---

## Files
| File | Description |
|---|---|
| `dl_assignment_04_cnn_hyperparams.py` | Main Python script |
| `output_plot.png` | Generated after running the script |

## Libraries Used
`tensorflow`, `scikit-learn`, `matplotlib`, `numpy`
