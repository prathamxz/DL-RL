# Practical 3 — LSTM for IMDB Sentiment Analysis

## What This Does
Builds an LSTM (Long Short-Term Memory) neural network to classify movie reviews as **Positive** or **Negative** using the IMDB dataset.  
Trains for 5 epochs and prints final accuracy.

## Output
- Prints: Training and validation accuracy per epoch
- Prints: Final Test Score and Test Accuracy

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_3` folder → **Open in Terminal**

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
pip install tensorflow numpy
```

### Step 5 — Run the script
```cmd
python dl_assignment_03_lstm_imdb.py
```

> **Note:** First run will automatically download the IMDB dataset (~17 MB). Internet required.  
> Training takes 5–15 minutes depending on your CPU.

---

## Files
| File | Description |
|---|---|
| `dl_assignment_03_lstm_imdb.py` | Main Python script |

## Libraries Used
`tensorflow`, `numpy`
