# Practical 6 — RNN Sentiment Analysis on IMDB

## What This Does
Builds an **RNN with LSTM** layers to perform sentiment analysis — classifying IMDB movie reviews as Positive or Negative.  
Similar to Practical 3 but structured as an RNN experiment focusing on the recurrent architecture.

## Output
- Prints: Training and validation accuracy per epoch
- Prints: Final Test Score and Test Accuracy

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_6` folder → **Open in Terminal**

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
python dl_assignment_06_rnn_sentiment.py
```

> **Note:** First run will automatically download the IMDB dataset (~17 MB). Internet required.  
> Training takes 5–15 minutes depending on your CPU.

---

## Files
| File | Description |
|---|---|
| `dl_assignment_06_rnn_sentiment.py` | Main Python script |

## Libraries Used
`tensorflow`, `numpy`
