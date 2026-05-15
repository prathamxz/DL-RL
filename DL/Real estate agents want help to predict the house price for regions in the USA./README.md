# Practical 1 — Linear Regression for House Price Prediction

## What This Does
Trains a Linear Regression model to predict house prices using the USA Housing dataset.  
Shows how to load data, train a model, evaluate it, and plot Actual vs Predicted prices.

## Output
- Prints: Mean Squared Error, R-squared score, Intercept, Coefficients
- Saves: `output_plot.png` — scatter plot of Actual vs Predicted prices

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_1` folder → **Open in Terminal**  
(or open Command Prompt and navigate here)

### Step 2 — Create a virtual environment
```cmd
python -m venv venv
```

### Step 3 — Activate the virtual environment
```cmd
venv\Scripts\activate
```
You should see `(venv)` appear at the start of the line.

### Step 4 — Install dependencies
```cmd
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Step 5 — Run the script
```cmd
python dl_assignment_01_linear_regression.py
```

---

## Files
| File | Description |
|---|---|
| `dl_assignment_01_linear_regression.py` | Main Python script |
| `USA_Housing.csv` | Dataset (already included) |
| `output_plot.png` | Generated after running the script |

## Libraries Used
`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
