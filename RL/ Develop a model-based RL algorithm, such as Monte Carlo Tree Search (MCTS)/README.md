# Practical 8 — Monte Carlo Tree Search (MCTS)

## What This Does
Implements **Monte Carlo Tree Search (MCTS)** on a simple custom grid environment.  
The agent starts at position 0 and must reach position 10 using two actions:
- Action 0: move +1 step
- Action 1: move +2 steps

MCTS runs 1000 simulations to figure out the best first action.

## Output
- Prints: `MCTS selected best action: 1 (0=small step, 1=big step)`

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_8` folder → **Open in Terminal**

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
pip install numpy
```

### Step 5 — Run the script
```cmd
python rl_experiment_08_mcts.py
```

> **Note:** No internet required. Runs in seconds.

---

## Files
| File | Description |
|---|---|
| `rl_experiment_08_mcts.py` | Main Python script |

## Libraries Used
`numpy` (built-in: `math`, `random`)
