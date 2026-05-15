# Practical 10 — REINFORCE Policy Gradient on Pendulum

## What This Does
Implements the **REINFORCE** algorithm (a policy gradient method) using PyTorch on the Pendulum-v1 environment.  
The agent controls a pendulum and learns to swing it upright using continuous actions.

## Output
- Prints: Total reward every 50 episodes (500 episodes total)
- Rewards are **negative** — this is normal for Pendulum-v1 (closer to 0 = better performance)

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_10` folder → **Open in Terminal**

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
pip install torch numpy gymnasium
```

### Step 5 — Run the script
```cmd
python rl_experiment_10_reinforce.py
```

> **Note:** Training 500 episodes takes 10–20 minutes on CPU.  
> Negative rewards like `-1200` are expected — higher (closer to 0) is better.

---

## Files
| File | Description |
|---|---|
| `rl_experiment_10_reinforce.py` | Main Python script |

## Libraries Used
`torch`, `numpy`, `gymnasium`
