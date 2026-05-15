# Practical 9 — Deep Q-Network (DQN) on CartPole

## What This Does
Implements a **Deep Q-Network (DQN)** using PyTorch to solve the CartPole-v1 environment.  
The agent learns to balance a pole on a cart by choosing left/right actions.  
Uses experience replay and a separate target network for stable training.

## Output
- Prints: Episode reward and epsilon every 50 episodes (300 total)
- Saves: `output_plot.png` — graph of total reward over all episodes

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_9` folder → **Open in Terminal**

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
pip install torch numpy gymnasium matplotlib
```

### Step 5 — Run the script
```cmd
python rl_experiment_09_dqn.py
```

> **Note:** Training 300 episodes takes 5–15 minutes on CPU.  
> You will see rewards increasing as the agent learns to balance the pole.

---

## Files
| File | Description |
|---|---|
| `rl_experiment_09_dqn.py` | Main Python script |
| `output_plot.png` | Reward graph (generated after run) |

## Libraries Used
`torch`, `numpy`, `gymnasium`, `matplotlib`
