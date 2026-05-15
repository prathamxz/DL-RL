# Practical 11 — Actor-Critic on Acrobot

## What This Does
Implements the **Actor-Critic** reinforcement learning algorithm using PyTorch on the Acrobot-v1 environment.  
- **Actor network** decides which action to take
- **Critic network** estimates how good the current state is  
The goal is to swing a two-link robot arm to reach a height target.

## Output
- Prints: Total reward every 50 episodes (500 episodes total)
- Rewards start around -500 and improve toward -75 as the agent learns

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_11` folder → **Open in Terminal**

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
python rl_experiment_11_actor_critic.py
```

> **Note:** Training 500 episodes takes 10–20 minutes on CPU.  
> Episode 0 reward of -500 is expected — the agent has not learned yet.  
> By Episode 50+, rewards should improve to around -80 to -100.

---

## Files
| File | Description |
|---|---|
| `rl_experiment_11_actor_critic.py` | Main Python script |

## Libraries Used
`torch`, `numpy`, `gymnasium`
