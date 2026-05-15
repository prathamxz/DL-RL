# Practical 7 — TensorFlow Basics + OpenAI Gym Introduction

## What This Does
A 4-part practical covering:
- **Part A:** Basic TensorFlow operations (add, multiply, matrix multiply)
- **Part B:** Simple Neural Network to learn XOR logic
- **Part C:** Introduction to OpenAI Gym — CartPole environment, random actions
- **Part D:** Simple RL agent loop — runs 5 episodes with random actions and prints total reward

## Output
- Prints: TensorFlow matrix operation results
- Prints: XOR predictions from the neural network
- Prints: CartPole step-by-step actions and rewards
- Prints: Total reward for each of 5 episodes

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_7` folder → **Open in Terminal**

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
pip install tensorflow numpy gymnasium
```

### Step 5 — Run the script
```cmd
python rl_experiment_07_tf_gym_basics.py
```

---

## Files
| File | Description |
|---|---|
| `rl_experiment_07_tf_gym_basics.py` | Main Python script |

## Libraries Used
`tensorflow`, `numpy`, `gymnasium`
