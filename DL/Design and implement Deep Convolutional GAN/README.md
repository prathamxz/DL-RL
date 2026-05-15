# Practical 5 — DCGAN for Fashion Image Generation

## What This Does
Builds a **Deep Convolutional GAN (DCGAN)** to generate fake Fashion MNIST images from random noise.  
A Generator creates images, a Discriminator tries to detect fakes — they train against each other.

## Output
- Prints: Epoch progress (50 epochs total)
- Saves: `generated_epoch_10.png`, `generated_epoch_20.png`, `generated_epoch_30.png`, `generated_epoch_40.png`, `generated_epoch_50.png`  
  Each file shows a 4×4 grid of 16 AI-generated fashion images at that training stage.

---

## Setup & Run (Windows)

> **Requirement:** Python 3.10, 3.11, or 3.12 — [Download here](https://www.python.org/downloads/)  
> Make sure to check **"Add Python to PATH"** during installation.

### Step 1 — Open Command Prompt in this folder
Right-click inside the `practical_5` folder → **Open in Terminal**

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
pip install tensorflow matplotlib numpy
```

### Step 5 — Run the script
```cmd
python dl_assignment_05_dcgan.py
```

> **Note:** First run downloads Fashion MNIST (~30 MB). Internet required.  
> Training 50 epochs takes **30–60 minutes on CPU**. Be patient — images improve over time.

---

## Files
| File | Description |
|---|---|
| `dl_assignment_05_dcgan.py` | Main Python script |
| `generated_epoch_10.png` | GAN output at epoch 10 (generated after run) |
| `generated_epoch_20.png` | GAN output at epoch 20 |
| `generated_epoch_30.png` | GAN output at epoch 30 |
| `generated_epoch_40.png` | GAN output at epoch 40 |
| `generated_epoch_50.png` | GAN output at epoch 50 |

## Libraries Used
`tensorflow`, `matplotlib`, `numpy`
