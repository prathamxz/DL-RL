# ==========================
# Part A: Basic TensorFlow Ops
# ==========================
import tensorflow as tf

a = tf.constant([[1, 2], [3, 4]])
b = tf.constant([[5, 6], [7, 8]])

print("Addition:\n", tf.add(a, b))
print("Element-wise Mul:\n", tf.multiply(a, b))
print("Matrix Mul:\n", tf.matmul(a, b))

# ==========================
# Part B: Simple NN (XOR)
# ==========================
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype="float32")
y = np.array([[0],[1],[1],[0]], dtype="float32")

model = Sequential([
    Dense(8, input_dim=2, activation='relu'),
    Dense(1, activation='sigmoid')
])
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X, y, epochs=1000, verbose=0)
print("\nXOR Predictions:")
print(model.predict(X, verbose=0))

# ==========================
# Part C: OpenAI Gym Basics
# ==========================
import gymnasium as gym

env = gym.make('CartPole-v1')
state, info = env.reset(seed=42)
print("\nInitial State:", state)

for step in range(10):
    action = env.action_space.sample()
    result = env.step(action)
    if len(result) == 5:
        next_state, reward, done, truncated, info = result
        done = done or truncated
    else:
        next_state, reward, done, info = result
    print(f"Step {step+1}: Action={action}, Reward={reward}, Done={done}")
    if done:
        break
env.close()

# ==========================
# Part D: Simple RL Agent Loop
# ==========================
env = gym.make('CartPole-v1')
episodes = 5
for ep in range(episodes):
    state = env.reset()
    if isinstance(state, tuple):
        state = state[0]
    total_reward = 0
    done = False
    while not done:
        action = env.action_space.sample()
        result = env.step(action)
        if len(result) == 5:
            state, reward, done, truncated, _ = result
            done = done or truncated
        else:
            state, reward, done, _ = result
        total_reward += reward
    print(f"Episode {ep+1}: Total Reward = {total_reward}")
env.close()