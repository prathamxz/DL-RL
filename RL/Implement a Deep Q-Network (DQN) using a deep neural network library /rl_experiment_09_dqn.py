import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque
import matplotlib.pyplot as plt

# Hyperparameters
GAMMA = 0.99
LR = 0.001
BATCH_SIZE = 64
MEMORY_SIZE = 10000
EPSILON = 1.0
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.01
TARGET_UPDATE = 10

class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_size, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, action_size)
        )
    def forward(self, x):
        return self.fc(x)

env = gym.make("CartPole-v1")
state_size = env.observation_space.shape[0]
action_size = env.action_space.n

policy_net = DQN(state_size, action_size)
target_net = DQN(state_size, action_size)
target_net.load_state_dict(policy_net.state_dict())
optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = deque(maxlen=MEMORY_SIZE)

def select_action(state, epsilon):
    if random.random() < epsilon:
        return random.randrange(action_size)
    with torch.no_grad():
        state = torch.FloatTensor(state).unsqueeze(0)
        return policy_net(state).argmax().item()

def optimize():
    if len(memory) < BATCH_SIZE:
        return
    batch = random.sample(memory, BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)
    
    states = torch.FloatTensor(states)
    actions = torch.LongTensor(actions).unsqueeze(1)
    rewards = torch.FloatTensor(rewards)
    next_states = torch.FloatTensor(next_states)
    dones = torch.FloatTensor(dones)
    
    q_values = policy_net(states).gather(1, actions).squeeze()
    next_q = target_net(next_states).max(1)[0]
    target = rewards + GAMMA * next_q * (1 - dones)
    
    loss = nn.MSELoss()(q_values, target.detach())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

rewards_list = []
epsilon = EPSILON
for episode in range(300):
    state = env.reset()
    if isinstance(state, tuple):
        state = state[0]
    total_reward = 0
    
    for t in range(500):
        action = select_action(state, epsilon)
        result = env.step(action)
        if len(result) == 5:
            next_state, reward, done, truncated, _ = result
            done = done or truncated
        else:
            next_state, reward, done, _ = result
        
        memory.append((state, action, reward, next_state, float(done)))
        state = next_state
        total_reward += reward
        optimize()
        if done:
            break
    
    if epsilon > EPSILON_MIN:
        epsilon *= EPSILON_DECAY
    if episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())
    
    rewards_list.append(total_reward)
    if episode % 50 == 0:
        print(f"Episode {episode}, Reward: {total_reward}, Eps: {epsilon:.3f}")

env.close()
plt.plot(rewards_list)
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('DQN Training on CartPole')
plt.savefig('output_plot.png')
plt.show()

