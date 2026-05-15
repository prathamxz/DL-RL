import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

GAMMA = 0.99
LR = 0.001

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU()
        )
        self.mean = nn.Linear(64, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
    
    def forward(self, x):
        x = self.fc(x)
        mean = self.mean(x)
        std = self.log_std.exp()
        return mean, std

env = gym.make('Pendulum-v1')
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

policy = PolicyNetwork(state_dim, action_dim)
optimizer = optim.Adam(policy.parameters(), lr=LR)

for episode in range(500):
    state = env.reset()
    if isinstance(state, tuple):
        state = state[0]
    log_probs = []
    rewards = []
    
    for _ in range(200):
        state_t = torch.FloatTensor(state)
        mean, std = policy(state_t)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum()
        
        result = env.step(action.detach().numpy())
        if len(result) == 5:
            next_state, reward, done, truncated, _ = result
            done = done or truncated
        else:
            next_state, reward, done, _ = result
        
        log_probs.append(log_prob)
        rewards.append(reward)
        state = next_state
        if done:
            break
    
    # Compute discounted returns
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + GAMMA * G
        returns.insert(0, G)
    returns = torch.tensor(returns)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    
    loss = 0
    for log_prob, ret in zip(log_probs, returns):
        loss += -log_prob * ret
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if episode % 50 == 0:
        print(f"Episode {episode}, Total Reward: {sum(rewards):.2f}")

env.close()