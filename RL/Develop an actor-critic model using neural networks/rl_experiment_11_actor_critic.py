import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim

GAMMA = 0.99
LR = 0.001

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, action_dim), nn.Softmax(dim=-1)
        )
    def forward(self, x):
        return self.fc(x)

class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.fc(x)

env = gym.make("Acrobot-v1")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

actor = Actor(state_dim, action_dim)
critic = Critic(state_dim)
actor_opt = optim.Adam(actor.parameters(), lr=LR)
critic_opt = optim.Adam(critic.parameters(), lr=LR)

for episode in range(500):
    state = env.reset()
    if isinstance(state, tuple):
        state = state[0]
    total_reward = 0
    
    for _ in range(500):
        state_t = torch.FloatTensor(state)
        probs = actor(state_t)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        
        result = env.step(action.item())
        if len(result) == 5:
            next_state, reward, done, truncated, _ = result
            done = done or truncated
        else:
            next_state, reward, done, _ = result
        
        value = critic(state_t)
        next_value = critic(torch.FloatTensor(next_state))
        
        td_error = reward + GAMMA * next_value * (1 - int(done)) - value
        critic_loss = td_error.pow(2)
        actor_loss = -dist.log_prob(action) * td_error.detach()
        
        actor_opt.zero_grad()
        critic_opt.zero_grad()
        actor_loss.backward()
        critic_loss.backward()
        actor_opt.step()
        critic_opt.step()
        
        state = next_state
        total_reward += reward
        if done:
            break
    
    if episode % 50 == 0:
        print(f"Episode {episode}, Reward: {total_reward}")

env.close()