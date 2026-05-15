import math
import random
import numpy as np

# Toy deterministic environment for demonstration
class SimpleGridEnv:
    def __init__(self):
        self.state = 0
    def reset(self):
        self.state = 0
        return self.state
    def step(self, action):
        # 0 = +1, 1 = +2
        self.state += (1 if action == 0 else 2)
        reward = 10 if self.state >= 10 else -1
        done = self.state >= 10
        return self.state, reward, done, {}
    def clone(self):
        new = SimpleGridEnv()
        new.state = self.state
        return new

class MCTSNode:
    def __init__(self, state, parent=None, action=None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children = []
        self.visits = 0
        self.value = 0.0
        self.untried_actions = [0, 1]
    
    def is_fully_expanded(self):
        return len(self.untried_actions) == 0
    
    def best_child(self, c_param=1.414):
        choices = [(c.value/c.visits) + c_param*math.sqrt(2*math.log(self.visits)/c.visits) for c in self.children]
        return self.children[np.argmax(choices)]
    
    def expand(self, env, action):
        self.untried_actions.remove(action)
        s, r, d, _ = env.step(action)
        child = MCTSNode(s, parent=self, action=action)
        self.children.append(child)
        return child, r, d

def mcts_search(env, root, simulations=500):
    for _ in range(simulations):
        node = root
        sim_env = env.clone()
        
        # 1. SELECTION
        while node.is_fully_expanded() and node.children:
            node = node.best_child()
            sim_env.step(node.action)
        
        # 2. EXPANSION
        if not node.is_fully_expanded():
            action = random.choice(node.untried_actions)
            child, reward, done = node.expand(sim_env, action)
            node = child
        else:
            reward, done = 0, False
        
        # 3. SIMULATION (Rollout)
        rollout_reward = 0
        if not done:
            for _ in range(10):
                a = random.choice([0, 1])
                _, r, done, _ = sim_env.step(a)
                rollout_reward += r
                if done:
                    break
        
        # 4. BACKPROPAGATION
        back_value = rollout_reward + reward
        while node is not None:
            node.visits += 1
            node.value += back_value
            node = node.parent
    
    return root.best_child(c_param=0).action

# Run MCTS
env = SimpleGridEnv()
state = env.reset()
root = MCTSNode(state)
best_action = mcts_search(env, root, simulations=1000)
print(f"MCTS selected best action: {best_action} (0=small step, 1=big step)")