import random
import argparse
from typing import Dict, Tuple
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Bernoulli
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# ============================================================
# Environment
# ============================================================

def quota_feasibility(env, remaining_capacity=None):
    if remaining_capacity is None:
        remaining_capacity = env.capacity - env.accepted
    feas_per_attr = []
    for a, target in env.constraints.items():
        p_hat = env._posterior_prob(a)
        expected_future = remaining_capacity * p_hat
        achievable = env.counts[a] + expected_future
        feas = min(1.0, achievable / (target + 1e-6))
        feas_per_attr.append(feas)
    joint = min(feas_per_attr) if feas_per_attr else 1.0
    return feas_per_attr, joint


class BerghainEnv:
    def __init__(self, capacity: int, constraints: Dict[str, int], freqs: Dict[str, float], device="cpu"):
        self.capacity = capacity
        self.constraints = constraints
        self.freqs = freqs
        self.device = device
        self.reset()

    def reset(self):
        self.accepted = 0
        self.rejected = 0
        self.counts = {a: 0 for a in self.constraints}
        self.seen = 0
        self.seen_counts = {a: 0 for a in self.freqs}
        return self._make_state(None)

    def _sample_guest(self) -> Dict[str, bool]:
        return {a: random.random() < p for a, p in self.freqs.items()}

    def _posterior_prob(self, attr: str) -> float:
        alpha = self.freqs[attr] * 10.0
        beta = (1 - self.freqs[attr]) * 10.0
        return (self.seen_counts[attr] + alpha) / (self.seen + alpha + beta)

    def _make_state(self, guest: Dict[str, bool]):
        L = self.capacity - self.accepted
        global_feats = [L / self.capacity, self.accepted / self.capacity]

        feas_per_attr, joint_feas = quota_feasibility(self, L)
        person_feats = [float(guest[a]) if guest else 0.0 for a in self.constraints]

        # state = global info + guest info + per-attribute feasibility + joint feasibility
        state = global_feats + person_feats + feas_per_attr + [joint_feas]
        return torch.tensor(state, dtype=torch.float32, device=self.device)

    def step(self, action: int, guest: Dict[str, bool]) -> Tuple[torch.Tensor, float, bool, Dict[str, bool]]:
        self.seen += 1
        for a in self.freqs:
            if guest[a]:
                self.seen_counts[a] += 1

        _, joint_before = quota_feasibility(self)

        if action == 1:  # accept
            self.accepted += 1
            for a, v in guest.items():
                if v:
                    self.counts[a] += 1
        else:
            self.rejected += 1

        _, joint_after = quota_feasibility(self)
        reward = joint_after - joint_before

        done = self.accepted >= self.capacity or self.rejected >= 20000
        next_guest, next_state = None, None

        if done:
            success = all(self.counts[a] >= self.constraints[a] for a in self.constraints)
            reward += 500.0 if success else 0.0
        else:
            next_guest = self._sample_guest()
            next_state = self._make_state(next_guest)

        return next_state, reward, done, next_guest


# ============================================================
# Actor-Critic Network
# ============================================================

class ActorCritic(nn.Module):
    def __init__(self, input_dim, hidden=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        x = self.shared(state)
        probs = self.policy_head(x)
        value = self.value_head(x)
        return probs.squeeze(), value.squeeze()


# ============================================================
# Buffer
# ============================================================

class RolloutBuffer:
    def __init__(self):
        self.states, self.actions, self.logps, self.rewards, self.values = [], [], [], [], []

    def store(self, s, a, logp, r, v):
        self.states.append(s)
        self.actions.append(a)
        self.logps.append(logp)
        self.rewards.append(r)
        self.values.append(v)

    def get(self, device):
        return (
            torch.stack(self.states).to(device),
            torch.tensor(self.actions, dtype=torch.float32, device=device),
            torch.tensor(self.logps, dtype=torch.float32, device=device),
            torch.tensor(self.rewards, dtype=torch.float32, device=device),
            torch.tensor(self.values, dtype=torch.float32, device=device),
        )

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.logps.clear()
        self.rewards.clear()
        self.values.clear()


# ============================================================
# PPO Update
# ============================================================

def ppo_update(ac: ActorCritic, optimizer, buffer: RolloutBuffer,
               clip_eps=0.2, epochs=4, batch_size=64,
               gamma=0.99, lam=0.95, entropy_coef=0.01, device="cpu"):

    states, actions, logp_old, rewards, values = buffer.get(device)

    # Compute advantages using GAE
    returns = []
    advs = []
    gae = 0
    next_value = 0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lam * gae
        advs.insert(0, gae)
        next_value = values[t]
        returns.insert(0, gae + values[t])
    advs = torch.tensor(advs, dtype=torch.float32, device=device)
    returns = torch.tensor(returns, dtype=torch.float32, device=device)

    advs = (advs - advs.mean()) / (advs.std() + 1e-8)

    dataset = TensorDataset(states, actions, logp_old, returns, advs)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for _ in range(epochs):
        for s, a, lp_old, ret, adv in loader:
            probs, vals = ac(s)
            dist = Bernoulli(probs)
            logp = dist.log_prob(a)
            entropy = dist.entropy()

            ratio = (logp - lp_old).exp()
            unclipped = ratio * adv
            clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = (ret - vals).pow(2).mean()
            loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


# ============================================================
# Training Loop
# ============================================================

def train(config: dict, pretrained_model_path: str = None, scenario_name: str = None):
    device = config["training"]["device"]
    env_cfg = {**config["env"], "device": device}
    
    dummy_env = BerghainEnv(**env_cfg)
    dummy_state = dummy_env.reset()
    input_dim = dummy_state.shape[0]

    ac = ActorCritic(input_dim, hidden=config["model"]["hidden_size"]).to(device)
    
    # Load pretrained model if provided
    if pretrained_model_path:
        print(f"\nLoading pretrained model from {pretrained_model_path}")
        ac.load_state_dict(torch.load(pretrained_model_path, map_location=device))
        
    optimizer = optim.Adam(ac.parameters(), lr=config["training"]["learning_rate"])
    
    # Track best episode
    best_episode = {
        'ep': 0,
        'fill': 0.0,
        'quota': 0.0,
        'rejected': float('inf'),
        'combined_score': 0.0,
        'is_perfect': False
    }

    pbar = tqdm(range(config["training"]["episodes"]))
    for ep in pbar:
        env = BerghainEnv(**env_cfg)
        buffer = RolloutBuffer()
        guest = env._sample_guest()
        state = env._make_state(guest)
        
        state_dict_before_update = ac.state_dict().copy()
        
        for _ in range(config["training"]["steps_per_ep"]):
            probs, value = ac(state)
            dist = Bernoulli(probs)
            action = dist.sample()
            logp = dist.log_prob(action)

            next_state, reward, done, next_guest = env.step(int(action.item()), guest)

            buffer.store(state.detach(), action.detach(), logp.detach(), reward, value.detach())

            if done:
                break
            state, guest = next_state, next_guest

        ppo_update(ac, optimizer, buffer, 
                  clip_eps=config["ppo"]["clip_eps"],
                  epochs=config["ppo"]["epochs"],
                  batch_size=config["ppo"]["batch_size"],
                  gamma=config["ppo"]["gamma"],
                  lam=config["ppo"]["lambda"],
                  entropy_coef=config["ppo"]["entropy_coef"],
                  device=device)
        buffer.clear()

        fill_ratio = env.accepted / env.capacity
        avg_attr_score = sum(min(env.counts[a], env.constraints[a]) / env.constraints[a]
                             for a in env.constraints) / len(env.constraints)
        
        # Calculate combined score for current episode
        is_perfect = fill_ratio == 1.0 and avg_attr_score == 1.0
        combined_score = fill_ratio + avg_attr_score
        
        # Update best episode if:
        # 1. Current is perfect and best wasn't perfect, OR
        # 2. Both/neither perfect and current has better combined score, OR
        # 3. Both perfect and current has fewer rejections
        if (is_perfect and not best_episode['is_perfect']) or \
           (is_perfect == best_episode['is_perfect'] and combined_score > best_episode['combined_score']) or \
           (is_perfect and best_episode['is_perfect'] and env.rejected < best_episode['rejected']):
            best_episode.update({
                'ep': ep,
                'fill': fill_ratio,
                'quota': avg_attr_score,
                'rejected': env.rejected,
                'combined_score': combined_score,
                'is_perfect': is_perfect
            })
            
            # Only save model when we achieve perfect fill and quota
            if fill_ratio == 1.0 and avg_attr_score == 1.0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                model_name = f"best_model_scenario{scenario_name}attr_ep{ep}_acc{env.accepted}_rej{env.rejected}_{timestamp}.pth"
                torch.save(state_dict_before_update, model_name)
                print(f"\nSaved new perfect model: {model_name}")
        
        # Format current episode
        curr_str = f"ep={ep} fill={fill_ratio:.2%} quota={avg_attr_score:.2%} rej={env.rejected}"
        if is_perfect:
            curr_str = "🌟 " + curr_str
        
        # Format best episode
        best_str = f"[BEST ep={best_episode['ep']} fill={best_episode['fill']:.2%} quota={best_episode['quota']:.2%} rej={best_episode['rejected']}"
        if best_episode['is_perfect']:
            best_str += " 🌟"
        best_str += "]"
        
        # Show both current and best
        pbar.set_description(f"{curr_str} {best_str}")

    return ac


# ------------------------------
# Scenarios
# ------------------------------
scenario0 = {
    "constraints": {"young": 60, "well_dressed": 60},
    "freqs": {"young": 0.3225, "well_dressed": 0.3225},
    "capacity": 100,
    "samples": 200
}
scenario0_1 = {
    "constraints": {"young": 300, "well_dressed": 300},
    "freqs": {"young": 0.3225, "well_dressed": 0.3225},
    "capacity": 500,
    "samples": 2000
}
scenario1 = {
    "constraints": {"young": 600, "well_dressed": 600},
    "freqs": {"young": 0.3225, "well_dressed": 0.3225},
    "capacity": 1000,
    "samples": 2000
}
scenario2 = {
    "constraints": {"techno_lover": 650, "well_connected": 450, "creative": 300, "berlin_local": 750},
    "freqs": {"techno_lover": 0.6265000000000001, "well_connected": 0.4700000000000001, "creative": 0.06227, "berlin_local": 0.398},
    "capacity": 1000,
    "samples": 5000
}
scenario3 = {
    "constraints": {"underground_veteran": 500, "international": 650, "fashion_forward": 550, "queer_friendly": 250, "vinyl_collector": 200, "german_speaker": 800},
    "freqs": {"underground_veteran": 0.6794999999999999, "international": 0.5735, "fashion_forward": 0.695000000000002, "queer_friendly": 0.04614, "vinyl_collector": 0.044539999999999996, "german_speaker": 0.4565000000000001},
    "capacity": 1000,
    "samples": 10000
}
# ===========================================================


# ============================================================
# Configuration
# ============================================================

CONFIG = {
    # Environment Configuration
    "env": {
        "capacity": 100,
        "constraints": {
            "young": 60,
            "well_dressed": 60
        },
        "freqs": {
            "young": 0.3225,
            "well_dressed": 0.3225
        }
    },
    
    # Training Configuration
    "training": {
        "episodes": 1000,
        "steps_per_ep": 500,
        "learning_rate": 3e-5,
        "device": "cuda:7" if torch.cuda.is_available() else "cpu"
    },
    
    # PPO Configuration
    "ppo": {
        "clip_eps": 0.1,  # Reduced to prevent too large policy updates
        "epochs": 1,      # Increased to learn more from each batch
        "batch_size": 1024, # Larger batches for more stable gradients
        "gamma": 0.99,
        "lambda": 0.97,   # Slightly higher lambda for longer reward horizons
        "entropy_coef": 0.02  # Increased to encourage more exploration
    },
    
    # Model Configuration
    "model": {
        "hidden_size": 128
    }
}


def create_config_from_scenario(scenario: dict, base_config: dict = CONFIG) -> dict:
    """Creates a full configuration by combining a scenario with base config."""
    config = base_config.copy()
    config["env"] = {
        "capacity": scenario["capacity"],
        "constraints": scenario["constraints"],
        "freqs": scenario["freqs"]
    }
    # Adjust steps_per_ep based on scenario samples
    config["training"]["steps_per_ep"] = scenario["samples"]
    return config

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train Berghain Door Policy Model')
    parser.add_argument('--pre', type=str, help='Path to a saved model to continue training from')
    parser.add_argument('--sce', type=str, default='scenario1', 
                       choices=['scenario0', 'scenario0_1', 'scenario1', 'scenario2', 'scenario3'],
                       help='Which scenario to run')
    args = parser.parse_args()
    
    print("Using device:", CONFIG["training"]["device"])
    
    # Select which scenario to run based on argument
    scenario_map = {
        'scenario0': scenario0,
        'scenario0_1': scenario0_1,
        'scenario1': scenario1,
        'scenario2': scenario2,
        'scenario3': scenario3
    }
    scenario = scenario_map[args.sce]
    
    print(f"\nRunning scenario with {len(scenario['constraints'])} attributes:")
    for attr, target in scenario['constraints'].items():
        print(f"- {attr}: target {target} (freq: {scenario['freqs'][attr]:.3f})")
    print(f"Capacity: {scenario['capacity']}, Samples per episode: {scenario['samples']}")
    
    # Create config from scenario
    run_config = create_config_from_scenario(scenario)
    
    # Train model, potentially continuing from a saved state
    trained_ac = train(run_config, args.pre, args.sce)
    
    # Save model with scenario-specific name and timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"actor_critic_scenario{len(scenario['constraints'])}attr_{timestamp}.pth"
    torch.save(trained_ac.state_dict(), model_name)
    print(f"\nModel saved as {model_name}")