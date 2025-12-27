import random
import argparse
import requests
import logging
import sys
import json
from typing import Dict, Tuple, Optional, List
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Bernoulli
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)]
)

# ============================================================
# Real Game API Interface
# ============================================================

class RealBerghainGame:
    BASE_URL = "https://berghain.challenges.listenlabs.ai"

    def __init__(self, player_id: str, scenario: int, game_id: Optional[str] = None):
        self.player_id = player_id
        self.scenario = scenario
        self.game_id = game_id
        self.capacity = 1000  # Fixed for all scenarios
        self.constraints = None
        self.freqs = None
        self.correlations = None
        self.admitted = 0
        self.rejected = 0
        self.counts = {}  # Will be initialized after constraints are set
        
        # If game_id is provided, try to load the config
        if game_id:
            self.load_config(game_id)
        
        # Initialize counts if constraints are set
        if self.constraints:
            self.counts = {a: 0 for a in self.constraints}
            
    def load_config(self, game_id: str) -> None:
        import json
        config_file = f"game_{game_id}_config.json"
        try:
            with open(config_file, "r") as f:
                config = json.load(f)
            self.game_id = config["game_id"]
            self.constraints = {c["attribute"]: c["minCount"] for c in config["constraints"]}
            self.freqs = config["attributeStatistics"]["relativeFrequencies"]
            self.correlations = config["attributeStatistics"]["correlations"]
            self.capacity = config["capacity"]
            self.counts = {c["attribute"]: 0 for c in config["constraints"]}
            
            # Load last person info if available
            if "last_person" in config:
                self.current_guest = config["last_person"]["attributes"]
                self.current_idx = config["last_person"]["personIndex"]
            
            logging.info(f"Loaded config for game {self.game_id}")
        except FileNotFoundError:
            raise ValueError(f"No saved config found for game {game_id}. Cannot continue game without config.")

    def new_game(self) -> Dict:
        url = f"{self.BASE_URL}/new-game?scenario={self.scenario}&playerId={self.player_id}"
        r = requests.get(url)
        r.raise_for_status()
        data = r.json()

        self.game_id = data["gameId"]
        self.constraints = {c["attribute"]: c["minCount"] for c in data["constraints"]}
        self.freqs = data["attributeStatistics"]["relativeFrequencies"]
        self.correlations = data["attributeStatistics"]["correlations"]
        self.capacity = 1000  # Fixed for all scenarios
        self.admitted = 0
        self.rejected = 0
        self.counts = {c["attribute"]: 0 for c in data["constraints"]}

        # Save game config to a file
        game_config = {
            "game_id": self.game_id,
            "constraints": data["constraints"],
            "attributeStatistics": data["attributeStatistics"],
            "capacity": self.capacity
        }
        # Only add last_person if we have nextPerson data
        if "nextPerson" in data:
            game_config["last_person"] = {
                "attributes": data["nextPerson"]["attributes"],
                "personIndex": data["nextPerson"]["personIndex"]
            }
        config_file = f"game_{self.game_id}_config.json"
        with open(config_file, "w") as f:
            import json
            json.dump(game_config, f, indent=2)
        logging.info(f"New game {self.game_id} | constraints={self.constraints} | freqs={self.freqs}")
        logging.info(f"Game config saved to {config_file}")
        return data

    def decide_and_next(self, idx: int, accept: Optional[bool] = None) -> Dict:
        url = f"{self.BASE_URL}/decide-and-next?gameId={self.game_id}&personIndex={idx}"
        if accept is not None:
            url += f"&accept={'true' if accept else 'false'}"

        r = requests.get(url)
        r.raise_for_status()
        data = r.json()
        
        # Update counts
        if data["status"] == "running":
            self.admitted = data["admittedCount"]
            self.rejected = data["rejectedCount"]
            
            # Update tqdm description with game progress
            desc = f"Game {self.game_id} "
            desc += f"[{self.admitted}/{self.capacity} "
            # Create a sorted list of attributes to ensure consistent indexing
            sorted_attrs = sorted(self.constraints.keys())
            for i, attr in enumerate(sorted_attrs):
                target = self.constraints[attr]
                count = self.counts[attr]
                pct = count / target * 100
                desc += f"{i}:{count}/{target}({pct:.0f}%) "
            desc += f"rej:{self.rejected}]"
            if hasattr(self, 'pbar'):
                self.pbar.set_description(desc)
            
            # Save last person info to config
            if "nextPerson" in data:
                config_file = f"game_{self.game_id}_config.json"
                try:
                    with open(config_file, "r") as f:
                        config = json.load(f)
                    config["last_person"] = {
                        "attributes": data["nextPerson"]["attributes"],
                        "personIndex": data["nextPerson"]["personIndex"]
                    }
                    with open(config_file, "w") as f:
                        json.dump(config, f, indent=2)
                except Exception as e:
                    logging.warning(f"Failed to update last person info in config: {e}")
        
        return data

    def get_config(self) -> Dict:
        return {
            "capacity": self.capacity,
            "constraints": self.constraints,
            "freqs": self.freqs,
            "samples": 20000  # Large enough to not hit the limit
        }


# ============================================================
# Environment
# ============================================================

def generate_dataset(freqs: Dict[str, float], num_samples: int, seed: Optional[int] = None, max_attempts: int = 1000, tolerance: float = 0.05) -> List[Dict[str, bool]]:
    """
    Generate a dataset of guests with attributes following the specified frequencies.
    Keeps redrawing until frequencies are within tolerance or max_attempts is reached.
    
    Args:
        freqs: Dictionary mapping attribute names to their target frequencies
        num_samples: Number of samples to generate
        seed: Optional random seed for reproducibility
        max_attempts: Maximum number of attempts to generate a valid dataset
        tolerance: Maximum allowed deviation from target frequencies (as absolute difference)
    
    Returns:
        List of dictionaries, each representing a guest with their attributes
    """
    if seed is not None:
        base_seed = seed
    else:
        base_seed = random.randint(0, 1000000)
    
    best_dataset = None
    best_error = float('inf')
    
    for attempt in range(max_attempts):
        # Set new seed for each attempt
        random_seed = base_seed + attempt
        random.seed(random_seed)
        torch.manual_seed(random_seed)
        
        # Generate samples
        dataset = []
        for _ in range(num_samples):
            guest = {attr: random.random() < freq for attr, freq in freqs.items()}
            dataset.append(guest)
        
        # Calculate frequencies and maximum error
        actual_freqs = {
            attr: sum(1 for guest in dataset if guest[attr]) / num_samples
            for attr in freqs
        }
        
        max_error = max(abs(actual_freqs[attr] - target_freq) 
                       for attr, target_freq in freqs.items())
        
        # Update best dataset if this one is better
        if max_error < best_error:
            best_dataset = dataset
            best_error = max_error
        
        # If within tolerance, we're done
        if max_error <= tolerance:
            # logging.info(f"Found valid dataset after {attempt + 1} attempts (max error: {max_error:.4f})")
            break
    
    if best_error > tolerance:
        logging.warning(f"Could not find dataset within tolerance after {max_attempts} attempts. Using best found (max error: {best_error:.4f})")
    
    # Calculate and log final frequencies
    # final_freqs = {
    #     attr: sum(1 for guest in best_dataset if guest[attr]) / num_samples
    #     for attr in freqs
    # }
    
    # logging.info("Dataset frequencies:")
    # for attr in freqs:
    #     logging.info(f"- {attr}: target={freqs[attr]:.4f}, actual={final_freqs[attr]:.4f}")
    
    return best_dataset

def quota_feasibility(env, remaining_capacity=None):
    if remaining_capacity is None:
        remaining_capacity = env.capacity - env.accepted

    # Vectorized posterior probs for all attributes
    freqs = torch.tensor(
        [env.freqs[a] for a in env.constraints], 
        dtype=torch.float32, device=env.device
    )
    alpha = freqs * 10.0
    beta = (1 - freqs) * 10.0

    seen_counts = torch.tensor(
        [env.seen_counts[a] for a in env.constraints],
        dtype=torch.float32, device=env.device
    )
    targets = torch.tensor(
        [env.constraints[a] for a in env.constraints],
        dtype=torch.float32, device=env.device
    )
    counts = torch.tensor(
        [env.counts[a] for a in env.constraints],
        dtype=torch.float32, device=env.device
    )

    seen = torch.tensor(env.seen, dtype=torch.float32, device=env.device)
    p_hat = (seen_counts + alpha) / (seen + alpha + beta)

    expected_future = remaining_capacity * p_hat
    achievable = counts + expected_future
    feas_per_attr = torch.clamp(achievable / (targets + 1e-6), max=1.0)

    joint = feas_per_attr.min()
    return feas_per_attr, joint


class BerghainEnv:
    def __init__(self, capacity: int, constraints: Dict[str, int], freqs: Dict[str, float], 
                 device="cpu", real_game: Optional[RealBerghainGame] = None, num_samples: int = 20000,
                 seed: Optional[int] = None):
        self.capacity = capacity
        self.constraints = constraints
        self.freqs = freqs
        self.device = device
        self.real_game = real_game
        self.current_idx = 0
        self.num_samples = num_samples
        
        # Create progress bar for real game
        if self.real_game:
            self.pbar = tqdm(total=self.capacity, desc="Game starting...")
            # Give access to pbar to real_game
            self.real_game.pbar = self.pbar
        else:
            # Generate dataset for simulation
            # Adjust tolerance based on sample size - smaller samples need more lenient tolerances
            base_tolerance = 1e-3
            sample_factor = max(1.0, (100 / num_samples) ** 0.5)  # Square root scaling
            adjusted_tolerance = min(0.15, base_tolerance * sample_factor)  # Cap at 15%
            
            self.dataset = generate_dataset(freqs, num_samples, seed, tolerance=adjusted_tolerance)
        
        self.reset()

    def reset(self):
        self.accepted = 0
        self.rejected = 0
        self.counts = {a: 0 for a in self.constraints}
        self.seen = 0
        self.seen_counts = {a: 0 for a in self.freqs}
        self.current_idx = 0
        
        if self.real_game:
            # Don't create a new game, just get the first guest
            data = self.real_game.decide_and_next(self.current_idx)
            self.current_guest = data["nextPerson"]["attributes"]
            self.current_idx = data["nextPerson"]["personIndex"]
        else:
            # Reset to beginning of dataset
            self.current_guest = self.dataset[0] if self.dataset else None
            
        return self._make_state(None)

    def _sample_guest(self) -> Dict[str, bool]:
        if self.real_game:
            return self.current_guest
        
        # Get next guest from dataset
        guest = self.dataset[self.current_idx % len(self.dataset)]
        self.current_idx += 1
        return guest

    def _posterior_prob(self, attr: str) -> float:
        alpha = self.freqs[attr] * 10.0
        beta = (1 - self.freqs[attr]) * 10.0
        return (self.seen_counts[attr] + alpha) / (self.seen + alpha + beta)

    def _make_state(self, guest: Dict[str, bool]):
        # Global info
        L = self.capacity - self.accepted
        global_feats = torch.tensor(
            [L / self.capacity, self.accepted / self.capacity],
            dtype=torch.float32, device=self.device
        )

        # Guest features
        person_feats = torch.tensor(
            [float(guest[a]) if guest else 0.0 for a in self.constraints],
            dtype=torch.float32, device=self.device
        )

        # Feasibility (per-attribute + joint)
        feas_per_attr, joint_feas = quota_feasibility(self, L)
        feas_tensor = torch.cat([feas_per_attr, joint_feas.unsqueeze(0)])

        # Concatenate all parts into state vector
        state = torch.cat([global_feats, person_feats, feas_tensor])
        return state

    def step(self, action: int, guest: Dict[str, bool]) -> Tuple[torch.Tensor, float, bool, Dict[str, bool]]:
        self.seen += 1
        for a in self.freqs:
            if guest[a]:
                self.seen_counts[a] += 1

        _, joint_before = quota_feasibility(self)

        reward = 0.0
        if action == 1:  # accept
            self.accepted += 1
            # Always update counts for state computation
            for a, v in guest.items():
                if v:
                    self.counts[a] += 1
        else:
            self.rejected += 1
            reward -= 2.0 / self.capacity

        _, joint_after = quota_feasibility(self)
        reward += joint_after - joint_before

        done = False  # We'll set this based on real game status or simulation conditions
        next_guest, next_state = None, None

        if self.real_game:
            # First get the API response for the current decision
            data = self.real_game.decide_and_next(self.current_idx, bool(action))
            
            # Update game state based on API response
            if data["status"] == "running":
                # Update next person info
                if "nextPerson" in data:
                    next_guest = data["nextPerson"]["attributes"]
                    self.current_idx = data["nextPerson"]["personIndex"]
                    self.current_guest = next_guest
                
                # Update progress bar with current counts
                if hasattr(self, 'pbar'):
                    self.pbar.n = self.accepted
                    # Create a sorted list of attributes to ensure consistent indexing
                    sorted_attrs = sorted(self.constraints.keys())
                    desc = f"Game {self.game_id} [{self.accepted}/{self.capacity} "
                    for i, attr in enumerate(sorted_attrs):
                        target = self.constraints[attr]
                        count = self.counts[attr]
                        pct = count / target * 100
                        desc += f"{i}:{count}/{target}({pct:.0f}%) "
                    desc += f"rej:{self.rejected}]"
                    self.pbar.set_description(desc)
                    self.pbar.refresh()
            else:  # game is completed or failed
                done = True
                next_guest = None
                # Log final game stats
                attr_stats = [f"{attr}:{self.counts[attr]}/{target}" for attr, target in self.constraints.items()]
                logging.info(f"Game {data['status']} | Admitted={self.accepted}, Rejected={self.rejected} | {', '.join(attr_stats)}")
        else:
            # Simulation mode
            done = self.accepted >= self.capacity or self.rejected >= 20000
            if not done:
                next_guest = self._sample_guest()

        # Add bonus reward for success
        if done:
            success = all(self.counts[a] >= self.constraints[a] for a in self.constraints)
            reward += 500.0 if success else 0.0
            efficiency = self.accepted / (self.accepted + self.rejected + 1e-6)
            reward += (200.0 * efficiency) if success else 0.0
        
        if next_guest:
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

def inference(config: dict, model_path: str, num_episodes: int = 100, real_game: Optional[RealBerghainGame] = None):
    device = config["training"]["device"]
    env_cfg = {**config["env"], "device": device}
    if real_game:
        env_cfg["real_game"] = real_game
    
    dummy_env = BerghainEnv(**env_cfg)
    dummy_state = dummy_env.reset()
    input_dim = dummy_state.shape[0]

    ac = ActorCritic(input_dim, hidden=config["model"]["hidden_size"]).to(device)
    print(f"\nLoading model from {model_path}")
    ac.load_state_dict(torch.load(model_path, map_location=device))
    ac.eval()  # Set model to evaluation mode

    # Track best episode
    best_episode = {
        'ep': 0,
        'fill': 0.0,
        'quota': 0.0,
        'rejected': float('inf'),
        'combined_score': 0.0,
        'is_perfect': False,
        'counts': None
    }
    
    episode_stats = []
    pbar = tqdm(range(num_episodes))
    
    with torch.no_grad():  # Disable gradient computation
        for ep in pbar:
            if real_game:
                # Create a new game for each episode
                if ep > 0:  # Skip first episode as it's already created/loaded
                    real_game.new_game()
                env_cfg["real_game"] = real_game
            
            env = BerghainEnv(**env_cfg)
            guest = env._sample_guest()
            state = env._make_state(guest)
            
            while True:
                probs, _ = ac(state)
                action = (probs >= 0.5).float()  # Deterministic policy for inference

                next_state, _, done, next_guest = env.step(int(action.item()), guest)

                if done:
                    fill_ratio = env.accepted / env.capacity
                    avg_attr_score = sum(min(env.counts[a], env.constraints[a]) / env.constraints[a]
                                       for a in env.constraints) / len(env.constraints)
                    is_perfect = fill_ratio == 1.0 and avg_attr_score == 1.0
                    combined_score = fill_ratio + avg_attr_score
                    
                    stats = {
                        'fill': fill_ratio,
                        'quota': avg_attr_score,
                        'rejected': env.rejected,
                        'is_perfect': is_perfect,
                        'counts': env.counts.copy(),
                        'combined_score': combined_score
                    }
                    episode_stats.append(stats)
                    
                    # Update best episode if:
                    if (is_perfect and not best_episode['is_perfect']) or \
                       (is_perfect == best_episode['is_perfect'] and combined_score > best_episode['combined_score']) or \
                       (is_perfect and best_episode['is_perfect'] and env.rejected < best_episode['rejected']):
                        best_episode.update({
                            'ep': ep,
                            'fill': fill_ratio,
                            'quota': avg_attr_score,
                            'rejected': env.rejected,
                            'combined_score': combined_score,
                            'is_perfect': is_perfect,
                            'counts': env.counts.copy()
                        })
                    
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
                    break
                
                state, guest = next_state, next_guest
    
    # Print final statistics
    print("\nInference Results:")
    print(f"Episodes run: {num_episodes}")
    print(f"Perfect episodes: {sum(1 for s in episode_stats if s['is_perfect'])}")
    print(f"Average fill rate: {sum(s['fill'] for s in episode_stats) / num_episodes:.2%}")
    print(f"Average quota achievement: {sum(s['quota'] for s in episode_stats) / num_episodes:.2%}")
    print(f"Average rejections: {sum(s['rejected'] for s in episode_stats) / num_episodes:.1f}")
    
    print("\nBest Episode Details:")
    print(f"Episode: {best_episode['ep']}")
    print(f"Fill Rate: {best_episode['fill']:.2%}")
    print(f"Quota Achievement: {best_episode['quota']:.2%}")
    print(f"Rejected: {best_episode['rejected']}")
    print("Attribute Counts:")
    for attr, count in best_episode['counts'].items():
        target = env_cfg['constraints'][attr]
        print(f"- {attr}: {count}/{target} ({count/target:.2%})")
    if best_episode['is_perfect']:
        print("🌟 Perfect Episode! 🌟")
    
    return episode_stats

def train(config: dict, pretrained_model_path: str = None, scenario_name: str = None, mega_batch: int = 4):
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

    buffer = RolloutBuffer()
    pbar = tqdm(range(config["training"]["episodes"]))
    for ep in pbar:
        env = BerghainEnv(**env_cfg)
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

        # run PPO update only every `mega_batch` episodes
        if (ep + 1) % mega_batch == 0:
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
        
        efficiency = env.accepted / (env.accepted + env.rejected)
        
        # Update best episode if:
        if (is_perfect and not best_episode['is_perfect']) or \
           (is_perfect == best_episode['is_perfect'] and combined_score > best_episode['combined_score']) or \
           (is_perfect and best_episode['is_perfect'] and env.rejected < best_episode['rejected']):
            best_episode.update({
                'ep': ep,
                'fill': fill_ratio,
                'quota': avg_attr_score,
                'rejected': env.rejected,
                'efficiency': efficiency,
                'combined_score': combined_score,
                'is_perfect': is_perfect
            })
            
            # Only save model when we achieve perfect fill and quota
            if fill_ratio == 1.0 and avg_attr_score == 1.0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                model_name = f"best_model_scenario{scenario_name}attr_ep{ep}_acc{env.accepted}_eff{efficiency:.2%}_{timestamp}.pth"
                torch.save(state_dict_before_update, model_name)
                print(f"\nSaved new perfect model: {model_name}")
        
        # Format current episode
        curr_str = f"ep={ep} fill={fill_ratio:.2%} quota={avg_attr_score:.2%} rej={env.rejected} eff={efficiency:.2%}"
        if is_perfect:
            curr_str = "🌟 " + curr_str
        
        # Format best episode
        best_str = f"[BEST ep={best_episode['ep']} fill={best_episode['fill']:.2%} quota={best_episode['quota']:.2%} rej={best_episode['rejected']} eff={best_episode['efficiency']:.2%}"
        if best_episode['is_perfect']:
            best_str += " 🌟"
        best_str += "]"
        
        # Show both current and best
        pbar.set_description(f"{curr_str} {best_str}")

    return ac


# ------------------------------
# Scenarios
# ------------------------------
scenario00 = {
    "constraints": {"young": 6, "well_dressed": 6},
    "freqs": {"young": 0.3225, "well_dressed": 0.3225},
    "capacity": 10,
    "samples": 20000
}
scenario0 = {
    "constraints": {"young": 60, "well_dressed": 60},
    "freqs": {"young": 0.3225, "well_dressed": 0.3225},
    "capacity": 100,
    "samples": 20000
}
scenario0_1 = {
    "constraints": {"young": 300, "well_dressed": 300},
    "freqs": {"young": 0.3225, "well_dressed": 0.3225},
    "capacity": 500,
    "samples": 20000
}
scenario1 = {
    "constraints": {"young": 600, "well_dressed": 600},
    "freqs": {"young": 0.3225, "well_dressed": 0.3225},
    "capacity": 1000,
    "samples": 20000
}
scenario2 = {
    "constraints": {"techno_lover": 650, "well_connected": 450, "creative": 300, "berlin_local": 750},
    "freqs": {"techno_lover": 0.6265000000000001, "well_connected": 0.4700000000000001, "creative": 0.06227, "berlin_local": 0.398},
    "capacity": 1000,
    "samples": 20000
}
scenario3 = {
    "constraints": {"underground_veteran": 500, "international": 650, "fashion_forward": 550, "queer_friendly": 250, "vinyl_collector": 200, "german_speaker": 800},
    "freqs": {"underground_veteran": 0.6794999999999999, "international": 0.5735, "fashion_forward": 0.695000000000002, "queer_friendly": 0.04614, "vinyl_collector": 0.044539999999999996, "german_speaker": 0.4565000000000001},
    "capacity": 1000,
    "samples": 20000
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
        "mega_batch": 1,
        "learning_rate": 3e-4,
        "device": "cuda:7" if torch.cuda.is_available() else "cpu"
    },
    
    # PPO Configuration
    "ppo": {
        "clip_eps": 0.1,  # Reduced to prevent too large policy updates
        "epochs": 4,      # Increased to learn more from each batch
        "batch_size": 2048, # Larger batches for more stable gradients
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
        "freqs": scenario["freqs"],
        "num_samples": scenario["samples"]
    }
    # Adjust steps_per_ep based on scenario samples
    config["training"]["steps_per_ep"] = scenario["samples"]
    return config

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train or Run Berghain Door Policy Model')
    parser.add_argument('--mode', type=str, choices=['train', 'inference'], default='train',
                       help='Whether to train a new model or run inference with an existing one')
    parser.add_argument('--env', type=str, choices=['sim', 'real'], default='sim',
                       help='Whether to use simulation or real environment (training is always sim)')
    parser.add_argument('--model', type=str, help='Path to a saved model (required for inference, optional for training)')
    parser.add_argument('--sce', type=str, default='scenario1', 
                       choices=['scenario00', 'scenario0', 'scenario0_1', 'scenario1', 'scenario2', 'scenario3'],
                       help='Which scenario to run')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of episodes to run in inference mode')
    parser.add_argument('--games', type=int, default=1,
                       help='Number of real games to play in inference mode')
    parser.add_argument('--game-id', type=str, help='Game ID for continuing a real game')
    args = parser.parse_args()
    
    print("Using device:", CONFIG["training"]["device"])
    
    # Select which scenario to run based on argument
    scenario_map = {
        'scenario00': scenario00,
        'scenario0': scenario0,
        'scenario0_1': scenario0_1,
        'scenario1': scenario1,
        'scenario2': scenario2,
        'scenario3': scenario3
    }
    
    # Set up real game if needed
    real_game = None
    if args.env == 'real' and args.mode == 'inference':
        scenario_num = int(args.sce.replace('scenario', ''))
        if 'scenario0_1' in args.sce:
            scenario_num = 0
            
        # Function to create a new game instance
        def create_real_game(game_id=None):
            game = RealBerghainGame(
                player_id="87038c8e-076f-4545-aa55-dc3c25cac8c6",
                scenario=scenario_num,
                game_id=game_id
            )
            if not game_id:
                # Create new game and save config
                game.new_game()
            return game
            
        # Create initial game instance
        real_game = create_real_game(args.game_id)
        scenario = real_game.get_config()
        scenario["samples"] = 20000
        
        # Store create_real_game function for later use
        real_game.create_new_instance = create_real_game
    else:
        scenario = scenario_map[args.sce]
    
    print(f"\nRunning scenario with {len(scenario['constraints'])} attributes:")
    for attr, target in scenario['constraints'].items():
        print(f"- {attr}: target {target} (freq: {scenario['freqs'][attr]:.3f})")
    print(f"Capacity: {scenario['capacity']}, Samples per episode: {scenario['samples']}")
    
    # Create config from scenario
    run_config = create_config_from_scenario(scenario)
    
    if args.mode == 'train':
        if args.env == 'real':
            print("Warning: Training mode only supports simulation environment. Switching to sim.")
        # Train model, potentially continuing from a saved state
        trained_ac = train(run_config, args.model, args.sce, run_config["training"]["mega_batch"])
        
        # Save model with scenario-specific name and timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"actor_critic_scenario{len(scenario['constraints'])}attr_{timestamp}.pth"
        torch.save(trained_ac.state_dict(), model_name)
        print(f"\nModel saved as {model_name}")
    else:  # inference mode
        if not args.model:
            raise ValueError("Must provide --model argument for inference mode")
            
        # For real mode, ignore episodes parameter and just play the specified number of games
        if args.env == 'real':
            print(f"\nPlaying {args.games} real game(s)...")
            for game_num in range(args.games):
                if game_num > 0:
                    print(f"\nStarting game {game_num + 1}/{args.games}")
                    # Create new game instance for subsequent games
                    real_game = real_game.create_new_instance()
                inference(run_config, args.model, 1, real_game)  # Only 1 episode per real game
        else:
            # In simulation mode, run the specified number of episodes
            inference(run_config, args.model, args.episodes, real_game)