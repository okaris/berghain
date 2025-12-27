import logging
import argparse
import random
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from collections import defaultdict


# ------------------------------
# Model
# ------------------------------
import logging
import argparse
import random
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from collections import defaultdict
import math


# ------------------------------
# Model
# ------------------------------
class PolicyNet(nn.Module):
    def __init__(self, n_constraints, hidden=32):
        super().__init__()
        self.n_constraints = n_constraints
        # Components:
        # 2 global + n emp_freqs + 3n constraint_states + n person_encoding + 4n derived features
        input_size = 2 + n_constraints + 3 * n_constraints + n_constraints + 4 * n_constraints

        self.input_layer = nn.Linear(input_size, hidden * 2)
        self.policy = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, state_vec):
        if state_vec.dim() == 1:
            state_vec = state_vec.unsqueeze(0)
        x = self.input_layer(state_vec)
        return self.policy(x).squeeze()



# ------------------------------
# PPO Memory
# ------------------------------
class RolloutBuffer:
    def __init__(self):
        self.states, self.actions, self.log_probs, self.rewards = [], [], [], []

    def store(self, s, a, logp, r):
        self.states.append(s)
        self.actions.append(a)
        self.log_probs.append(logp)
        self.rewards.append(r)

    def get(self, device):
        return (
            torch.stack(self.states).to(device),
            torch.tensor(self.actions, dtype=torch.float32, device=device),
            torch.tensor(self.log_probs, dtype=torch.float32, device=device),
            torch.tensor(self.rewards, dtype=torch.float32, device=device),
        )

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()


# ------------------------------
# PPO Update
# ------------------------------
def ppo_update(policy, optimizer, buffer, clip_eps=0.2, epochs=4, batch_size=64, device="cpu", entropy_coef=0.01):
    states, actions, logp_old, rewards = buffer.get(device)
    rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
    dataset = torch.utils.data.TensorDataset(states, actions, logp_old, rewards)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for _ in range(epochs):
        for s, a, lp_old, r in loader:
            probs = policy(s).squeeze()
            dist = torch.distributions.Bernoulli(probs)
            logp = dist.log_prob(a)
            entropy = dist.entropy()
            ratio = (logp - lp_old).exp()
            unclipped = ratio * r
            clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * r
            loss = -torch.min(unclipped, clipped).mean() - entropy_coef * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


# ------------------------------
# Reward Function
# ------------------------------
# ------------------------------
# Reward Function (Shaped)
# ------------------------------
def compute_final_reward(accepted, rejected, counts, constraints, cfg):
    total_required = sum(constraints.values())
    total = accepted + rejected
    fill_ratio = accepted / total if total > 0 else 0.0

    # Per-attribute satisfaction
    attr_scores = [min(counts[a], constraints[a]) / constraints[a] for a in constraints]
    avg_attr_score = sum(attr_scores) / len(attr_scores)

    # Reject efficiency
    ratio = rejected / accepted if accepted > 0 else float("inf")
    efficiency = 1.0 / (1.0 + ratio)

    # Dense reward always present
    shaped_reward = (
        cfg["quota_weight"] * avg_attr_score +
        cfg["fill_weight"] * fill_ratio +
        cfg["efficiency_weight"] * efficiency
    ) * cfg["scale"]

    return shaped_reward

# ------------------------------
# Training Loop
# ------------------------------
def train(policy, constraints, freqs, n=1000, episodes=200, samples=2000, lr=1e-4, device="cpu"):
    if policy is None:
        policy = PolicyNet(n_constraints=len(constraints), hidden=64).to(device)
    optimizer = optim.AdamW(policy.parameters(), lr=lr)
    buffer = RolloutBuffer()
    best_acc = 0.0
    best_ratio_at_100 = float('inf')

    pbar = tqdm(range(episodes))
    for ep in pbar:
        b = BerghainPolicyBouncer(n, constraints, freqs, policy, None, device=device)
        buffer.clear()
        for _ in range(samples):
            if b.accepted >= n:
                break
            p = random_guest(freqs)
            b.update_seen(p)
            s, a, logp = b.step(p)

            r = b.compute_step_reward(p, a.item())
            buffer.store(s.detach(), a.detach(), logp.detach(), r)

        final_r = compute_final_reward(b.accepted, b.rejected, b.counts, constraints, REWARD_CONFIG)

        # Wipe rewards, set terminal only
        for i in range(len(buffer.rewards)):
            buffer.rewards[i] = 0.0
        buffer.rewards[-1] = final_r

        acc = sum(min(b.counts[a], constraints[a]) / constraints[a] for a in constraints) / len(constraints)
        ratio = b.rejected / b.accepted if b.accepted > 0 else float('inf')

        # Update bests
        if acc > best_acc:
            best_acc = acc
            torch.save(policy.state_dict(), "best_policy.pth")

        if acc >= 0.999 and ratio < best_ratio_at_100:
            best_ratio_at_100 = ratio
            torch.save(policy.state_dict(), "best_policy_100.pth")

        desc = f"acc={acc:.2%}, r/a={ratio:.2f}, reward={final_r:.2f}"
        desc += f" | best_acc={best_acc:.2%}, best_r/a@100={best_ratio_at_100:.2f}"
        pbar.set_description(desc)

        ppo_update(policy, optimizer, buffer, device=device)

    return policy


# ------------------------------
# Environment (mocked)
# ------------------------------
def random_guest(freqs):
    return {a: random.random() < p for a, p in freqs.items()}

# ------------------------------
# Modify build_state()
# ------------------------------
class BerghainPolicyBouncer:
    def __init__(self, n, constraints, freqs, policy, _, device="cpu"):
        self.n = n
        self.constraints = constraints
        self.freqs = freqs
        self.policy = policy
        self.device = device
        self.accepted = 0
        self.rejected = 0
        self.counts = {a: 0 for a in constraints}
        self.seen = 0
        self.seen_counts = {a: 0 for a in freqs}
        self.pair_seen_counts = defaultdict(int)

    def remaining_capacity(self):
        return self.n - self.accepted

    def update_seen(self, person):
        self.seen += 1
        attrs = [a for a, v in person.items() if v]
        for a in self.freqs:
            if person.get(a, False):
                self.seen_counts[a] += 1
        for i in range(len(attrs)):
            for j in range(len(attrs)):
                self.pair_seen_counts[(attrs[i], attrs[j])] += 1

    def build_state(self, person):
        L = self.remaining_capacity()
        global_state = [L / self.n, self.accepted / self.n]

        attrs = list(self.constraints.keys())
        constraint_states = []
        person_encoding = []
        deficit_ratio = []
        expected_supply = []
        safety_margin = []
        quota_gap = []

        for a in attrs:
            target = self.constraints[a]
            current = self.counts[a]
            has_attr = person.get(a, False)

            # Normalized constraint progress
            progress = min(1.0, current / target if target > 0 else 1.0)
            deficit = max(0, target - current)
            urgency = min(deficit / (target + 1e-6), 1.0)
            helps_quota = has_attr and current < target
            constraint_states.extend([progress, urgency, float(helps_quota)])
            person_encoding.append(float(has_attr))

            # Derived statistics
            dr = deficit / target if target > 0 else 0.0
            mu = self.freqs[a] * L
            var = self.freqs[a] * (1 - self.freqs[a]) * L
            ss = mu - 2.0 * math.sqrt(var)
            deficit_ratio.append(dr)
            expected_supply.append(mu / (target + 1e-6))
            safety_margin.append(ss / (target + 1e-6))
            quota_gap.append(deficit / (target + 1e-6))

        # Empirical marginals
        emp_freqs = [
            min(self.seen_counts[a] / self.seen / self.freqs[a], 2.0) if self.seen > 0 else 1.0
            for a in attrs
        ]

        state = (
            global_state +
            emp_freqs +
            constraint_states +
            person_encoding +
            deficit_ratio +
            expected_supply +
            safety_margin +
            quota_gap
        )

        return torch.tensor(state, dtype=torch.float32, device=self.device)

    # Add this near the top of BerghainPolicyBouncer
    def compute_step_reward(self, person, accepted):
        reward = 0.0
        for a, required in self.constraints.items():
            if person.get(a, False) and self.counts[a] < required:
                reward += 1.0 / required
        if accepted:
            reward *= 1.0
        else:
            reward *= -0.5
        return reward

    def step(self, person):
        state = self.build_state(person)
        prob = torch.clamp(self.policy(state).squeeze(), 1e-4, 1 - 1e-4)
        m = torch.distributions.Bernoulli(prob)
        action = m.sample()
        log_prob = m.log_prob(action)
        if action.item():
            self.accepted += 1
            for a, v in person.items():
                if v and a in self.counts:
                    self.counts[a] += 1
        else:
            self.rejected += 1
        return state, action, log_prob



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


# ------------------------------
# Config
# ------------------------------
REWARD_CONFIG = {
    "quota_weight": 1.0,
    "fill_weight": 0.5,
    "efficiency_weight": 0.25,
    "scale": 100.0,
}
    
# ------------------------------
# Main
# ------------------------------
if __name__ == "__main__":
    scenario = scenario0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    policy = train(
        policy=None,
        constraints=scenario["constraints"],
        freqs=scenario["freqs"],
        n=scenario["capacity"],
        episodes=100000,
        samples=scenario["samples"],
        lr=1e-5,
        device=device,
    )
    torch.save(policy.state_dict(), "trained_policy.pth")
    
# scenario1

# {"gameId":"b4f91505-24aa-4022-a1e6-63cc46ea165c","constraints":[{"attribute":"young","minCount":600},{"attribute":"well_dressed","minCount":600}],"attributeStatistics":{"relativeFrequencies":{"well_dressed":0.3225,"young":0.3225},"correlations":{"well_dressed":{"well_dressed":1,"young":0.18304299322062992},"young":{"well_dressed":0.18304299322062992,"young":1}}}}

# scenario2

# {"gameId":"07a6e8b8-6f26-4ec9-be4e-57db2026a486","constraints":[{"attribute":"techno_lover","minCount":650},{"attribute":"well_connected","minCount":450},{"attribute":"creative","minCount":300},{"attribute":"berlin_local","minCount":750}],"attributeStatistics":{"relativeFrequencies":{"techno_lover":0.6265000000000001,"well_connected":0.4700000000000001,"creative":0.06227,"berlin_local":0.398},"correlations":{"techno_lover":{"techno_lover":1,"well_connected":-0.4696169332674324,"creative":0.09463317039891586,"berlin_local":-0.6549403815606182},"well_connected":{"techno_lover":-0.4696169332674324,"well_connected":1,"creative":0.14197259140471485,"berlin_local":0.5724067808436452},"creative":{"techno_lover":0.09463317039891586,"well_connected":0.14197259140471485,"creative":1,"berlin_local":0.14446459505650772},"berlin_local":{"techno_lover":-0.6549403815606182,"well_connected":0.5724067808436452,"creative":0.14446459505650772,"berlin_local":1}}}}

# secnario3
# {"gameId":"19aa8a1d-7683-4454-8b20-06c1c13eef00","constraints":[{"attribute":"underground_veteran","minCount":500},{"attribute":"international","minCount":650},{"attribute":"fashion_forward","minCount":550},{"attribute":"queer_friendly","minCount":250},{"attribute":"vinyl_collector","minCount":200},{"attribute":"german_speaker","minCount":800}],"attributeStatistics":{"relativeFrequencies":{"underground_veteran":0.6794999999999999,"international":0.5735,"fashion_forward":0.6910000000000002,"queer_friendly":0.04614,"vinyl_collector":0.044539999999999996,"german_speaker":0.4565000000000001},"correlations":{"underground_veteran":{"underground_veteran":1,"international":-0.08110175777152992,"fashion_forward":-0.1696563475505309,"queer_friendly":0.03719928376753885,"vinyl_collector":0.07223521156389842,"german_speaker":0.11188766703422799},"international":{"underground_veteran":-0.08110175777152992,"international":1,"fashion_forward":0.375711059360155,"queer_friendly":0.0036693314388711686,"vinyl_collector":-0.03083247098181075,"german_speaker":-0.7172529382519395},"fashion_forward":{"underground_veteran":-0.1696563475505309,"international":0.375711059360155,"fashion_forward":1,"queer_friendly":-0.0034530926793377476,"vinyl_collector":-0.11024719606358546,"german_speaker":-0.3521024461597403},"queer_friendly":{"underground_veteran":0.03719928376753885,"international":0.0036693314388711686,"fashion_forward":-0.0034530926793377476,"queer_friendly":1,"vinyl_collector":0.47990640803167306,"german_speaker":0.04797381132680503},"vinyl_collector":{"underground_veteran":0.07223521156389842,"international":-0.03083247098181075,"fashion_forward":-0.11024719606358546,"queer_friendly":0.47990640803167306,"vinyl_collector":1,"german_speaker":0.09984452286269897},"german_speaker":{"underground_veteran":0.11188766703422799,"international":-0.7172529382519395,"fashion_forward":-0.3521024461597403,"queer_friendly":0.04797381132680503,"vinyl_collector":0.09984452286269897,"german_speaker":1}}}}
