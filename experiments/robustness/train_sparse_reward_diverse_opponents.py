"""
TD3 training: sparse rewards with diverse opponents.

Trains with sparse win/loss rewards against a heterogeneous opponent pool,
including noisy/twitchy/random wrappers and self-play snapshots.
"""

import os
import sys
import torch
import numpy as np
import hockey.hockey_env as h_env
import json

# Allow importing from project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from agents.td3 import TD3
from agents.memory import ReplayBuffer

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device.upper()}", flush=True)

ENV_NAME = "Hockey-v0"
MAX_TIMESTEPS = 2000000
START_TIMESTEPS = 5000
BATCH_SIZE = 256
DISCOUNT = 0.99
TAU = 0.005
EXPL_NOISE = 0.12
SAVE_DIR = "models/final/track_e_generalist"
TRAIN_FREQ = 4
SAVE_FREQ = 500
MAX_EPISODE_STEPS = 250
SNAPSHOT_INTERVAL = 1000

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

KLINGSPOR_PATH = os.path.abspath("external_agents/klingspor")
sys.path.insert(0, KLINGSPOR_PATH)
sys.path.insert(0, os.path.join(KLINGSPOR_PATH, "td3"))

SCALE = 30.0
W = 600
H = 480

class DistHockeyObservation:
    @staticmethod
    def augment(observation: np.ndarray) -> np.ndarray:
        dim_states = 27
        observation_augmented = np.empty(dim_states)
        observation_augmented[: observation.shape[0]] = observation
        player_1 = observation[0:2]
        player_2 = observation[6:8]
        puck = observation[12:14]
        goal_1 = np.array([W / 2 - 250 / SCALE, H / 2])
        goal_2 = np.array([W / 2 + 250 / SCALE, H / 2])
        observation_augmented[18] = np.linalg.norm(player_1 - player_2)
        observation_augmented[19] = np.linalg.norm(player_1 - puck)
        observation_augmented[20] = np.linalg.norm(player_2 - puck)
        observation_augmented[21] = np.linalg.norm(player_1 - goal_1)
        observation_augmented[22] = np.linalg.norm(player_1 - goal_2)
        observation_augmented[23] = np.linalg.norm(player_2 - goal_1)
        observation_augmented[24] = np.linalg.norm(player_2 - goal_2)
        observation_augmented[25] = np.linalg.norm(puck - goal_1)
        observation_augmented[26] = np.linalg.norm(puck - goal_2)
        return observation_augmented

try:
    from external_agents.klingspor.td3.agent import TD3Agent as KlingsporTD3
except ImportError:
    KlingsporTD3 = None

class KlingsporWrapper:
    def __init__(self):
        config_path = "external_agents/klingspor/td3/td3_agent_config.json"
        weights_path = "external_agents/klingspor/td3/agent_weights"
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        self.config["device"] = "cpu"
        self.agent = KlingsporTD3(self.config)
        self.agent.load(weights_path)
        self.agent.eval()
        self.obs_converter = DistHockeyObservation()

    def select_action(self, obs):
        obs_augmented = self.obs_converter.augment(obs)
        return self.agent.act(obs_augmented)

class BasicOpponentWrapper:
    def __init__(self, weak=True):
        self.opponent = h_env.BasicOpponent(weak=weak)
    def select_action(self, obs):
        return self.opponent.act(obs)

class FrozenAgentWrapper:
    def __init__(self, agent):
        self.agent = agent
    def select_action(self, state):
        return self.agent.select_action(state)


class NoisyAgentWrapper:
    def __init__(self, agent, noise_level=0.2, max_action=1.0):
        self.agent = agent
        self.noise_level = noise_level
        self.max_action = max_action
    
    def select_action(self, obs):
        base_action = self.agent.select_action(obs)
        noise = np.random.normal(0, self.noise_level, size=base_action.shape)
        noisy_action = base_action + noise
        return np.clip(noisy_action, -self.max_action, self.max_action)


class RandomAgentWrapper:
    def __init__(self, action_dim=4, max_action=1.0):
        self.action_dim = action_dim
        self.max_action = max_action
    
    def select_action(self, obs):
        return np.random.uniform(-self.max_action, self.max_action, size=self.action_dim)


class TwitchyAgentWrapper:
    def __init__(self, agent, twitch_prob=0.3, max_action=1.0):
        self.agent = agent
        self.twitch_prob = twitch_prob
        self.max_action = max_action
    
    def select_action(self, obs):
        if np.random.rand() < self.twitch_prob:
            return np.random.uniform(-self.max_action, self.max_action, size=4)
        return self.agent.select_action(obs)


def compute_sparse_reward(winner, agent_won, agent_lost, done_or_truncated):
    if not done_or_truncated:
        return 0.0
    
    if agent_won:
        return 10.0
    elif agent_lost:
        return -10.0
    elif winner == 0:
        return -5.0
    
    return 0.0


def train_track_e():
    env = h_env.HockeyEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = 4
    max_action = float(env.action_space.high[0])
    
    agent = TD3(state_dim, action_dim, max_action, device=device)
    
    loaded = False
    for path in [
        "models/archived/antidraw_v1/defender",       # v1 defender — BEST
        "models/archived/antidraw_v2/defender",
        "models/specialists/track_b_defender/defender",
        "models/archived/antidraw_v3/defender",
        "models/archived/league_cluster/defender",
    ]:
        if os.path.exists(path + "_actor"):
            try:
                agent.load(path)
                print(f"Loaded starting weights from {path}", flush=True)
                loaded = True
                break
            except:
                pass
    
    if not loaded:
        print("Warning: no pre-trained model found; training from scratch", flush=True)
    
    buffer = ReplayBuffer(state_dim, action_dim, device=device)
    
    pool = []  # list of {"name": str, "agent": wrapper, "category": str}
    
    def load_td3_snapshot(path, name, category="trained"):
        if os.path.exists(path + "_actor"):
            try:
                snap = TD3(state_dim, action_dim, max_action, device="cpu")
                snap.load(path)
                wrapper = FrozenAgentWrapper(snap)
                pool.append({"name": name, "agent": wrapper, "category": category})
                print(f"Loaded [{category}] {name}", flush=True)
                return wrapper
            except:
                pass
        return None
    
    print("Building opponent pool...", flush=True)
    trained_agents = []
    
    for model_dir, prefix in [
        ("models/archived/antidraw_v1", "v1"),
        ("models/archived/antidraw_v2", "v2"),
        ("models/archived/antidraw_v3", "v3"),
        ("models/archived/league_cluster", "cluster"),
    ]:
        for role in ["defender", "killer", "striker"]:
            w = load_td3_snapshot(f"{model_dir}/{role}", f"{prefix}_{role}")
            if w:
                trained_agents.append(w)
    
    # Track B & C
    w = load_td3_snapshot("models/specialists/track_b_defender/defender", "trackb_defender")
    if w: trained_agents.append(w)
    w = load_td3_snapshot("models/final/track_c_sparse_winner/sparse_winner", "trackc_sparse")
    if w: trained_agents.append(w)
    
    # Track D (if available)
    w = load_td3_snapshot("models/specialists/track_d_defender_v2/defender", "trackd_defender")
    if w: trained_agents.append(w)
    
    print("\nCreating noisy variants...")
    for base_agent in trained_agents:
        # Light noise (slightly imprecise)
        noisy_light = NoisyAgentWrapper(base_agent, noise_level=0.15, max_action=max_action)
        pool.append({"name": f"noisy_light_{len(pool)}", "agent": noisy_light, "category": "noisy"})
        
        # Heavy noise (very different behavior)
        noisy_heavy = NoisyAgentWrapper(base_agent, noise_level=0.4, max_action=max_action)
        pool.append({"name": f"noisy_heavy_{len(pool)}", "agent": noisy_heavy, "category": "noisy"})
    
    print(f"  Created {len(trained_agents) * 2} noisy variants")
    
    print("\nCreating twitchy variants...")
    for base_agent in trained_agents[:5]:  # Top 5 agents only
        twitchy = TwitchyAgentWrapper(base_agent, twitch_prob=0.25, max_action=max_action)
        pool.append({"name": f"twitchy_{len(pool)}", "agent": twitchy, "category": "twitchy"})
    print(f"  Created {min(5, len(trained_agents))} twitchy variants")
    
    print("\nAdding random agents...")
    for i in range(3):
        pool.append({
            "name": f"random_{i}",
            "agent": RandomAgentWrapper(action_dim=4, max_action=max_action),
            "category": "random"
        })
    print("  Added 3 random agents")
    
    try:
        klingspor = KlingsporWrapper()
        pool.append({"name": "klingspor", "agent": klingspor, "category": "external"})
        # Also add noisy klingspor
        pool.append({
            "name": "klingspor_noisy",
            "agent": NoisyAgentWrapper(klingspor, noise_level=0.2, max_action=max_action),
            "category": "noisy"
        })
        print("  ✓ Klingspor + noisy variant")
    except Exception as e:
        print(f"  ✗ Klingspor failed: {e}")
    
    pool.append({"name": "strong_basic", "agent": BasicOpponentWrapper(weak=False), "category": "basic"})
    pool.append({"name": "weak_basic", "agent": BasicOpponentWrapper(weak=True), "category": "basic"})
    print("  ✓ Basic opponents")
    
    # Summary
    categories = {}
    for p in pool:
        cat = p["category"]
        categories[cat] = categories.get(cat, 0) + 1
    
    print(f"\n{'='*50}")
    print(f"TOTAL OPPONENT POOL: {len(pool)} agents")
    for cat, count in sorted(categories.items()):
        print(f"  {cat}: {count}")
    print(f"{'='*50}")
    
    print("\n" + "="*60)
    print("Training: diverse opponents", flush=True)
    print("="*60)
    print("Reward: +10 win, -10 loss, -5 draw (NOTHING ELSE)")
    print("Sparse reward only; strategy emerges from competition")
    print(f"Opponent pool: {len(pool)} agents (trained + noisy + random)")
    print(f"Exploration noise: {EXPL_NOISE}")
    print("="*60 + "\n", flush=True)
    
    episode = 0
    total_steps = 0
    stats = {"wins": 0, "losses": 0, "draws": 0}
    recent_stats = {"wins": 0, "losses": 0, "draws": 0}
    
    # Track per-category stats
    cat_stats = {}
    
    while episode < MAX_TIMESTEPS:
        # Pick opponent uniformly from the pool
        chosen = np.random.choice(pool)
        opponent = chosen["agent"]
        opp_name = chosen["name"]
        opp_cat = chosen["category"]
        
        state, _ = env.reset()
        play_as_red = np.random.choice([True, False])
        
        # Store trajectory for end-of-episode reward assignment
        trajectory = []
        
        step = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            total_steps += 1
            step += 1
            
            if play_as_red:
                obs_agent = np.array(state)
                obs_opp = env.unwrapped.obs_agent_two()
            else:
                obs_agent = env.unwrapped.obs_agent_two()
                obs_opp = np.array(state)
            
            action_agent = (
                agent.select_action(obs_agent) +
                np.random.normal(0, max_action * EXPL_NOISE, size=4)
            ).clip(-max_action, max_action)
            
            action_opp = opponent.select_action(obs_opp)
            
            if play_as_red:
                action_env = np.hstack([action_agent, action_opp])
            else:
                action_env = np.hstack([action_opp, action_agent])
            
            next_state, reward, done, truncated, info = env.step(action_env)
            
            if play_as_red:
                next_obs_agent = np.array(next_state)
            else:
                next_obs_agent = env.unwrapped.obs_agent_two()
            
            # Store transition (reward assigned at end)
            trajectory.append((obs_agent, action_agent, next_obs_agent, done or truncated))
            
            state = next_state
        
        # Determine outcome
        winner = info.get("winner", 0)
        if play_as_red:
            agent_won = (winner == 1)
            agent_lost = (winner == -1)
        else:
            agent_won = (winner == -1)
            agent_lost = (winner == 1)
        
        # Compute sparse reward
        terminal_reward = compute_sparse_reward(winner, agent_won, agent_lost, True)
        
        # Add all transitions to buffer
        # Only the LAST transition gets the terminal reward
        for i, (obs, act, next_obs, d) in enumerate(trajectory):
            if i == len(trajectory) - 1:
                buffer.add(obs, act, next_obs, terminal_reward, d)
            else:
                buffer.add(obs, act, next_obs, 0.0, False)
        
        # Train after each episode (more updates for sparse rewards)
        if buffer.size > START_TIMESTEPS:
            n_updates = 10  # Multiple gradient steps per episode
            for _ in range(n_updates):
                agent.train(buffer, BATCH_SIZE)
        
        # Update stats
        if winner == 0:
            stats["draws"] += 1
            recent_stats["draws"] += 1
            outcome = "D"
        elif agent_won:
            stats["wins"] += 1
            recent_stats["wins"] += 1
            outcome = "W"
        else:
            stats["losses"] += 1
            recent_stats["losses"] += 1
            outcome = "L"
        
        # Per-category stats
        if opp_cat not in cat_stats:
            cat_stats[opp_cat] = {"wins": 0, "losses": 0, "draws": 0}
        if winner == 0:
            cat_stats[opp_cat]["draws"] += 1
        elif agent_won:
            cat_stats[opp_cat]["wins"] += 1
        else:
            cat_stats[opp_cat]["losses"] += 1
        
        episode += 1
        
        if episode % 10 == 0:
            total = stats["wins"] + stats["losses"] + stats["draws"]
            wr = stats["wins"] / total * 100 if total > 0 else 0
            dr = stats["draws"] / total * 100 if total > 0 else 0
            print(
                f"Ep {episode} | {opp_cat[:6]:6s}:{opp_name[:12]:12s} | {outcome} | "
                f"W:{wr:.0f}% D:{dr:.0f}%",
                flush=True
            )
        
        # Rolling stats + per-category breakdown
        if episode % 1000 == 0:
            r_total = recent_stats["wins"] + recent_stats["losses"] + recent_stats["draws"]
            if r_total > 0:
                r_wr = recent_stats["wins"] / r_total * 100
                r_dr = recent_stats["draws"] / r_total * 100
                print(f"\n{'='*50}")
                print(f"ROLLING 1k STATS: W:{r_wr:.1f}% D:{r_dr:.1f}%")
                print(f"Per-category breakdown:")
                for cat, cs in sorted(cat_stats.items()):
                    ct = cs["wins"] + cs["losses"] + cs["draws"]
                    if ct > 0:
                        cwr = cs["wins"] / ct * 100
                        print(f"  {cat:10s}: {cwr:.0f}% win ({ct} games)")
                print(f"{'='*50}\n", flush=True)
            recent_stats = {"wins": 0, "losses": 0, "draws": 0}
            cat_stats = {}  # Reset per-category too
        
        # Snapshots (add self to pool for self-play diversity)
        if episode % SNAPSHOT_INTERVAL == 0:
            snap = TD3(state_dim, action_dim, max_action, device="cpu")
            snap.actor.load_state_dict(agent.actor.state_dict())
            wrapper = FrozenAgentWrapper(snap)
            pool.append({"name": f"self_v{episode}", "agent": wrapper, "category": "self_play"})
            
            # Also add a noisy version of ourselves
            noisy_self = NoisyAgentWrapper(wrapper, noise_level=0.2, max_action=max_action)
            pool.append({"name": f"self_noisy_v{episode}", "agent": noisy_self, "category": "noisy"})
            
            # Keep pool manageable
            if len(pool) > 60:
                # Keep all non-self-play agents + last 10 self-play snapshots
                non_self = [p for p in pool if p["category"] not in ("self_play", "noisy") or not p["name"].startswith("self")]
                self_agents = [p for p in pool if p["name"].startswith("self")]
                pool = non_self + self_agents[-10:]
            
            print(f">> Snapshot saved. Pool: {len(pool)} agents", flush=True)
        
        # Save
        if episode % SAVE_FREQ == 0:
            agent.save(f"{SAVE_DIR}/generalist")
            print(f"--- Saved at Episode {episode} ---", flush=True)
    
    print("\n" + "="*60)
    print("Training complete", flush=True)
    print(f"Final: W:{stats['wins']} L:{stats['losses']} D:{stats['draws']}")
    print("="*60)


if __name__ == "__main__":
    train_track_e()
