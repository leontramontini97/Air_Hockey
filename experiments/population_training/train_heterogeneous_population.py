"""
TD3 training: heterogeneous opponent pool.

Trains a TD3 agent against a mixed opponent distribution (basic opponents, external
agents, snapshots, and noisy/twitchy/random wrappers) to improve generalization.
"""

import os
import sys
import torch
import numpy as np
import hockey.hockey_env as h_env
import json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from agents.td3 import TD3
from agents.memory import ReplayBuffer

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device.upper()}", flush=True)

MAX_TIMESTEPS = 2000000
START_TIMESTEPS = 5000
BATCH_SIZE = 256
DISCOUNT = 0.99
TAU = 0.005
EXPL_NOISE = 0.10
SAVE_DIR = "models_track_f"
TRAIN_FREQ = 4
SAVE_FREQ = 500
MAX_EPISODE_STEPS = 250
SNAPSHOT_INTERVAL = 1500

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
        return np.clip(base_action + noise, -self.max_action, self.max_action)

class TwitchyAgentWrapper:
    def __init__(self, agent, twitch_prob=0.3, max_action=1.0):
        self.agent = agent
        self.twitch_prob = twitch_prob
        self.max_action = max_action
    def select_action(self, obs):
        if np.random.rand() < self.twitch_prob:
            return np.random.uniform(-self.max_action, self.max_action, size=4)
        return self.agent.select_action(obs)

class RandomAgentWrapper:
    def __init__(self, action_dim=4, max_action=1.0):
        self.action_dim = action_dim
        self.max_action = max_action
    def select_action(self, obs):
        return np.random.uniform(-self.max_action, self.max_action, size=self.action_dim)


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


def train_track_f():
    env = h_env.HockeyEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = 4
    max_action = float(env.action_space.high[0])
    
    champion_a = TD3(state_dim, action_dim, max_action, device=device)
    champion_b = TD3(state_dim, action_dim, max_action, device=device)
    
    loaded_a = False
    for path in ["models/final/track_c_sparse_winner/sparse_winner", "models/archived/antidraw_v1/defender"]:
        if os.path.exists(path + "_actor"):
            try:
                champion_a.load(path)
                print(f"Champion A loaded from {path}", flush=True)
                loaded_a = True
                break
            except:
                pass
    if not loaded_a:
        print("Warning: no Track C model found for Champion A", flush=True)
    
    loaded_b = False
    for path in ["models/final/track_e_generalist/generalist", "models/archived/antidraw_v1/defender"]:
        if os.path.exists(path + "_actor"):
            try:
                champion_b.load(path)
                print(f"Champion B loaded from {path}", flush=True)
                loaded_b = True
                break
            except:
                pass
    if not loaded_b:
        print("Warning: no Track E model found for Champion B", flush=True)
    
    buffer_a = ReplayBuffer(state_dim, action_dim, device=device)
    buffer_b = ReplayBuffer(state_dim, action_dim, device=device)
    
    pool = []
    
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
    
    w = load_td3_snapshot("models/specialists/track_b_defender/defender", "trackb_defender")
    if w: trained_agents.append(w)
    w = load_td3_snapshot("models/final/track_c_sparse_winner/sparse_winner", "trackc_sparse")
    if w: trained_agents.append(w)
    w = load_td3_snapshot("models/specialists/track_d_defender_v2/defender", "trackd_defender")
    if w: trained_agents.append(w)
    w = load_td3_snapshot("models/final/track_e_generalist/generalist", "tracke_generalist")
    if w: trained_agents.append(w)
    
    for base_agent in trained_agents:
        noisy_light = NoisyAgentWrapper(base_agent, noise_level=0.15, max_action=max_action)
        pool.append({"name": f"noisy_light_{len(pool)}", "agent": noisy_light, "category": "noisy"})
        noisy_heavy = NoisyAgentWrapper(base_agent, noise_level=0.4, max_action=max_action)
        pool.append({"name": f"noisy_heavy_{len(pool)}", "agent": noisy_heavy, "category": "noisy"})
    
    for base_agent in trained_agents[:6]:
        twitchy = TwitchyAgentWrapper(base_agent, twitch_prob=0.25, max_action=max_action)
        pool.append({"name": f"twitchy_{len(pool)}", "agent": twitchy, "category": "twitchy"})
    
    for i in range(3):
        pool.append({"name": f"random_{i}", "agent": RandomAgentWrapper(), "category": "random"})
    
    try:
        klingspor = KlingsporWrapper()
        pool.append({"name": "klingspor", "agent": klingspor, "category": "external"})
        pool.append({"name": "klingspor_noisy", "agent": NoisyAgentWrapper(klingspor, 0.2, max_action), "category": "noisy"})
        print("Loaded [external] klingspor (+noisy)", flush=True)
    except Exception as e:
        print(f"Warning: klingspor unavailable ({e})", flush=True)
    
    pool.append({"name": "strong_basic", "agent": BasicOpponentWrapper(weak=False), "category": "basic"})
    pool.append({"name": "weak_basic", "agent": BasicOpponentWrapper(weak=True), "category": "basic"})
    
    categories = {}
    for p in pool:
        cat = p["category"]
        categories[cat] = categories.get(cat, 0) + 1
    
    print(f"Opponent pool size: {len(pool)}", flush=True)

    stats_a = {"wins": 0, "losses": 0, "draws": 0}
    stats_b = {"wins": 0, "losses": 0, "draws": 0}
    recent_a = {"wins": 0, "losses": 0, "draws": 0}
    recent_b = {"wins": 0, "losses": 0, "draws": 0}
    
    frozen_a = FrozenAgentWrapper(champion_a)
    frozen_b = FrozenAgentWrapper(champion_b)
    
    episode = 0
    total_steps = 0
    
    while episode < MAX_TIMESTEPS:
        for turn, (active_agent, active_buffer, active_stats, active_recent, active_name, 
                    rival_frozen, rival_name) in enumerate([
            (champion_a, buffer_a, stats_a, recent_a, "ChampA",
             frozen_b, "ChampB_frozen"),
            (champion_b, buffer_b, stats_b, recent_b, "ChampB",
             frozen_a, "ChampA_frozen"),
        ]):
            rand = np.random.rand()
            if rand < 0.30:
                opponent = rival_frozen
                opp_name = rival_name
                opp_cat = "rival"
            else:
                chosen = np.random.choice(pool)
                opponent = chosen["agent"]
                opp_name = chosen["name"]
                opp_cat = chosen["category"]
            
            state, _ = env.reset()
            play_as_red = np.random.choice([True, False])
            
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
                    active_agent.select_action(obs_agent) +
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
                
                trajectory.append((obs_agent, action_agent, next_obs_agent, done or truncated))
                state = next_state
            
            winner = info.get("winner", 0)
            if play_as_red:
                agent_won = (winner == 1)
                agent_lost = (winner == -1)
            else:
                agent_won = (winner == -1)
                agent_lost = (winner == 1)
            
            terminal_reward = compute_sparse_reward(winner, agent_won, agent_lost, True)
            
            for i, (obs, act, next_obs, d) in enumerate(trajectory):
                if i == len(trajectory) - 1:
                    active_buffer.add(obs, act, next_obs, terminal_reward, d)
                else:
                    active_buffer.add(obs, act, next_obs, 0.0, False)
            
            if active_buffer.size > START_TIMESTEPS:
                for _ in range(10):
                    active_agent.train(active_buffer, BATCH_SIZE)
            
            if winner == 0:
                active_stats["draws"] += 1
                active_recent["draws"] += 1
                outcome = "D"
            elif agent_won:
                active_stats["wins"] += 1
                active_recent["wins"] += 1
                outcome = "W"
            else:
                active_stats["losses"] += 1
                active_recent["losses"] += 1
                outcome = "L"
        
        episode += 1
        
        if episode % 10 == 0:
            t_a = stats_a["wins"] + stats_a["losses"] + stats_a["draws"]
            t_b = stats_b["wins"] + stats_b["losses"] + stats_b["draws"]
            wr_a = stats_a["wins"] / t_a * 100 if t_a > 0 else 0
            wr_b = stats_b["wins"] / t_b * 100 if t_b > 0 else 0
            print(
                f"Ep {episode} | "
                f"A(sparse): W:{wr_a:.0f}% | "
                f"B(generalist): W:{wr_b:.0f}%",
                flush=True
            )
        
        if episode % 1000 == 0:
            for name, recent in [("ChampA", recent_a), ("ChampB", recent_b)]:
                rt = recent["wins"] + recent["losses"] + recent["draws"]
                if rt > 0:
                    rwr = recent["wins"] / rt * 100
                    rdr = recent["draws"] / rt * 100
                    print(f"  {name} (last 1k): W:{rwr:.1f}% D:{rdr:.1f}%")
            print("", flush=True)
            recent_a = {"wins": 0, "losses": 0, "draws": 0}
            recent_b = {"wins": 0, "losses": 0, "draws": 0}
        
        if episode % SNAPSHOT_INTERVAL == 0:
            frozen_a = FrozenAgentWrapper(champion_a)
            frozen_b = FrozenAgentWrapper(champion_b)
            
            snap_a = TD3(state_dim, action_dim, max_action, device="cpu")
            snap_a.actor.load_state_dict(champion_a.actor.state_dict())
            pool.append({"name": f"champA_v{episode}", "agent": FrozenAgentWrapper(snap_a), "category": "self_play"})
            
            snap_b = TD3(state_dim, action_dim, max_action, device="cpu")
            snap_b.actor.load_state_dict(champion_b.actor.state_dict())
            pool.append({"name": f"champB_v{episode}", "agent": FrozenAgentWrapper(snap_b), "category": "self_play"})
            
            pool.append({"name": f"champA_noisy_v{episode}", 
                         "agent": NoisyAgentWrapper(FrozenAgentWrapper(snap_a), 0.2, max_action), 
                         "category": "noisy"})
            pool.append({"name": f"champB_noisy_v{episode}", 
                         "agent": NoisyAgentWrapper(FrozenAgentWrapper(snap_b), 0.2, max_action), 
                         "category": "noisy"})
            
            if len(pool) > 80:
                non_self = [p for p in pool if not p["name"].startswith("champ")]
                self_agents = [p for p in pool if p["name"].startswith("champ")]
                pool = non_self + self_agents[-16:]
            
            print(f"Snapshots updated. Pool size: {len(pool)}", flush=True)
        
        if episode % SAVE_FREQ == 0:
            champion_a.save(f"{SAVE_DIR}/champion_a")
            champion_b.save(f"{SAVE_DIR}/champion_b")
            print(f"Saved at ep {episode}", flush=True)
    
    print(f"Champion A: W:{stats_a['wins']} L:{stats_a['losses']} D:{stats_a['draws']}", flush=True)
    print(f"Champion B: W:{stats_b['wins']} L:{stats_b['losses']} D:{stats_b['draws']}", flush=True)


if __name__ == "__main__":
    train_track_f()
