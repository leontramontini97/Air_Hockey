"""
TD3 training: role-conditioned defender (v2).

Trains a defensive specialist with role-conditioned rewards and a curriculum
designed to reduce draws and improve stability against strong opponents.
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
EXPL_NOISE_START = 0.15
EXPL_NOISE_END = 0.05
SAVE_DIR = "models/specialists/track_d_defender_v2"
TRAIN_FREQ = 4
SAVE_FREQ = 500
MAX_EPISODE_STEPS = 250
SNAPSHOT_INTERVAL = 1000

os.makedirs(SAVE_DIR, exist_ok=True)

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


def compute_defender_v2_reward(
    info_agent, obs_agent, next_obs_agent,
    winner, agent_won, agent_lost,
    step_in_episode, play_as_red,
    had_defensive_touch_this_ep
):
    reward = 0.0

    if agent_won:
        reward += 10.0
        time_bonus = (MAX_EPISODE_STEPS - step_in_episode) / MAX_EPISODE_STEPS * 3.0
        reward += time_bonus
        if had_defensive_touch_this_ep:
            reward += 3.0
    elif agent_lost:
        reward -= 10.0
    elif winner == 0:
        reward -= 4.0
        if had_defensive_touch_this_ep:
            reward -= 1.0
    
    player_x = obs_agent[0] if play_as_red else -obs_agent[0]
    
    if player_x < -2.0:
        reward += 0.1
    elif player_x < 0:
        reward += 0.05
    else:
        puck_pos = obs_agent[12:14]
        player_pos = obs_agent[0:2]
        dist_to_puck = np.linalg.norm(player_pos - puck_pos)
        if dist_to_puck > 2.0:
            reward -= 0.1
    
    touched = info_agent.get("reward_touch_puck", 0) > 0
    if touched:
        puck_x = obs_agent[12] if play_as_red else -obs_agent[12]
        puck_vel_x = obs_agent[14] if play_as_red else -obs_agent[14]
        
        if puck_x < 0 and puck_vel_x > 0.5:
            reward += 3.0
        elif puck_x < 0:
            reward += 1.5
        else:
            reward += 0.8
    
    puck_direction = info_agent.get("reward_puck_direction", 0)
    if puck_direction > 0:
        reward += puck_direction * 2.5
    
    puck_vel = obs_agent[14:16]
    puck_vel_x = puck_vel[0] if play_as_red else -puck_vel[0]
    if touched and puck_vel_x < -1.0:
        reward += 2.0
    
    if step_in_episode > 200:
        puck_x = obs_agent[12] if play_as_red else -obs_agent[12]
        puck_vel_x_fwd = obs_agent[14] if play_as_red else -obs_agent[14]
        
        if puck_x > 2.0:
            reward += 0.3
        if touched and puck_x > 0:
            reward += 0.5
        if puck_vel_x_fwd > 2.0:
            reward += 0.4
    
    player_pos = obs_agent[0:2]
    puck_pos = obs_agent[12:14]
    dist_to_puck = np.linalg.norm(player_pos - puck_pos)
    puck_x = obs_agent[12] if play_as_red else -obs_agent[12]
    
    if puck_x < 0 and dist_to_puck < 3.0:
        reward += 0.1 * (3.0 - dist_to_puck) / 3.0
    
    return reward


def train_track_d():
    env = h_env.HockeyEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = 4
    max_action = float(env.action_space.high[0])
    
    defender = TD3(state_dim, action_dim, max_action, device=device)
    
    loaded = False
    for path in [
        "models/archived/antidraw_v1/defender",
        "models/archived/antidraw_v2/defender",
        "models/specialists/track_b_defender/defender",
        "models/archived/antidraw_v3/defender",
        "models/archived/league_cluster/defender",
    ]:
        if os.path.exists(path + "_actor"):
            try:
                defender.load(path)
                print(f"Loaded starting weights from {path}", flush=True)
                loaded = True
                break
            except:
                pass
    
    if not loaded:
        print("Warning: no pre-trained defender found; training from scratch", flush=True)
    
    buffer = ReplayBuffer(state_dim, action_dim, device=device)
    
    opponents = {}
    opponents["strong"] = BasicOpponentWrapper(weak=False)
    opponents["weak"] = BasicOpponentWrapper(weak=True)
    
    snapshots = []
    
    def load_snapshot(path, name):
        if os.path.exists(path + "_actor"):
            try:
                snap = TD3(state_dim, action_dim, max_action, device="cpu")
                snap.load(path)
                snapshots.append({"name": name, "agent": FrozenAgentWrapper(snap)})
                print(f"Pre-loaded: {name}", flush=True)
                return True
            except:
                pass
        return False
    
    print("Pre-loading opponent pool...", flush=True)
    
    # v1 models
    load_snapshot("models/archived/antidraw_v1/defender", "v1_defender")
    load_snapshot("models/archived/antidraw_v1/killer", "v1_killer")
    load_snapshot("models/archived/antidraw_v1/striker", "v1_striker")
    
    # v2 models
    load_snapshot("models/archived/antidraw_v2/defender", "v2_defender")
    load_snapshot("models/archived/antidraw_v2/killer", "v2_killer")
    load_snapshot("models/archived/antidraw_v2/striker", "v2_striker")
    
    # v3 models
    load_snapshot("models/archived/antidraw_v3/defender", "v3_defender")
    load_snapshot("models/archived/antidraw_v3/killer", "v3_killer")
    load_snapshot("models/archived/antidraw_v3/striker", "v3_striker")
    
    # Cluster models
    load_snapshot("models/archived/league_cluster/defender", "cluster_defender")
    load_snapshot("models/archived/league_cluster/killer", "cluster_killer")
    
    # Track B & C models
    load_snapshot("models/specialists/track_b_defender/defender", "trackb_defender")
    load_snapshot("models/final/track_c_sparse_winner/sparse_winner", "trackc_sparse")
    
    # Klingspor (the benchmark)
    try:
        klingspor = KlingsporWrapper()
        snapshots.append({"name": "klingspor", "agent": klingspor})
        print("  ✓ Pre-loaded: klingspor")
    except Exception as e:
        print(f"  ✗ Klingspor failed: {e}")
    
    print(f"\n  Total opponent pool: {len(snapshots)} agents")
    
    print("\n" + "="*60)
    print("Training: defender v2", flush=True)
    print("="*60)
    print("Foundation: v1 Defender (77% vs Strong Basic, 50% vs Klingspor)")
    print("New: Counter-attack bonus, endgame finishing, adaptive exploration")
    print(f"Self-play: 80% | Basic: 20%")
    print(f"Exploration: {EXPL_NOISE_START} → {EXPL_NOISE_END} (decay)")
    print("="*60 + "\n", flush=True)
    
    episode = 0
    total_steps = 0
    stats = {"wins": 0, "losses": 0, "draws": 0}
    recent_stats = {"wins": 0, "losses": 0, "draws": 0}  # Rolling window
    
    while episode < MAX_TIMESTEPS:
        # ADAPTIVE EXPLORATION: decay noise over training
        progress = min(episode / 500000, 1.0)  # Linear decay over 500k episodes
        expl_noise = EXPL_NOISE_START - (EXPL_NOISE_START - EXPL_NOISE_END) * progress
        
        # Pick opponent — 80% POOL, 20% Basic
        rand = np.random.rand()
        if rand < 0.80 and snapshots:
            snap = np.random.choice(snapshots)
            opponent, opp_name = snap["agent"], snap["name"]
        elif rand < 0.90:
            opponent, opp_name = opponents["strong"], "strong"
        else:
            opponent, opp_name = opponents["weak"], "weak"
        
        state, _ = env.reset()
        play_as_red = np.random.choice([True, False])
        
        episode_reward = 0
        step = 0
        done = False
        truncated = False
        had_defensive_touch = False  # Track counter-attack pattern
        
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
                defender.select_action(obs_agent) + 
                np.random.normal(0, max_action * expl_noise, size=4)
            ).clip(-max_action, max_action)
            
            action_opp = opponent.select_action(obs_opp)
            
            if play_as_red:
                action_env = np.hstack([action_agent, action_opp])
            else:
                action_env = np.hstack([action_opp, action_agent])
            
            next_state, reward, done, truncated, info = env.step(action_env)
            
            if play_as_red:
                info_agent = info
                next_obs_agent = np.array(next_state)
            else:
                info_agent = env.unwrapped.get_info_agent_two()
                next_obs_agent = env.unwrapped.obs_agent_two()
            
            # Track defensive touches (for counter-attack bonus)
            touched = info_agent.get("reward_touch_puck", 0) > 0
            if touched:
                puck_x = obs_agent[12] if play_as_red else -obs_agent[12]
                if puck_x < 0:
                    had_defensive_touch = True
            
            winner = info.get("winner", 0)
            if play_as_red:
                agent_won = (winner == 1)
                agent_lost = (winner == -1)
            else:
                agent_won = (winner == -1)
                agent_lost = (winner == 1)
            
            shaped_reward = compute_defender_v2_reward(
                info_agent, obs_agent, next_obs_agent,
                winner, agent_won, agent_lost,
                step, play_as_red,
                had_defensive_touch
            )
            
            buffer.add(obs_agent, action_agent, next_obs_agent, shaped_reward, done)
            
            if buffer.size > START_TIMESTEPS and total_steps % TRAIN_FREQ == 0:
                defender.train(buffer, BATCH_SIZE)
            
            state = next_state
            episode_reward += shaped_reward
        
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
        
        episode += 1
        
        if episode % 10 == 0:
            total = stats["wins"] + stats["losses"] + stats["draws"]
            wr = stats["wins"] / total * 100 if total > 0 else 0
            dr = stats["draws"] / total * 100 if total > 0 else 0
            print(
                f"Ep {episode} | Opp: {opp_name[:10]:10s} | {outcome} | "
                f"W:{wr:.0f}% D:{dr:.0f}% | noise:{expl_noise:.3f}",
                flush=True
            )
        
        # Rolling stats (reset every 1000 episodes)
        if episode % 1000 == 0:
            r_total = recent_stats["wins"] + recent_stats["losses"] + recent_stats["draws"]
            if r_total > 0:
                r_wr = recent_stats["wins"] / r_total * 100
                r_dr = recent_stats["draws"] / r_total * 100
                print(f"\n>>> ROLLING 1k STATS: W:{r_wr:.1f}% D:{r_dr:.1f}% (last 1000 ep)\n", flush=True)
            recent_stats = {"wins": 0, "losses": 0, "draws": 0}
        
        # Snapshots
        if episode % SNAPSHOT_INTERVAL == 0:
            snap = TD3(state_dim, action_dim, max_action, device="cpu")
            snap.actor.load_state_dict(defender.actor.state_dict())
            snapshots.append({"name": f"def_d_v{episode}", "agent": FrozenAgentWrapper(snap)})
            if len(snapshots) > 20:
                # Keep first 13 (pre-loaded) + last 7 snapshots
                snapshots = snapshots[:13] + snapshots[-7:]
            print(f">> Snapshot saved. Pool: {len(snapshots)}", flush=True)
        
        # Save
        if episode % SAVE_FREQ == 0:
            defender.save(f"{SAVE_DIR}/defender")
            print(f"--- Saved at Episode {episode} ---", flush=True)
    
    print("\n" + "="*60)
    print("Training complete", flush=True)
    print(f"Final: W:{stats['wins']} L:{stats['losses']} D:{stats['draws']}")
    print("="*60)


if __name__ == "__main__":
    train_track_d()
