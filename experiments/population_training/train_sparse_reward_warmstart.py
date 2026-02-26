"""
TD3 training: sparse reward warm-start.

Loads a shaped-reward checkpoint (defender) and continues training
with sparse win/loss rewards in Hockey-v0.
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
LR = 3e-4
EXPL_NOISE = 0.15
SAVE_DIR = "models/final/track_c_sparse_winner"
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


def compute_sparse_reward(winner, agent_won, agent_lost):
    if agent_won:
        return 10.0
    elif agent_lost:
        return -10.0
    elif winner == 0:  # DRAW
        return -5.0  # Still punish stalemates
    else:
        return 0.0  # Nothing during episode


def train_track_c():
    env = h_env.HockeyEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = 4
    max_action = float(env.action_space.high[0])
    
    # Single agent
    agent = TD3(state_dim, action_dim, max_action, device=device)
    
    # Load from best available
    for path in ["models/specialists/track_b_defender/defender", "models/archived/antidraw_v1/defender", "models/archived/league_cluster/defender"]:
        if os.path.exists(path + "_actor"):
            try:
                agent.load(path)
                print(f"Loaded weights from {path}")
                break
            except:
                pass
    
    buffer = ReplayBuffer(state_dim, action_dim, device=device)
    
    # Opponents (only basic - Klingspor goes in snapshot pool)
    opponents = {}
    opponents["strong"] = BasicOpponentWrapper(weak=False)
    opponents["weak"] = BasicOpponentWrapper(weak=True)
    print("- Basic opponents loaded")
    
    # Snapshot pool - PRE-LOAD from existing models!
    snapshots = []
    
    def load_snapshot(path, name):
        if os.path.exists(path + "_actor"):
            try:
                snap = TD3(state_dim, action_dim, max_action, device="cpu")
                snap.load(path)
                snapshots.append({"name": name, "agent": FrozenAgentWrapper(snap)})
                print(f"  Pre-loaded: {name}")
                return True
            except:
                pass
        return False
    
    print("Pre-loading snapshots for self-play...")
    load_snapshot("models/archived/antidraw_v1/defender", "v1_defender")
    load_snapshot("models/archived/antidraw_v1/killer", "v1_killer")
    load_snapshot("models/archived/antidraw_v1/striker", "v1_striker")
    load_snapshot("models/archived/antidraw_v2/defender", "v2_defender")
    load_snapshot("models/archived/antidraw_v2/killer", "v2_killer")
    load_snapshot("models/archived/antidraw_v3/defender", "v3_defender")
    load_snapshot("models/archived/league_cluster/defender", "cluster_defender")
    load_snapshot("models/archived/league_cluster/killer", "cluster_killer")
    
    # Add Klingspor to pool (just another opponent)
    try:
        klingspor = KlingsporWrapper()
        snapshots.append({"name": "klingspor", "agent": klingspor})
        print("  Pre-loaded: klingspor")
    except Exception as e:
        print(f"  Klingspor failed: {e}")
    
    print(f"  Total snapshots: {len(snapshots)}")
    
    print("\n" + "="*60)
    print("Training: sparse warm-start", flush=True)
    print("="*60)
    print("Reward: +10 win, -10 loss, -5 draw, 0 everything else")
    print("No shaping - agent discovers its own strategy")
    print("Self-play: 60% | Klingspor: 15% | Basic: 25%")
    print("="*60 + "\n", flush=True)
    
    episode = 0
    total_steps = 0
    stats = {"wins": 0, "losses": 0, "draws": 0}
    
    while episode < MAX_TIMESTEPS:
        # Pick opponent - 70% POOL (includes Klingspor), 30% Basic
        rand = np.random.rand()
        if rand < 0.70 and snapshots:
            # 70% pool (self-play + Klingspor)
            snap = np.random.choice(snapshots)
            opponent, opp_name = snap["agent"], snap["name"]
        elif rand < 0.85:
            # 15% Strong Basic
            opponent, opp_name = opponents["strong"], "strong"
        else:
            # 15% Weak Basic
            opponent, opp_name = opponents["weak"], "weak"
        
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
            
            # Store transition (reward will be assigned at end)
            trajectory.append((obs_agent, action_agent, next_obs_agent, done))
            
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
        terminal_reward = compute_sparse_reward(winner, agent_won, agent_lost)
        
        # Add all transitions to buffer
        # Only the LAST transition gets the reward, others get 0
        for i, (obs, act, next_obs, d) in enumerate(trajectory):
            if i == len(trajectory) - 1:
                buffer.add(obs, act, next_obs, terminal_reward, d)
            else:
                buffer.add(obs, act, next_obs, 0.0, False)
        
        # Train after each episode
        if buffer.size > START_TIMESTEPS:
            for _ in range(10):  # More updates per episode for sparse rewards
                agent.train(buffer, BATCH_SIZE)
        
        # Update stats
        if winner == 0:
            stats["draws"] += 1
            outcome = "D"
        elif agent_won:
            stats["wins"] += 1
            outcome = "W"
        else:
            stats["losses"] += 1
            outcome = "L"
        
        episode += 1
        
        if episode % 10 == 0:
            total = stats["wins"] + stats["losses"] + stats["draws"]
            wr = stats["wins"] / total * 100 if total > 0 else 0
            dr = stats["draws"] / total * 100 if total > 0 else 0
            print(f"Ep {episode} | Opp: {opp_name[:8]} | {outcome} | W:{wr:.0f}% D:{dr:.0f}%", flush=True)
        
        # Snapshots
        if episode % SNAPSHOT_INTERVAL == 0:
            snap = TD3(state_dim, action_dim, max_action, device="cpu")
            snap.actor.load_state_dict(agent.actor.state_dict())
            snapshots.append({"name": f"sparse_v{episode}", "agent": FrozenAgentWrapper(snap)})
            if len(snapshots) > 15:
                snapshots = snapshots[-15:]
            print(f">> Snapshot saved. Pool: {len(snapshots)}", flush=True)
        
        # Save
        if episode % SAVE_FREQ == 0:
            agent.save(f"{SAVE_DIR}/sparse_winner")
            print(f"--- Saved at Episode {episode} ---", flush=True)
    
    print("\n" + "="*60)
    print("Training complete", flush=True)
    print(f"Final: W:{stats['wins']} L:{stats['losses']} D:{stats['draws']}")
    print("="*60)


if __name__ == "__main__":
    train_track_c()
