"""
incorporating perturbations.

Adds noise to observations/actions and simulates small action delays during
training to improve robustness under stochastic opponents and imperfect control.
"""

import os
import sys
import torch
import numpy as np
import hockey.hockey_env as h_env
import json
import pickle

# Allow importing from project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from agents.td3 import TD3
from agents.memory import ReplayBuffer

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device.upper()}", flush=True)

ENV_NAME = "Hockey-v0"
SEED = 42
MAX_TIMESTEPS = 2000000  
START_TIMESTEPS = 5000
BATCH_SIZE = 256
DISCOUNT = 0.99
TAU = 0.005
LR = 3e-4
EXPL_NOISE = 0.1
SAVE_DIR = "models/archived/antidraw_v3"
TRAIN_FREQ = 4
SAVE_FREQ = 500
MAX_EPISODE_STEPS = 250
SNAPSHOT_INTERVAL = 1000

OBS_NOISE_STD = 0.02
ACTION_NOISE_STD = 0.05
ACTION_DELAY_PROB = 0.3
MAX_ACTION_DELAY = 2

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

# Basic Opponent Wrapper
class BasicOpponentWrapper:
    def __init__(self, weak=True):
        self.weak = weak
        self.opponent = h_env.BasicOpponent(weak=weak)
    
    def select_action(self, obs):
        return self.opponent.act(obs)

# Frozen Agent Wrapper
class FrozenAgentWrapper:
    def __init__(self, agent):
        self.agent = agent
    def select_action(self, state):
        return self.agent.select_action(state)


def add_observation_noise(obs, noise_std=OBS_NOISE_STD):
    """
    Add Gaussian noise to observation to simulate sensor inaccuracies.
    This makes the agent robust to slight state estimation errors.
    """
    if noise_std <= 0:
        return obs
    noise = np.random.normal(0, noise_std, size=obs.shape)
    return obs + noise


def add_action_noise(action, noise_std=ACTION_NOISE_STD, max_action=1.0):
    """
    Add noise to executed action to simulate motor imprecision.
    This forces the agent to be robust to slight action errors.
    """
    if noise_std <= 0:
        return action
    noise = np.random.normal(0, noise_std, size=action.shape)
    noisy_action = action + noise
    return np.clip(noisy_action, -max_action, max_action)


class ActionDelayBuffer:
    """
    Simulates random action delay (1-2 frames) to force predictive behavior.
    The agent must learn to act under noisy observations and delayed control.
    """
    def __init__(self, action_dim, max_delay=MAX_ACTION_DELAY, delay_prob=ACTION_DELAY_PROB):
        self.action_dim = action_dim
        self.max_delay = max_delay
        self.delay_prob = delay_prob
        self.buffer = []
        self.current_delay = 0
        self._reset_delay()
    
    def _reset_delay(self):
        """Randomly set delay for this episode."""
        if np.random.rand() < self.delay_prob:
            self.current_delay = np.random.randint(1, self.max_delay + 1)
        else:
            self.current_delay = 0
        self.buffer = [np.zeros(self.action_dim) for _ in range(self.current_delay)]
    
    def delay_action(self, action):
        """Apply delay: return old action, store new one."""
        if self.current_delay == 0:
            return action
        
        # Return oldest action, add new one to buffer
        delayed_action = self.buffer.pop(0)
        self.buffer.append(action.copy())
        return delayed_action
    
    def reset(self):
        """Reset for new episode."""
        self._reset_delay()

def compute_shaped_reward(
    agent_type,  
    info_agent, 
    obs_agent, 
    next_obs_agent,
    winner, 
    agent_won, 
    agent_lost,
    step_in_episode,
    total_touches_us,
    total_touches_opp,
    play_as_red,
    puck_start_x
):
    """
    Aggressive reward shaping to break the draw stalemate.
    Agent-specific bonuses for striker/defender roles.
    """
    reward = 0.0
    
   
    if agent_won:
        reward += 10.0
        
        time_bonus = (MAX_EPISODE_STEPS - step_in_episode) / MAX_EPISODE_STEPS * 5.0
        reward += time_bonus
        
       
        if agent_type == "striker":
            reward += 2.0
            
    elif agent_lost:
        reward -= 10.0
        
        
        if agent_type == "defender":
            reward -= 2.0
            
    elif winner == 0:
        
        reward -= 3.0  
        
     
        possession_advantage = total_touches_us - total_touches_opp
        if possession_advantage > 3:
            reward -= 2.0
        
     
        puck_x = next_obs_agent[12] if play_as_red else -next_obs_agent[12]
        if puck_x > 0:
            reward -= 1.5
            

        if agent_type == "defender":
            puck_start_adjusted = puck_start_x if play_as_red else -puck_start_x
            if puck_start_adjusted < 0:  
                reward += 2.0  
    
    
    urgency_factor = step_in_episode / MAX_EPISODE_STEPS
    if agent_type == "striker":
        reward -= 0.02 * urgency_factor 
    else:
        reward -= 0.01 * urgency_factor
    

    touched = info_agent.get("reward_touch_puck", 0) > 0
    if touched:
        base_touch = 1.5
        
        
        if agent_type == "defender":
            puck_x = obs_agent[12] if play_as_red else -obs_agent[12]
            if puck_x < 0:
                base_touch += 1.0
        
        reward += base_touch
    

    puck_direction = info_agent.get("reward_puck_direction", 0)
    
    if agent_type == "striker":
        reward += puck_direction * 5.0  
    elif agent_type == "defender":
        reward += puck_direction * 2.0  
    else:  
        reward += puck_direction * 4.0
    
   
    player_pos = obs_agent[0:2]
    puck_pos = obs_agent[12:14]
    distance_to_puck = np.linalg.norm(player_pos - puck_pos)
    
    if agent_type == "defender":
        
        puck_x = obs_agent[12] if play_as_red else -obs_agent[12]
        if puck_x < 0 and distance_to_puck < 3.0:
            reward += 0.15 * (3.0 - distance_to_puck) / 3.0
    else:
     
        if distance_to_puck < 3.0:
            reward += 0.1 * (3.0 - distance_to_puck) / 3.0
    
 
    puck_vel = obs_agent[14:16]
    puck_vel_x = puck_vel[0] if play_as_red else -puck_vel[0]
    
    if puck_vel_x > 1.0:
        if agent_type == "striker":
            reward += 0.5 * min(puck_vel_x, 5.0)  
        else:
            reward += 0.3 * min(puck_vel_x, 5.0)
    

    if step_in_episode > 200:
        puck_x = obs_agent[12] if play_as_red else -obs_agent[12]
        player_x = obs_agent[0] if play_as_red else -obs_agent[0]
        
        if agent_type != "defender":  
            if puck_x > 2.0:
                reward += 0.3
            if player_x > 0.0 and touched:
                reward += 0.4
        else: 
            if player_x < -2.0:  #n
                reward += 0.2
    

    if agent_type == "defender":
        player_x = obs_agent[0] if play_as_red else -obs_agent[0]
       
        if player_x < -3.0:
            reward += 0.05
    
    return reward


class AntiDrawLeague:
    def __init__(self, env):
        self.env = env
        self.state_dim = env.observation_space.shape[0]
        self.action_dim = 4
        self.max_action = float(env.action_space.high[0])
        self.device = device
        
        # Agents
        self.killer = TD3(self.state_dim, self.action_dim, self.max_action, device=self.device)
        self.striker = TD3(self.state_dim, self.action_dim, self.max_action, device=self.device)
        self.defender = TD3(self.state_dim, self.action_dim, self.max_action, device=self.device)
        
        # Load existing weights 
        self.load_best_available(self.killer, "killer")
        self.load_best_available(self.striker, "striker")
        self.load_best_available(self.defender, "defender")

        # Replay Buffers
        self.buffer_killer = ReplayBuffer(self.state_dim, self.action_dim, device=self.device)
        self.buffer_striker = ReplayBuffer(self.state_dim, self.action_dim, device=self.device)
        self.buffer_defender = ReplayBuffer(self.state_dim, self.action_dim, device=self.device)
        
    
        self.total_env_steps = 0
        

        self.opponents = {}
        self.snapshot_pool = []  
        self.episode_count = 0
        
        # Stats tracking
        self.stats = {
            "killer": {"wins": 0, "losses": 0, "draws": 0},
            "striker": {"wins": 0, "losses": 0, "draws": 0},
            "defender": {"wins": 0, "losses": 0, "draws": 0}
        }
        
        self.load_opponents()
        
    def load_best_available(self, agent, name):
        """Try to load from multiple sources in priority order."""
        paths = [
            f"models/archived/antidraw_v1/{name}",     
            f"models/archived/league_cluster/{name}", 
            f"models/archived/league_local/{name}",        
        ]
        for path in paths:
            if os.path.exists(path + "_actor"):
                try:
                    agent.load(path)
                    print(f"Loaded {name} from {path}")
                    return
                except Exception as e:
                    print(f"Failed to load {path}: {e}")
        print(f"Initializing {name} from scratch")

    def load_opponents(self):
        print("\nLoading Opponents...", flush=True)
        
        # (external benchmark)
        try:
            self.opponents["klingspor"] = KlingsporWrapper()
            print("- Klingspor Loaded")
        except Exception as e:
            print(f"- Klingspor FAILED: {e}")
        
        # Strong basic opponent
        try:
            self.opponents["strong"] = BasicOpponentWrapper(weak=False)
            print("- Strong Basic Loaded")
        except:
            pass
            
        # Weak basic 
        try:
            self.opponents["weak"] = BasicOpponentWrapper(weak=True)
            print("- Weak Basic Loaded")
        except:
            pass
        
        
        self.update_snapshots()
        
    def update_snapshots(self):
        """Create frozen snapshots of all agents for self-play."""
        
        def make_snapshot(agent, name):
            snap = TD3(self.state_dim, self.action_dim, self.max_action, device="cpu")
            snap.actor.load_state_dict(agent.actor.state_dict())
            return {"name": f"{name}_v{self.episode_count}", "agent": FrozenAgentWrapper(snap)}
        
        # Add new snapshots
        self.snapshot_pool.append(make_snapshot(self.killer, "killer"))
        self.snapshot_pool.append(make_snapshot(self.striker, "striker"))
        self.snapshot_pool.append(make_snapshot(self.defender, "defender"))
        
        # Prune: Keep last 10 snapshots + every 5000th
        def should_keep(snap_name):
            # Parse version from name like "killer_v1000"
            try:
                ver = int(snap_name.split("_v")[1])
                is_recent = ver >= (self.episode_count - 10 * SNAPSHOT_INTERVAL)
                is_milestone = (ver % (5 * SNAPSHOT_INTERVAL) == 0)
                return is_recent or is_milestone
            except:
                return True
        
        self.snapshot_pool = [s for s in self.snapshot_pool if should_keep(s["name"])]
        
        print(f">> Snapshots Updated @ Ep {self.episode_count}. Pool Size: {len(self.snapshot_pool)}", flush=True)
        
    def get_opponent(self):
        """
        Balanced opponent distribution:
        - 25% Klingspor (external benchmark)
        - 10% Strong Basic
        - 10% Weak Basic  
        - 55% Self-play (league snapshots)
        """
        rand = np.random.rand()
        
        if rand < 0.25 and "klingspor" in self.opponents:
            return self.opponents["klingspor"], "klingspor"
        elif rand < 0.35 and "strong" in self.opponents:
            return self.opponents["strong"], "strong"
        elif rand < 0.45 and "weak" in self.opponents:
            return self.opponents["weak"], "weak"
        elif len(self.snapshot_pool) > 0:
            chosen = np.random.choice(self.snapshot_pool)
            return chosen["agent"], chosen["name"]
        else:
            # Fallback
            return self.opponents.get("klingspor") or self.opponents.get("strong"), "fallback"

    def train_agent(self, agent_name, agent, buffer):
        """Train a single agent for one episode with domain randomization."""
        
        # Pick opponent
        opponent, opp_name = self.get_opponent()
        
        if not opponent:
            return 0, "none", 0
        
        state, _ = self.env.reset()
        puck_start_x = state[12]
        play_as_red = np.random.choice([True, False])
        
        # V3: Initialize action delay buffer for this episode
        action_delay = ActionDelayBuffer(self.action_dim)
        
        episode_reward = 0
        step_in_episode = 0
        total_touches_us = 0
        total_touches_opp = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            self.total_env_steps += 1
            step_in_episode += 1
            
            # Get observations
            if play_as_red:
                obs_agent_raw = np.array(state)
                obs_opp = self.env.unwrapped.obs_agent_two()
            else:
                obs_agent_raw = self.env.unwrapped.obs_agent_two()
                obs_opp = np.array(state)
            
            # V3: Add observation noise for robustness training
            obs_agent = add_observation_noise(obs_agent_raw)
            
            # Get actions
            action_agent_raw = (
                agent.select_action(obs_agent) + 
                np.random.normal(0, self.max_action * EXPL_NOISE, size=4)
            ).clip(-self.max_action, self.max_action)
            
            # V3: Apply action delay (30% of episodes have 1-2 frame delay)
            action_agent_delayed = action_delay.delay_action(action_agent_raw)
            
            # V3: Add action noise for motor robustness
            action_agent = add_action_noise(action_agent_delayed, max_action=self.max_action)
            
            action_opp = opponent.select_action(obs_opp)
            
            # Combine actions
            if play_as_red:
                action_env = np.hstack([action_agent, action_opp])
            else:
                action_env = np.hstack([action_opp, action_agent])
            
            # Step
            next_state, reward, done, truncated, info = self.env.step(action_env)
            
            # Get agent-specific info
            if play_as_red:
                info_agent = info
                next_obs_agent = np.array(next_state)
            else:
                info_agent = self.env.unwrapped.get_info_agent_two()
                next_obs_agent = self.env.unwrapped.obs_agent_two()
            
            # Track touches
            if info_agent.get("reward_touch_puck", 0) > 0:
                total_touches_us += 1
            if play_as_red:
                info_opp = self.env.unwrapped.get_info_agent_two()
            else:
                info_opp = info
            if info_opp.get("reward_touch_puck", 0) > 0:
                total_touches_opp += 1
            
            # Determine winner from agent's perspective
            winner = info.get("winner", 0)
            if play_as_red:
                agent_won = (winner == 1)
                agent_lost = (winner == -1)
            else:
                agent_won = (winner == -1)
                agent_lost = (winner == 1)
            
            # Compute shaped reward
            shaped_reward = compute_shaped_reward(
                agent_name,
                info_agent, obs_agent, next_obs_agent,
                winner, agent_won, agent_lost,
                step_in_episode,
                total_touches_us, total_touches_opp,
                play_as_red,
                puck_start_x
            )
            
            # Store transition
            buffer.add(obs_agent, action_agent, next_obs_agent, shaped_reward, done)
            
            # Train
            if buffer.size > START_TIMESTEPS and self.total_env_steps % TRAIN_FREQ == 0:
                agent.train(buffer, BATCH_SIZE)
            
            state = next_state
            episode_reward += shaped_reward
        
        # Update stats
        if winner == 0:
            self.stats[agent_name]["draws"] += 1
            outcome_str = "D"
        elif agent_won:
            self.stats[agent_name]["wins"] += 1
            outcome_str = "W"
        else:
            self.stats[agent_name]["losses"] += 1
            outcome_str = "L"
        
        return episode_reward, opp_name, outcome_str


def train_antidraw_league():
    env = h_env.HockeyEnv()
    league = AntiDrawLeague(env)
    
    print("\n" + "="*60)
    print("ANTI-DRAW LEAGUE TRAINING - V3: DOMAIN RANDOMIZATION")
    print("="*60)
    print("Training: Killer, Striker, Defender simultaneously")
    print("Opponent Mix: 25% Klingspor, 10% Strong, 10% Weak, 55% Self-play")
    print(f"Domain Randomization: ObsNoise={OBS_NOISE_STD}, ActionNoise={ACTION_NOISE_STD}")
    print(f"Action Delay: {ACTION_DELAY_PROB*100:.0f}% prob, max {MAX_ACTION_DELAY} frames")
    print("="*60 + "\n", flush=True)
    
    while league.episode_count < MAX_TIMESTEPS:
        # Train all three agents
        r_k, opp_k, out_k = league.train_agent("killer", league.killer, league.buffer_killer)
        r_s, opp_s, out_s = league.train_agent("striker", league.striker, league.buffer_striker)
        r_d, opp_d, out_d = league.train_agent("defender", league.defender, league.buffer_defender)
        
        league.episode_count += 1
        
        # Logging every 10 episodes
        if league.episode_count % 10 == 0:
            k_stats = league.stats["killer"]
            s_stats = league.stats["striker"]
            d_stats = league.stats["defender"]
            
            k_total = k_stats["wins"] + k_stats["losses"] + k_stats["draws"]
            s_total = s_stats["wins"] + s_stats["losses"] + s_stats["draws"]
            d_total = d_stats["wins"] + d_stats["losses"] + d_stats["draws"]
            
            k_wr = k_stats["wins"] / k_total * 100 if k_total > 0 else 0
            k_dr = k_stats["draws"] / k_total * 100 if k_total > 0 else 0
            
            print(
                f"Ep {league.episode_count} | "
                f"Kill({opp_k[:8]}):{out_k} | Str({opp_s[:8]}):{out_s} | Def({opp_d[:8]}):{out_d} | "
                f"Killer W:{k_wr:.0f}% D:{k_dr:.0f}%",
                flush=True
            )
        
        # Update snapshots
        if league.episode_count % SNAPSHOT_INTERVAL == 0:
            league.update_snapshots()
        
        # Save checkpoints
        if league.episode_count % SAVE_FREQ == 0:
            league.killer.save(f"{SAVE_DIR}/killer")
            league.striker.save(f"{SAVE_DIR}/striker")
            league.defender.save(f"{SAVE_DIR}/defender")
            print(f"--- Models Saved at Episode {league.episode_count} ---", flush=True)
    
    # Final stats
    print("\n" + "="*60)
    print("Training complete", flush=True)
    print("="*60)
    for name in ["killer", "striker", "defender"]:
        s = league.stats[name]
        total = s["wins"] + s["losses"] + s["draws"]
        if total > 0:
            print(f"{name.upper()}: W:{s['wins']} L:{s['losses']} D:{s['draws']} | Win%:{s['wins']/total*100:.1f}% Draw%:{s['draws']/total*100:.1f}%")


if __name__ == "__main__":
    train_antidraw_league()
