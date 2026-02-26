"""
TD3 training: self-play refinement.

Trains a strong checkpoint against its own frozen snapshots plus stochastic
opponent variants, using sparse win/loss rewards in Hockey-v0.
"""

import os
import sys
import torch
import numpy as np
import hockey.hockey_env as h_env
import json
import copy

# Allow importing from project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from agents.td3 import TD3
from agents.memory import ReplayBuffer
from agents.wrappers import BasicOpponentWrapper, KlingsporWrapper

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device.upper()}", flush=True)

MAX_TIMESTEPS   = 1_500_000
START_TIMESTEPS = 3000
BATCH_SIZE      = 256
DISCOUNT        = 0.99
TAU             = 0.005
EXPL_NOISE      = 0.08
TRAIN_FREQ      = 4
SAVE_FREQ       = 500
SNAPSHOT_INTERVAL = 1000
MAX_EPISODE_STEPS = 250

SAVE_DIR = "models_track_h"
CHAMPION_SOURCE = "models/final/track_f_champion_league/champion_a"

os.makedirs(SAVE_DIR, exist_ok=True)

class NoisyAgentWrapper:
    """Add Gaussian noise to actions with a given probability."""
    def __init__(self, agent, noise_level=0.2, noise_prob=0.5, max_action=1.0):
        self.agent = agent
        self.noise_level = noise_level
        self.noise_prob = noise_prob
        self.max_action = max_action

    def select_action(self, obs):
        action = self.agent.select_action(obs)
        if np.random.rand() < self.noise_prob:
            noise = np.random.normal(0, self.noise_level, size=action.shape)
            action = np.clip(action + noise, -self.max_action, self.max_action)
        return action

class TwitchyAgentWrapper:
    """Randomly replace entire action with noise at a given probability."""
    def __init__(self, agent, twitch_prob=0.15, max_action=1.0):
        self.agent = agent
        self.twitch_prob = twitch_prob
        self.max_action = max_action

    def select_action(self, obs):
        if np.random.rand() < self.twitch_prob:
            return np.random.uniform(-self.max_action, self.max_action, size=4)
        return self.agent.select_action(obs)

class FrozenAgentWrapper:
    def __init__(self, agent):
        self.agent = agent
    def select_action(self, obs):
        return self.agent.select_action(obs)


def compute_sparse_reward(agent_won, agent_lost, winner, done_or_truncated):
    if not done_or_truncated:
        return 0.0
    if agent_won:
        return 10.0
    elif agent_lost:
        return -10.0
    elif winner == 0:
        # Keep draws neutral in this self-play refinement stage.
        return 0.0
                      
    return 0.0


class SelfPlayPool:
    """Manages historical snapshots of the champion for opponent selection."""

    def __init__(self, state_dim, action_dim, max_action):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.snapshots = []
        self.external_opponents = []

    def take_snapshot(self, champion, episode):
        snap = TD3(self.state_dim, self.action_dim, self.max_action, device="cpu")
        snap.actor.load_state_dict(champion.actor.state_dict())
        frozen = FrozenAgentWrapper(snap)
        self.snapshots.append({"ep": episode, "agent": frozen})
        self._prune(episode)
        print(
            f"Snapshot @ ep {episode} | "
            f"pool={len(self.snapshots)} snapshots + {len(self.external_opponents)} external",
            flush=True,
        )

    def _prune(self, current_ep):
        """Keep milestone snapshots (every 10th) + last 5 recent ones."""
        def keep(s):
            is_recent = s["ep"] >= (current_ep - 5 * SNAPSHOT_INTERVAL)
            is_milestone = (s["ep"] % (10 * SNAPSHOT_INTERVAL) == 0)
            return is_recent or is_milestone
        self.snapshots = [s for s in self.snapshots if keep(s)]

    def add_external(self, name, agent):
        self.external_opponents.append({"name": name, "agent": agent})

    def sample_opponent(self):
        r = np.random.rand()

        # 20% external
        if r < 0.20 and len(self.external_opponents) > 0:
            chosen = np.random.choice(self.external_opponents)
            return chosen["agent"], f"ext/{chosen['name']}"

        # Need at least one snapshot for the rest
        if len(self.snapshots) == 0:
            if len(self.external_opponents) > 0:
                chosen = np.random.choice(self.external_opponents)
                return chosen["agent"], f"ext/{chosen['name']}"
            return None, "none"

        snap = np.random.choice(self.snapshots)
        base_agent = snap["agent"]
        ep_tag = snap["ep"]

        if r < 0.50:
            # 30% clean snapshot
            return base_agent, f"self_v{ep_tag}"
        elif r < 0.80:
            # 30% noisy (noise applied randomly, not always)
            noise_level = np.random.choice([0.1, 0.2, 0.3])
            noise_prob  = np.random.choice([0.3, 0.5, 0.7])
            noisy = NoisyAgentWrapper(base_agent, noise_level=noise_level,
                                      noise_prob=noise_prob, max_action=self.max_action)
            return noisy, f"noisy_v{ep_tag}(σ={noise_level},p={noise_prob})"
        else:
            # 20% twitchy
            twitch_prob = np.random.choice([0.1, 0.2, 0.3])
            twitchy = TwitchyAgentWrapper(base_agent, twitch_prob=twitch_prob,
                                          max_action=self.max_action)
            return twitchy, f"twitchy_v{ep_tag}(p={twitch_prob})"


def train_track_h():
    env = h_env.HockeyEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = 4
    max_action = float(env.action_space.high[0])

    # Load Champion
    champion = TD3(state_dim, action_dim, max_action, device=device)
    if os.path.exists(CHAMPION_SOURCE + "_actor"):
        champion.load(CHAMPION_SOURCE)
        print(f"Loaded Champion from {CHAMPION_SOURCE}")
    else:
        print(f"Warning: {CHAMPION_SOURCE} not found; training from scratch", flush=True)

    buffer = ReplayBuffer(state_dim, action_dim, device=device)

    # Build Self-Play Pool
    pool = SelfPlayPool(state_dim, action_dim, max_action)

    # Seed the pool with the initial champion as version 0
    pool.take_snapshot(champion, 0)

    # Add external opponents for diversity anchor
    pool.add_external("strong_basic", BasicOpponentWrapper(weak=False))
    pool.add_external("weak_basic", BasicOpponentWrapper(weak=True))
    try:
        pool.add_external("klingspor", KlingsporWrapper())
        print("Klingspor loaded into pool")
    except Exception as e:
        print(f"Klingspor not available: {e}")

    # Load other trained models as external anchors
    anchor_paths = [
        ("track_c", "models/final/track_c_sparse_winner/sparse_winner"),
        ("track_e", "models/final/track_e_generalist/generalist"),
        ("track_f_b", "models/final/track_f_champion_league/champion_b"),
        ("track_d", "models/specialists/track_d_defender_v2/defender"),
    ]
    for name, path in anchor_paths:
        if os.path.exists(path + "_actor"):
            try:
                anchor = TD3(state_dim, action_dim, max_action, device="cpu")
                anchor.load(path)
                pool.add_external(name, FrozenAgentWrapper(anchor))
                print(f"  Anchor loaded: {name}")
            except:
                pass

    print(f"Training: self-play refinement ({MAX_TIMESTEPS} episodes)", flush=True)
    total_env_steps = 0

    wins = losses = draws = 0

    for episode in range(1, MAX_TIMESTEPS + 1):
        opponent, opp_name = pool.sample_opponent()
        if opponent is None:
            continue

        state, _ = env.reset()
        play_as_red = np.random.choice([True, False])
        done = False
        truncated = False
        episode_reward = 0.0
        steps = 0

        while not (done or truncated) and steps < MAX_EPISODE_STEPS:
            total_env_steps += 1
            steps += 1

            if play_as_red:
                obs_agent = np.array(state)
                obs_opp = env.unwrapped.obs_agent_two()
            else:
                obs_agent = env.unwrapped.obs_agent_two()
                obs_opp = np.array(state)

            # Champion action with exploration noise
            action_agent = (
                champion.select_action(obs_agent)
                + np.random.normal(0, max_action * EXPL_NOISE, size=action_dim)
            ).clip(-max_action, max_action)

            action_opp = opponent.select_action(obs_opp)

            if play_as_red:
                action_env = np.hstack([action_agent, action_opp])
            else:
                action_env = np.hstack([action_opp, action_agent])

            next_state, reward, done, truncated, info = env.step(action_env)

            # Determine outcome from agent perspective
            winner = info.get("winner", 0)
            if play_as_red:
                agent_won = (winner == 1)
                agent_lost = (winner == -1)
            else:
                agent_won = (winner == -1)
                agent_lost = (winner == 1)

            shaped_reward = compute_sparse_reward(agent_won, agent_lost, winner, done or truncated)

            # Store transition
            if play_as_red:
                next_obs_agent = np.array(next_state)
            else:
                next_obs_agent = env.unwrapped.obs_agent_two()

            buffer.add(obs_agent, action_agent, next_obs_agent, shaped_reward, done)
            state = next_state
            episode_reward += shaped_reward

            # Train
            if buffer.size > START_TIMESTEPS and total_env_steps % TRAIN_FREQ == 0:
                champion.train(buffer, BATCH_SIZE)

        # Track stats
        if done or truncated:
            w = info.get("winner", 0)
            if (play_as_red and w == 1) or (not play_as_red and w == -1):
                wins += 1
            elif (play_as_red and w == -1) or (not play_as_red and w == 1):
                losses += 1
            else:
                draws += 1

        # Logging
        if episode % 50 == 0:
            total = wins + losses + draws
            wr = wins / total * 100 if total > 0 else 0
            print(
                f"Ep {episode:>6} | Steps {total_env_steps:>8} | "
                f"W {wins} L {losses} D {draws} (WR {wr:.1f}%) | "
                f"Last opp: {opp_name}",
                flush=True
            )
            wins = losses = draws = 0

        # Snapshot
        if episode % SNAPSHOT_INTERVAL == 0:
            pool.take_snapshot(champion, episode)

        # Save
        if episode % SAVE_FREQ == 0:
            champion.save(f"{SAVE_DIR}/champion_h")
            print(f"  --- Saved at Episode {episode} ---", flush=True)

    # Final save
    champion.save(f"{SAVE_DIR}/champion_h")
    print("\nTrack H training complete. Final model saved.")


if __name__ == "__main__":
    train_track_h()
