"""
Track I: 

1. Warm Start from Champion H
2. N-Step Returns (n=3)
4. Behavior Cloning (BC) term to stay near expert behavior
5. Target Normalization (PopArt-lite) for sparse rewards

"""

import os
import sys
import torch
import numpy as np
import hockey.hockey_env as h_env

# fix path to find agents/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from agents.td3 import TD3
from agents.memory import ReplayBuffer, NStepReplayBuffer

import argparse

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Track I training. device is {device.upper()}")

# config
SEED = 42
MAX_EPISODES = 200000
BATCH_SIZE = 256
DISCOUNT = 0.99
TAU = 0.005
LR = 3e-4
EXPL_NOISE = 0.1 # Use lower noise since we are warm starting from a good agent
SAVE_FREQ = 500

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", type=str, default="models/track_i_ultimate")
    parser.add_argument("--n_step", type=int, default=1, help="N-step returns (1 = standard TD3)")
    parser.add_argument("--bc_lambda", type=float, default=0.0, help="Weight of behavior cloning loss")
    return parser.parse_args()

def train():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    
    env = h_env.HockeyEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = 4
    max_action = float(env.action_space.high[0])

    # 1. Initialize upgraded TD3
    agent = TD3(
        state_dim, action_dim, max_action,
        discount=DISCOUNT, tau=TAU, lr=LR, device=device,
        n_step=args.n_step, bc_lambda=args.bc_lambda
    )

    # 2. Warm Start: Load Champion H
    warm_start_path = "models/archived/models_track_h/champion_h"
    if os.path.exists(warm_start_path + "_actor"):
        print(f"Warm starting from {warm_start_path}")
        agent.load(warm_start_path)
    else:
        print(f"Warning: {warm_start_path} not found! Starting from scratch.")

    # 3. Buffer
    if args.n_step > 1:
        buffer = NStepReplayBuffer(state_dim, action_dim, n=args.n_step, gamma=DISCOUNT, device=device)
    else:
        buffer = ReplayBuffer(state_dim, action_dim, device=device)

    # Opponents pool: Only the best
    strong = h_env.BasicOpponent(weak=False)
    
    # We can add more champions here for the league
    champs = []
    champ_paths = [
        "models/final/track_f_champion_league/champion_a",
        "models/final/track_f_champion_league/champion_b",
        "models/archived/models_track_h/champion_h"
    ]
    for p in champ_paths:
        if os.path.exists(p + "_actor"):
            c = TD3(state_dim, action_dim, max_action)
            c.load(p)
            champs.append(c)

    print(f"Starting Track I ({args.save_dir}) with n_step={args.n_step}, bc={args.bc_lambda}")

    stats = {"wins": 0, "losses": 0, "draws": 0}

    for episode in range(1, MAX_EPISODES + 1):
        # Pick opponent
        r = np.random.rand()
        if r < 0.6 and champs:
            opponent = np.random.choice(champs)
            opp_name = "champion"
        else:
            opponent = strong
            opp_name = "strong"

        state, _ = env.reset()
        episode_reward = 0
        step = 0
        done = False
        truncated = False

        while not (done or truncated):
            step += 1
            # Select action with exploration noise
            action = (
                agent.select_action(state) + np.random.normal(0, EXPL_NOISE, size=action_dim)
            ).clip(-max_action, max_action)

            # Get opponent action
            if opp_name == "champion":
                obs_opp = env.unwrapped.obs_agent_two()
                action_opp = opponent.select_action(obs_opp)
            else:
                obs_opp = env.unwrapped.obs_agent_two()
                action_opp = opponent.act(obs_opp)

            next_state, reward, done, truncated, info = env.step(np.hstack([action, action_opp]))

            # Sparse reward logic (only win/loss/draw)
            winner = info.get("winner", 0)
            won = (winner == 1)
            lost = (winner == -1)

            shaped_reward = 0
            if won: shaped_reward = 10.0
            elif lost: shaped_reward = -10.0
            elif (done or truncated) and not (won or lost): shaped_reward = -2.0 # penalty for draw

            buffer.add(state, action, next_state, shaped_reward, done)

            if buffer.size > 1000:
                agent.train(buffer, BATCH_SIZE)

            state = next_state
            episode_reward += shaped_reward

        # Stats tracking
        if winner == 1: stats["wins"] += 1
        elif winner == -1: stats["losses"] += 1
        else: stats["draws"] += 1

        if episode % 50 == 0:
            total = sum(stats.values())
            print(f"Ep {episode} | W:{stats['wins']/total*100:.1f}% L:{stats['losses']/total*100:.1f}% D:{stats['draws']/total*100:.1f}% | r_ep:{episode_reward:.1f}")

        if episode % SAVE_FREQ == 0:
            agent.save(f"{args.save_dir}/agent")
            print(f"Saved checkpoint at ep {episode}")

if __name__ == "__main__":
    train()
