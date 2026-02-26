
## file to adapt several different agents (external agents), plus adding noise the the existing ones

import os
import sys
import json
import numpy as np
import torch
import pickle
import hockey.hockey_env as h_env

# hockey environment dimensions
SCALE = 30.0
W = 600
H = 480


def _resolve_external_root(root_path: str) -> str:
    """solve previous naming issues"""
    candidates = [
        os.path.join(root_path, "previous_competitions_agents"),
        os.path.join(root_path, "external_agents"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    
    return candidates[0]

class DistHockeyObservation:
    """
     previous years agent had augmented dimensions, so in order to play against it to test we augment them also
    """
    @staticmethod
    def augment(observation: np.ndarray) -> np.ndarray:
        dim_states = 27
        observation_augmented = np.empty(dim_states)
        # conventional dimensions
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

class KlingsporWrapper:
    def __init__(self, root_path="."):
       ## paths 
        external_root = _resolve_external_root(root_path)
        klingspor_path = os.path.join(external_root, "klingspor")
        config_path = os.path.join(klingspor_path, "td3/td3_agent_config.json")
        weights_path = os.path.join(klingspor_path, "td3/agent_weights")
        
        
        if klingspor_path not in sys.path:
            sys.path.insert(0, klingspor_path)
            sys.path.insert(0, os.path.join(klingspor_path, "td3"))
        
        from td3.agent import TD3Agent as KlingsporTD3
        
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        self.config["device"] = "cpu"
        self.agent = KlingsporTD3(self.config)
        self.agent.load(weights_path)
        self.agent.eval()
        self.obs_converter = DistHockeyObservation()

    def select_action(self, obs):
        # get the extra features before passing it to the agent
        obs_augmented = self.obs_converter.augment(obs)
        return self.agent.act(obs_augmented)

class QLearnerWrapper:
    """
    wrapper for other exxetnral aget ( q-learners), used int he beginning
    """
    def __init__(self, root_path="."):
        external_root = _resolve_external_root(root_path)
        q_learners_path = os.path.join(external_root, "the-q-learners/TD3")
        
        if q_learners_path not in sys.path:
            sys.path.insert(0, q_learners_path)
        
        from agents.TD3Agent import TD3Agent as QLearnerTD3
        
        #  pickle for metadata and a torch file for weights
        model_dir = os.path.join(q_learners_path, "trained_agents/winning_hard")
        pickle_path = os.path.join(model_dir, "TD3_Hockey-v0_normal2_1_1.pickle")
        torch_path = os.path.join(model_dir, "TD3_Hockey-v0_normal2_1_1.torch")
        
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
        state = torch.load(torch_path, map_location=torch.device('cpu'))
        

        env = h_env.HockeyEnv_BasicOpponent(mode=0, weak_opponent=True)
        self.agent = QLearnerTD3(env.observation_space, env.action_space, data.hyper.agent)
        self.agent.restore_state(state)

    def select_action(self, state):
        return self.agent.act(state)

class BasicOpponentWrapper:
    """wrapper for the basic opponent"""
    def __init__(self, weak=True):
        self.opponent = h_env.BasicOpponent(weak=weak)
    def select_action(self, obs):
        return self.opponent.act(obs)

class FrozenAgentWrapper:
    """wrapper for trained agents """
    def __init__(self, agent):
        self.agent = agent
        
    def select_action(self, obs):
        # check for select_action or act
        if hasattr(self.agent, 'select_action'):
            return self.agent.select_action(obs)
        return self.agent.act(obs)



# noisy wrappers

class NoisyAgentWrapper:
    """
    this adds Gaussian noise the actions of the agent, we clip the noise
    """
    def __init__(self, agent, noise_level=0.2, max_action=1.0):
        self.agent = agent
        self.noise_level = noise_level
        self.max_action = max_action
    
    def select_action(self, obs):
        base_action = self.agent.select_action(obs)
        noise = np.random.normal(0, self.noise_level, size=base_action.shape)
        return np.clip(base_action + noise, -self.max_action, self.max_action)

class TwitchyAgentWrapper:
    """
     twitch_prob is the probability that an agent throws out a completely random action.
    """
    def __init__(self, agent, twitch_prob=0.3, max_action=1.0):
        self.agent = agent
        self.twitch_prob = twitch_prob
        self.max_action = max_action
    
    def select_action(self, obs):
        if np.random.rand() < self.twitch_prob:
            return np.random.uniform(-self.max_action, self.max_action, size=4)
        return self.agent.select_action(obs)

class RandomAgentWrapper:
    """
    agent that behaevs completely randomly
    """
    def __init__(self, action_dim=4, max_action=1.0):
        self.action_dim = action_dim
        self.max_action = max_action
    
    def select_action(self, obs):
        return np.random.uniform(-self.max_action, self.max_action, size=self.action_dim)
