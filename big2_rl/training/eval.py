import argparse
import os

import torch

from big2_rl.agents.ppo_agent import PPOAgent
from big2_rl.agents.rule_based import RuleBasedAgent
from big2_rl.game.env import BigTwoEnv


def evaluate(checkpoint: str, episodes: int = 50, device: str = "cpu"):
    env = BigTwoEnv(rule_agent_cls=RuleBasedAgent, seed=123)
    obs_dim = len(env.reset().observation)
    agent = PPOAgent(obs_dim, device=device)
    agent.model.load_state_dict(torch.load(checkpoint, map_location=device))
    wins = 0
    for _ in range(episodes):
        state = env.reset()
        done = False
        while not done:
            obs = torch.from_numpy(state.observation).float()
            action_out = agent.act(obs, state.legal_actions, deterministic=True)
            state = env.step(action_out.action)
            done = state.done
        if env.winner == 0:
            wins += 1
    win_rate = wins / episodes
    print(f"Checkpoint: {checkpoint} | Episodes: {episodes} | Win rate: {win_rate:.3f}")
    return win_rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(args.checkpoint)
    evaluate(args.checkpoint, episodes=args.episodes, device=args.device)


if __name__ == "__main__":
    main()
