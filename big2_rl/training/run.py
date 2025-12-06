import argparse
import os
import time
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import trange

from big2_rl.agents.ppo_agent import PPOAgent
from big2_rl.agents.rule_based import RuleBasedAgent
from big2_rl.game.env import BigTwoEnv


@dataclass
class Transition:
    obs: torch.Tensor
    legal_actions: List
    action_idx: int
    logprob: torch.Tensor
    value: torch.Tensor
    reward: float
    done: bool


class PPOTrainer:
    def __init__(self, env: BigTwoEnv, agent: PPOAgent, gamma: float = 0.99, gae_lambda: float = 0.95):
        self.env = env
        self.agent = agent
        self.gamma = gamma
        self.gae_lambda = gae_lambda

    def play_episode(self) -> List[Transition]:
        traj: List[Transition] = []
        state = self.env.reset()
        done = False
        while not done:
            obs_tensor = torch.from_numpy(state.observation).float()
            action_out = self.agent.act(obs_tensor, state.legal_actions)
            next_state = self.env.step(action_out.action)
            reward = next_state.reward
            traj.append(
                Transition(
                    obs=obs_tensor,
                    legal_actions=state.legal_actions,
                    action_idx=state.legal_actions.index(action_out.action),
                    logprob=action_out.logprob,
                    value=action_out.value,
                    reward=reward,
                    done=next_state.done,
                )
            )
            state = next_state
            done = next_state.done
        return traj

    def compute_advantages(self, traj: List[Transition]):
        advantages = []
        returns = []
        next_value = 0.0
        next_adv = 0.0
        for t in reversed(traj):
            delta = t.reward + self.gamma * next_value * (1.0 - float(t.done)) - t.value.item()
            adv = delta + self.gamma * self.gae_lambda * (1.0 - float(t.done)) * next_adv
            advantages.insert(0, adv)
            ret = adv + t.value.item()
            returns.insert(0, ret)
            next_value = t.value.item()
            next_adv = adv
        return torch.tensor(advantages, dtype=torch.float32), torch.tensor(returns, dtype=torch.float32)

    def update(self, trajectories: List[List[Transition]], epochs: int = 4, batch_size: int = 64):
        flat: List[Transition] = []
        all_advs = []
        all_returns = []
        for traj in trajectories:
            advs, rets = self.compute_advantages(traj)
            all_advs.append(advs)
            all_returns.append(rets)
            flat.extend(traj)
        advantages = torch.cat(all_advs)
        returns = torch.cat(all_returns)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        obs_batch = torch.stack([t.obs for t in flat]).to(self.agent.device)
        action_indices = torch.tensor([t.action_idx for t in flat], dtype=torch.long)
        old_log_probs = torch.stack([t.logprob for t in flat]).detach()
        returns_t = returns.to(self.agent.device)
        advantages_t = advantages.to(self.agent.device)

        for _ in range(epochs):
            log_probs, entropy, values = self.agent.evaluate(obs_batch, [t.legal_actions for t in flat], action_indices)
            ratio = torch.exp(log_probs - old_log_probs.to(self.agent.device))
            surr1 = ratio * advantages_t
            surr2 = torch.clamp(ratio, 1.0 - self.agent.clip_range, 1.0 + self.agent.clip_range) * advantages_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values.squeeze(-1), returns_t)
            entropy_loss = -entropy.mean()
            loss = policy_loss + 0.5 * value_loss + self.agent.entropy_coef * entropy_loss
            self.agent.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.model.parameters(), 1.0)
            self.agent.optimizer.step()
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.mean().item(),
        }


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200, help="Number of self-play episodes")
    parser.add_argument("--players", type=int, default=4, help="Number of players (3 or 4)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--logdir", type=str, default="runs", help="Directory for logs and checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    env = BigTwoEnv(num_players=args.players, rule_agent_cls=RuleBasedAgent, seed=args.seed)
    obs_dim = len(env.reset().observation)
    agent = PPOAgent(obs_dim, lr=args.lr, device=args.device)
    trainer = PPOTrainer(env, agent)

    ensure_dir(args.logdir)
    metrics_path = os.path.join(args.logdir, "metrics.csv")
    checkpoints = os.path.join(args.logdir, "checkpoints")
    ensure_dir(checkpoints)

    all_metrics = []
    win_count = 0
    with trange(args.episodes, desc="Training") as tbar:
        for ep in tbar:
            traj = trainer.play_episode()
            if traj[-1].reward > 0:
                win_count += 1
            metrics = trainer.update([traj])
            metrics["episode"] = ep
            metrics["win_rate"] = win_count / (ep + 1)
            all_metrics.append(metrics)
            tbar.set_postfix({"win": metrics["win_rate"]})
            if (ep + 1) % 20 == 0 or ep == args.episodes - 1:
                ckpt_path = os.path.join(checkpoints, f"agent_ep{ep+1}.pt")
                torch.save(agent.model.state_dict(), ckpt_path)
                pd.DataFrame(all_metrics).to_csv(metrics_path, index=False)

    print(f"Training finished. Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
