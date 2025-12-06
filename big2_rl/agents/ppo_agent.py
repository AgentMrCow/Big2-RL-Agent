from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from big2_rl.game.cards import Combo

TYPE_ORDER = [
    "none",
    "single",
    "pair",
    "triple",
    "straight",
    "flush",
    "full_house",
    "four_kind",
    "straight_flush",
]


def type_to_index(combo_type: str) -> int:
    try:
        return TYPE_ORDER.index(combo_type)
    except ValueError:
        return 0


class PolicyModel(nn.Module):
    def __init__(self, obs_dim: int, card_dim: int = 32, hidden: int = 256):
        super().__init__()
        self.card_emb = nn.Embedding(52, card_dim)
        self.type_emb = nn.Embedding(len(TYPE_ORDER), 8)
        self.size_emb = nn.Embedding(6, 8)
        self.obs_mlp = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.cand_mlp = nn.Sequential(
            nn.Linear(card_dim + 8 + 8, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(hidden, 1)

    def _embed_candidates(self, candidates: List[Combo], device) -> torch.Tensor:
        if len(candidates) == 0:
            raise ValueError("No candidate actions")
        max_cards = max(len(c.cards) for c in candidates)
        card_ids = torch.full((len(candidates), max_cards), -1, dtype=torch.long, device=device)
        for i, combo in enumerate(candidates):
            for j, c in enumerate(combo.cards):
                card_ids[i, j] = c
        mask = (card_ids >= 0).float().unsqueeze(-1)
        cards_clipped = card_ids.clamp(min=0)
        card_embs = self.card_emb(cards_clipped)
        pooled = (card_embs * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)
        type_ids = torch.tensor([type_to_index(c.combo_type) for c in candidates], device=device)
        size_ids = torch.tensor([len(c.cards) for c in candidates], device=device)
        cand_vec = torch.cat([pooled, self.type_emb(type_ids), self.size_emb(size_ids)], dim=-1)
        return self.cand_mlp(cand_vec)

    def forward(self, obs: torch.Tensor, candidates: List[Combo]) -> Tuple[torch.Tensor, torch.Tensor]:
        obs_latent = self.obs_mlp(obs)
        cand_vec = self._embed_candidates(candidates, obs.device)
        logits = cand_vec @ obs_latent
        value = self.value_head(obs_latent)
        return logits.view(-1), value.view(())


@dataclass
class ActionOutput:
    action: Combo
    logprob: torch.Tensor
    value: torch.Tensor
    logits: torch.Tensor


class PPOAgent:
    def __init__(self, obs_dim: int, lr: float = 3e-4, device: str = "cpu", clip_range: float = 0.2, entropy_coef: float = 0.01):
        self.device = device
        self.model = PolicyModel(obs_dim).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.clip_range = clip_range
        self.entropy_coef = entropy_coef

    def act(self, obs: torch.Tensor, legal_actions: List[Combo], deterministic: bool = False) -> ActionOutput:
        obs = obs.to(self.device)
        logits, value = self.model(obs, legal_actions)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs=probs)
        if deterministic:
            idx = torch.argmax(probs).item()
        else:
            idx = dist.sample().item()
        logprob = dist.log_prob(torch.tensor(idx, device=self.device))
        return ActionOutput(action=legal_actions[idx], logprob=logprob.detach(), value=value.detach(), logits=logits.detach())

    def evaluate(self, obs_batch: torch.Tensor, legal_actions_batch: List[List[Combo]], action_indices: torch.Tensor):
        logits_list = []
        values = []
        for obs, actions in zip(obs_batch, legal_actions_batch):
            logits, value = self.model(obs, actions)
            logits_list.append(logits)
            values.append(value)
        max_len = max(log.shape[0] for log in logits_list)
        padded = torch.full((len(logits_list), max_len), -1e9, device=self.device)
        masks = torch.zeros_like(padded)
        for i, log in enumerate(logits_list):
            padded[i, : log.shape[0]] = log
            masks[i, : log.shape[0]] = 1.0
        probs = F.softmax(padded, dim=-1) * masks
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        dist = torch.distributions.Categorical(probs=probs)
        log_probs = dist.log_prob(action_indices.to(self.device))
        entropy = dist.entropy() * (masks.sum(dim=-1) > 0)
        values_tensor = torch.stack(values)
        return log_probs, entropy, values_tensor
