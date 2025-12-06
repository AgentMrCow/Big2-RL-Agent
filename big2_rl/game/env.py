import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .cards import Combo, card_str, classify_combo, legal_actions_from_hand, rank, sort_cards


@dataclass
class EnvStep:
    observation: np.ndarray
    legal_actions: List[Combo]
    reward: float
    done: bool
    info: dict
    events: List[str]


def _type_to_index(combo_type: str) -> int:
    order = [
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
    try:
        return order.index(combo_type)
    except ValueError:
        return 0


class BigTwoEnv:
    """
    Single-agent environment: player 0 is controlled by an external policy,
    other seats use simple rule-based policies supplied at construction.
    """

    def __init__(self, num_players: int = 4, rule_agent_cls=None, seed: Optional[int] = None):
        assert 3 <= num_players <= 4, "Supports 3 or 4 players"
        self.num_players = num_players
        self.rng = random.Random(seed)
        self.rule_agent_cls = rule_agent_cls
        self.rule_agents = [rule_agent_cls(i) for i in range(num_players)] if rule_agent_cls else None
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> EnvStep:
        if seed is not None:
            self.rng.seed(seed)
        deck = list(range(52))
        self.rng.shuffle(deck)
        cards_per = len(deck) // self.num_players
        self.hands: List[List[int]] = [sort_cards(deck[i * cards_per : (i + 1) * cards_per]) for i in range(self.num_players)]
        self.current_combo: Optional[Combo] = None
        self.passes_in_row = 0
        self.last_winner: Optional[int] = None
        # Starter: player holding the 3 of Diamonds (card 0)
        self.current_player = next(i for i, h in enumerate(self.hands) if 0 in h)
        self.start_player = self.current_player
        self.initial_hands = [list(h) for h in self.hands]
        self.first_turn = True
        self.done = False
        self.winner: Optional[int] = None
        self.tick = 0  # counts actions taken
        step = self._advance_until_player(0)
        return step

    def _legal_actions_for_player(self, pid: int) -> List[Combo]:
        enforce_first_card = self.first_turn and self.current_player == pid
        actions = legal_actions_from_hand(self.hands[pid], self.current_combo)
        # Remove pass when starting a new trick
        if self.current_combo is None:
            actions = [a for a in actions if a.combo_type != "pass"]
        if enforce_first_card:
            actions = [a for a in actions if 0 in a.cards]
        return actions

    def _encode_observation(self, pid: int) -> np.ndarray:
        hand_mask = np.zeros(52, dtype=np.float32)
        for c in self.hands[pid]:
            hand_mask[c] = 1.0
        type_index = np.zeros(9, dtype=np.float32)
        if self.current_combo is None:
            type_index[0] = 1.0
            key_vals = [0, 0, 0, 0]
        else:
            type_index[_type_to_index(self.current_combo.combo_type)] = 1.0
            key_vals = list(self.current_combo.key)[:4]
            key_vals += [0] * (4 - len(key_vals))
        remaining = np.array([len(h) for h in self.hands], dtype=np.float32)
        features = np.concatenate(
            [
                hand_mask,
                type_index,
                np.array(key_vals, dtype=np.float32) / 12.0,
                remaining / 13.0,
                np.array([self.passes_in_row / (self.num_players - 1)], dtype=np.float32),
            ]
        )
        return features

    def _apply_action(self, pid: int, action: Combo):
        self.tick += 1
        if action.combo_type != "pass":
            for c in action.cards:
                self.hands[pid].remove(c)
            self.current_combo = action
            self.passes_in_row = 0
            self.last_winner = pid
            self.first_turn = False
        else:
            self.passes_in_row += 1
        if len(self.hands[pid]) == 0:
            self.done = True
            self.winner = pid
        # If everyone else passed, clear table and last winner starts
        if not self.done and self.passes_in_row >= self.num_players - 1:
            self.current_combo = None
            self.passes_in_row = 0
            if self.last_winner is not None:
                self.current_player = self.last_winner
                self.last_winner = None
                return
        self.current_player = (self.current_player + 1) % self.num_players

    def _advance_until_player(self, pid: int) -> EnvStep:
        events: List[str] = []
        while not self.done and self.current_player != pid:
            actions = self._legal_actions_for_player(self.current_player)
            if not actions:
                action = Combo(tuple(), "pass", (0,))
            else:
                agent = self.rule_agents[self.current_player] if self.rule_agents else None
                action = agent.act(self.hands[self.current_player], self.current_combo, actions)  # type: ignore
            events.append(f"P{self.current_player}: {action.describe()}")
            self._apply_action(self.current_player, action)
        obs = self._encode_observation(pid)
        legal_actions = self._legal_actions_for_player(pid) if not self.done else []
        reward = 0.0
        if self.done:
            reward = 1.0 if self.winner == pid else -1.0
        info = {
            "current_player": self.current_player,
            "current_combo": self.current_combo,
            "passes_in_row": self.passes_in_row,
            "winner": self.winner,
            "tick": self.tick,
        }
        return EnvStep(obs, legal_actions, reward, self.done, info, events)

    def step(self, action: Combo) -> EnvStep:
        if self.done:
            raise RuntimeError("Episode finished")
        if self.current_player != 0:
            raise RuntimeError("Environment expects player 0 action now")
        self._apply_action(0, action)
        next_step = self._advance_until_player(0)
        # Prepend human action to events
        next_step.events.insert(0, f"P0: {action.describe()}")
        return next_step

    def render_state(self) -> str:
        lines = []
        lines.append(f"Current player: {self.current_player}")
        lines.append(f"Hands: {[len(h) for h in self.hands]}")
        if self.current_combo:
            lines.append(f"On table: {self.current_combo.describe()}")
        else:
            lines.append("On table: empty")
        return "\n".join(lines)
