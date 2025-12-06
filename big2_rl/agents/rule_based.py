import random
from typing import List

from big2_rl.game.cards import Combo, card_str, classify_combo, sort_cards


class RuleBasedAgent:
    """
    Simple baseline: prefers lowest-strength legal move, keeps stronger combos.
    """

    def __init__(self, seat: int, seed: int = 0):
        self.rng = random.Random(seed + seat)
        self.seat = seat

    def act(self, hand: List[int], current_combo, legal_actions: List[Combo]) -> Combo:
        non_pass = [a for a in legal_actions if a.combo_type != "pass"]
        if not non_pass:
            return Combo(tuple(), "pass", (0,))
        # Prefer using existing combo shapes and playing smallest size
        non_pass.sort(key=lambda a: (a.size, a.key, a.cards))
        choice = non_pass[0]
        # Occasionally bluff with higher move to add variety
        if len(non_pass) > 1 and self.rng.random() < 0.1:
            choice = non_pass[min(1, len(non_pass) - 1)]
        return choice

    def __repr__(self) -> str:
        return f"RuleBasedAgent(seat={self.seat})"
