import itertools
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Tuple

RANK_ORDER = ["3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A", "2"]
SUIT_ORDER = ["D", "C", "H", "S"]  # Diamonds < Clubs < Hearts < Spades

RANK_TO_INDEX = {r: i for i, r in enumerate(RANK_ORDER)}
TYPE_ORDER_FIVE = {
    "straight": 0,
    "flush": 1,
    "full_house": 2,
    "four_kind": 3,
    "straight_flush": 4,
}


def rank(card: int) -> int:
    return card // 4


def suit(card: int) -> int:
    return card % 4


def card_str(card: int) -> str:
    return f"{RANK_ORDER[rank(card)]}{SUIT_ORDER[suit(card)]}"


@dataclass(frozen=True)
class Combo:
    cards: Tuple[int, ...]
    combo_type: str  # single, pair, triple, straight, flush, full_house, four_kind, straight_flush, pass
    key: Tuple[int, ...]

    @property
    def size(self) -> int:
        return len(self.cards)

    def describe(self) -> str:
        if self.combo_type == "pass":
            return "PASS"
        return f"{self.combo_type}:" + ",".join(card_str(c) for c in self.cards)


def sort_cards(cards: List[int]) -> List[int]:
    return sorted(cards, key=lambda c: (rank(c), suit(c)))


def is_consecutive(ranks: List[int]) -> bool:
    if len(ranks) != 5:
        return False
    ranks_sorted = sorted(ranks)
    return len(set(ranks_sorted)) == 5 and ranks_sorted[-1] - ranks_sorted[0] == 4


def classify_five(cards: List[int]) -> Optional[Tuple[str, Tuple[int, ...]]]:
    ranks = [rank(c) for c in cards]
    suits = [suit(c) for c in cards]
    rank_counts = Counter(ranks)
    is_flush = len(set(suits)) == 1
    is_straight = is_consecutive(ranks)
    if is_straight and is_flush:
        high_card = max(cards, key=lambda c: (rank(c), suit(c)))
        return "straight_flush", (TYPE_ORDER_FIVE["straight_flush"], rank(high_card), suit(high_card))
    if 4 in rank_counts.values():
        four_rank = max(r for r, cnt in rank_counts.items() if cnt == 4)
        kicker_rank = min(r for r, cnt in rank_counts.items() if cnt == 1)
        return "four_kind", (TYPE_ORDER_FIVE["four_kind"], four_rank, kicker_rank)
    if sorted(rank_counts.values()) == [2, 3]:
        triple_rank = max(r for r, cnt in rank_counts.items() if cnt == 3)
        pair_rank = min(r for r, cnt in rank_counts.items() if cnt == 2)
        return "full_house", (TYPE_ORDER_FIVE["full_house"], triple_rank, pair_rank)
    if is_flush:
        high_card = max(cards, key=lambda c: (rank(c), suit(c)))
        sorted_ranks = tuple(sorted(ranks, reverse=True))
        return "flush", (TYPE_ORDER_FIVE["flush"], rank(high_card), suit(high_card), *sorted_ranks)
    if is_straight:
        high_card = max(cards, key=lambda c: (rank(c), suit(c)))
        return "straight", (TYPE_ORDER_FIVE["straight"], rank(high_card), suit(high_card))
    return None


def classify_combo(cards: List[int]) -> Optional[Combo]:
    cards_sorted = tuple(sort_cards(list(cards)))
    n = len(cards_sorted)
    if n == 0:
        return Combo(cards_sorted, "pass", (0,))
    if n == 1:
        c = cards_sorted[0]
        return Combo(cards_sorted, "single", (rank(c), suit(c)))
    if n == 2:
        if rank(cards_sorted[0]) == rank(cards_sorted[1]):
            r = rank(cards_sorted[0])
            return Combo(cards_sorted, "pair", (r, suit(cards_sorted[1])))
        return None
    if n == 3:
        if len({rank(c) for c in cards_sorted}) == 1:
            r = rank(cards_sorted[0])
            return Combo(cards_sorted, "triple", (r, suit(max(cards_sorted, key=suit))))
        return None
    if n == 5:
        res = classify_five(list(cards_sorted))
        if res is None:
            return None
        combo_type, key = res
        return Combo(cards_sorted, combo_type, key)
    return None


def combo_beats(candidate: Combo, target: Combo) -> bool:
    if target.combo_type == "pass" or target.size == 0:
        return candidate.combo_type != "pass"
    if candidate.size != target.size:
        return False
    # Five-card combo ordering can cross types via TYPE_ORDER_FIVE
    if candidate.size == 5:
        cand_type_rank = TYPE_ORDER_FIVE[candidate.combo_type]
        tgt_type_rank = TYPE_ORDER_FIVE[target.combo_type]
        if cand_type_rank != tgt_type_rank:
            return cand_type_rank > tgt_type_rank
    else:
        if candidate.combo_type != target.combo_type:
            return False
    return candidate.key > target.key


def generate_combos_of_size(cards: List[int], size: int) -> List[Combo]:
    combos: List[Combo] = []
    for combo_cards in itertools.combinations(cards, size):
        combo = classify_combo(list(combo_cards))
        if combo:
            combos.append(combo)
    return combos


def legal_actions_from_hand(hand: List[int], current: Optional[Combo]) -> List[Combo]:
    hand_sorted = sort_cards(hand)
    if current is None or current.combo_type == "pass" or current.size == 0:
        combos = (
            generate_combos_of_size(hand_sorted, 1)
            + generate_combos_of_size(hand_sorted, 2)
            + generate_combos_of_size(hand_sorted, 3)
            + generate_combos_of_size(hand_sorted, 5)
        )
        combos.append(Combo(tuple(), "pass", (0,)))
        return sorted(combos, key=lambda c: (c.size, c.combo_type, c.key))
    combos: List[Combo] = []
    for combo in generate_combos_of_size(hand_sorted, current.size):
        if combo_beats(combo, current):
            combos.append(combo)
    combos.append(Combo(tuple(), "pass", (0,)))
    return sorted(combos, key=lambda c: (c.size, c.combo_type, c.key))


def pretty_cards(cards: List[int]) -> str:
    return " ".join(card_str(c) for c in sort_cards(cards))
