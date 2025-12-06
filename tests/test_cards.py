import unittest

from big2_rl.game.cards import (
    Combo,
    classify_combo,
    combo_beats,
    legal_actions_from_hand,
    sort_cards,
)


class TestCards(unittest.TestCase):
    def test_basic_classification(self):
        self.assertEqual(classify_combo([0]).combo_type, "single")  # 3♦
        self.assertEqual(classify_combo([0, 1]).combo_type, "pair")  # 3♦,3♣
        self.assertEqual(classify_combo([0, 1, 2]).combo_type, "triple")  # 3♦,3♣,3♥

    def test_five_card_classification(self):
        straight = classify_combo([0, 4, 8, 12, 16])  # 3♦,4♦,5♦,6♦,7♦
        self.assertEqual(straight.combo_type, "straight_flush")
        full_house = classify_combo([0, 1, 2, 4, 5])  # 3x3 + 4x2
        self.assertEqual(full_house.combo_type, "full_house")
        four_kind = classify_combo([0, 1, 2, 3, 4])  # 3x4 + 4♦
        self.assertEqual(four_kind.combo_type, "four_kind")

    def test_combo_beats(self):
        pair_low = classify_combo([0, 1])  # 3♦ 3♣
        pair_high = classify_combo([48, 49])  # 2♦ 2♣
        self.assertTrue(combo_beats(pair_high, pair_low))
        straight = classify_combo([0, 5, 10, 14, 19])  # straight (mixed suits)
        flush = classify_combo([0, 8, 20, 28, 32])  # Diamond flush, not straight
        self.assertTrue(combo_beats(flush, straight))
        straight_flush = classify_combo([0, 4, 8, 12, 16])
        four_kind = classify_combo([0, 1, 2, 3, 4])
        self.assertTrue(combo_beats(straight_flush, four_kind))

    def test_legal_actions_include_pass(self):
        hand = sort_cards([0, 1, 2, 3, 4])  # contains 3♦
        actions = legal_actions_from_hand(hand, current=None)
        # Starting trick: pass exists but will be filtered by env first turn; still present here.
        self.assertTrue(any(a.combo_type == "single" for a in actions))
        self.assertTrue(any(a.combo_type == "pass" for a in actions))


if __name__ == "__main__":
    unittest.main()
