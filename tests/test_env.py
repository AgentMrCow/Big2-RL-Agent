import unittest

from big2_rl.agents.rule_based import RuleBasedAgent
from big2_rl.game.env import BigTwoEnv


class TestEnv(unittest.TestCase):
    def test_first_player_has_three_diamond(self):
        env = BigTwoEnv(seed=123, rule_agent_cls=RuleBasedAgent)
        state = env.reset(seed=123)
        self.assertEqual(env.start_player, next(i for i, h in enumerate(env.initial_hands) if 0 in h))

    def test_episode_finishes(self):
        env = BigTwoEnv(seed=321, rule_agent_cls=RuleBasedAgent)
        state = env.reset()
        steps = 0
        while not state.done and steps < 500:
            legal = state.legal_actions
            action = legal[0]
            state = env.step(action)
            steps += 1
        self.assertTrue(state.done)
        self.assertIsNotNone(env.winner)


if __name__ == "__main__":
    unittest.main()
