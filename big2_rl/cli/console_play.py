import argparse
from pathlib import Path
from typing import List, Optional

import torch

from big2_rl.agents.ppo_agent import PPOAgent
from big2_rl.agents.rule_based import RuleBasedAgent
from big2_rl.game.cards import card_str, pretty_cards
from big2_rl.game.env import BigTwoEnv


def describe_state(env: BigTwoEnv, state, show_hands: bool, history: List[str], use_color: bool):
    print("\n" + "=" * 50)
    print("                BIG TWO (console)")
    print("=" * 50)
    current_combo = state.info.get("current_combo")
    on_table = current_combo.describe() if current_combo else "Empty (new trick)"
    print(f"Current player: P{env.current_player}    Passes: {state.info.get('passes_in_row', 0)}")
    print(f"On table: {on_table}")
    print("Hand sizes: " + " | ".join(f"P{i}:{len(h):02d}" for i, h in enumerate(env.hands)))

    if show_hands:
        print("\nHands:")
        for i, h in enumerate(env.hands):
            prefix = "[YOU ]" if i == 0 else f"[P{i:>2}]"
            print(f"{prefix} {render_cards(h, use_color)}")
    else:
        # Always show your own hand visibly
        print(f"\n[YOU ] {render_cards(env.hands[0], use_color)}")

    if state.events:
        print("\nRecent moves:")
        for e in state.events:
            history.append(e)
            print(f"  {e}")
    elif history:
        print("\nNo new moves; last was:", history[-1])
    print("=" * 50)


def load_agent(checkpoint: Path, obs_dim: int, device: str) -> PPOAgent:
    agent = PPOAgent(obs_dim, device=device)
    agent.model.load_state_dict(torch.load(checkpoint, map_location=device))
    return agent


def render_cards(cards, use_color: bool):
    """Render cards in a compact bracketed form: [3D][4C][AS], optionally colored by suit."""
    if not use_color:
        return " ".join(f"[{card_str(c)}]" for c in cards)
    suit_color = {"D": "\033[91m", "H": "\033[91m", "C": "\033[92m", "S": "\033[94m"}
    reset = "\033[0m"
    parts = []
    for c in cards:
        s = card_str(c)
        color = suit_color.get(s[-1], "")
        parts.append(f"[{color}{s}{reset}]")
    return " ".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Console play/test for Big Two with full visibility.")
    parser.add_argument("--players", type=int, default=4, choices=[3, 4], help="Number of players (3 or 4)")
    parser.add_argument("--seed", type=int, default=None, help="Shuffle seed")
    parser.add_argument("--checkpoint", type=Path, default=None, help="PPO checkpoint for autopilot/self-play")
    parser.add_argument("--autopilot", action="store_true", help="Let PPO play for you (seat 0)")
    parser.add_argument("--device", type=str, default="cpu", help="torch device")
    parser.add_argument("--show-hands", action="store_true", help="Print all players' hands for debugging")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors in card rendering")
    args = parser.parse_args()

    env = BigTwoEnv(num_players=args.players, rule_agent_cls=RuleBasedAgent, seed=args.seed)
    state = env.reset(seed=args.seed)
    history: List[str] = []
    use_color = not args.no_color
    agent: Optional[PPOAgent] = None
    if args.checkpoint:
        agent = load_agent(args.checkpoint, len(state.observation), args.device)
        print(f"Loaded checkpoint: {args.checkpoint}")

    while True:
        describe_state(env, state, args.show_hands, history, use_color)
        if state.done:
            print(f"\nGame over. Winner: P{env.winner}")
            break

        legal_actions = state.legal_actions
        print("\nYour legal actions:")
        for idx, act in enumerate(legal_actions):
            print(f"[{idx}] {act.describe()}")

        if args.autopilot and agent is not None:
            action_out = agent.act(torch.from_numpy(state.observation).float(), legal_actions, deterministic=False)
            action = action_out.action
            print(f"Autopilot selects: {action.describe()}")
        else:
            choice = input("Select action index (or 'q' to quit): ").strip()
            if choice.lower() == "q":
                print("Quitting.")
                break
            try:
                idx = int(choice)
                action = legal_actions[idx]
            except (ValueError, IndexError):
                print("Invalid choice, try again.")
                continue

        state = env.step(action)


if __name__ == "__main__":
    main()
