import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

# Ensure project root is on PYTHONPATH when launched via `streamlit run`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from big2_rl.agents.ppo_agent import PPOAgent
from big2_rl.agents.rule_based import RuleBasedAgent
from big2_rl.game.cards import pretty_cards
from big2_rl.game.env import BigTwoEnv
from big2_rl.utils.vis import (
    image_bytes,
    render_hand,
    render_table_scene,
    CARD_SIZE_MAIN,
)


@lru_cache(maxsize=4)
def load_agent(checkpoint: str, obs_dim: int, device: str = "cpu") -> PPOAgent:
    agent = PPOAgent(obs_dim, device=device)
    state_dict = torch.load(checkpoint, map_location=device)
    agent.model.load_state_dict(state_dict)
    return agent


def init_session():
    if "env" not in st.session_state:
        env = BigTwoEnv(rule_agent_cls=RuleBasedAgent)
        st.session_state.env = env
        st.session_state.state = env.reset()
        st.session_state.history = []
        st.session_state.autopilot = False
        st.session_state.agent_ckpt = ""


def main():
    st.set_page_config(page_title="Big Two RL", layout="wide")
    init_session()
    env: BigTwoEnv = st.session_state.env
    state = st.session_state.state

    st.sidebar.header("Controls")
    mode = st.sidebar.radio("Mode", ["Play", "Training dashboard"])
    st.sidebar.checkbox("Autopilot RL (seat 0)", value=st.session_state.autopilot, key="autopilot")
    default_ckpt = st.session_state.get("agent_ckpt") or next(
        (str(p) for p in Path("runs/checkpoints").glob("agent_ep2000.pt")), ""
    )
    ckpt_path = st.sidebar.text_input("Checkpoint path", value=default_ckpt)
    if ckpt_path:
        st.session_state.agent_ckpt = ckpt_path

    if mode == "Play":
        st.title("Big Two: Human vs Bots")
        current_combo = state.info.get("current_combo")
        top1, top2, top3, top4 = st.columns(4)
        with top1:
            label = f"P{env.current_player}" + (" (Your turn)" if env.current_player == 0 else "")
            st.metric("Current player", label)
        with top2:
            st.metric("Passes in row", state.info.get("passes_in_row", 0))
        with top3:
            st.metric("On table", current_combo.describe() if current_combo else "Empty")
        with top4:
            st.metric("Your cards left", len(env.hands[0]))

        col_board, col_actions = st.columns([2, 1])

        # ---------------------------- Board / table ---------------------------- #
        with col_board:
            st.subheader("Table")
            st.caption("Table (2D view)")

            opp_counts = [len(env.hands[i]) for i in range(1, len(env.hands))]
            table_cards = list(current_combo.cards) if current_combo and current_combo.cards else []

            # No player hand inside felt; we show it separately below.
            table_img = render_table_scene([], opp_counts, table_cards)

            if current_combo:
                last_move = next((e for e in reversed(st.session_state.history) if e.strip()), "")
                caption = f"On table: {current_combo.describe()} " + (f"({last_move})" if last_move else "")
            else:
                caption = "Empty table"

            st.image(image_bytes(table_img), caption=caption,  use_container_width=True)

            # Hand view
            st.subheader("Your hand (2D)")
            hand_img = render_hand(env.hands[0], size_per_card=CARD_SIZE_MAIN, gap=6)
            st.image(image_bytes(hand_img), caption="Your hand",  use_container_width=True)
            st.caption(pretty_cards(env.hands[0]))

            # History
            st.subheader("Last moves (latest first)")
            if state.events:
                st.session_state.history.extend(state.events)
                state.events = []
            history = list(reversed(st.session_state.history[-20:]))
            if history:
                st.dataframe({"Move": history}, hide_index=True)
            else:
                st.info("No moves yet.")

        # ---------------------------- Actions / controls ----------------------- #
        with col_actions:
            st.subheader("Play a move")
            legal_actions = sorted(state.legal_actions, key=lambda a: (a.size, a.combo_type, a.key))

            if not legal_actions:
                st.info("No legal actions available.")
            else:
                st.caption("Pick a move; preview shows the cards")

                if st.session_state.autopilot and ckpt_path and os.path.exists(ckpt_path):
                    # RL agent autopilot
                    agent = load_agent(ckpt_path, len(state.observation))
                    action_out = agent.act(
                        torch.from_numpy(state.observation).float(),
                        legal_actions,
                        deterministic=False,
                    )
                    chosen = action_out.action
                    st.write(f"RL agent proposes: {chosen.describe()}")

                    if chosen.cards:
                        preview = render_hand(list(chosen.cards), size_per_card=CARD_SIZE_MAIN, gap=6)
                        # no width => displayed at its native resolution (no ugly scaling)
                        st.image(image_bytes(preview), caption="Proposed move")

                    if st.button("Apply RL move"):
                        st.session_state.history.append(f"P0: {chosen.describe()}")
                        st.session_state.state = env.step(chosen)
                        st.rerun()

                else:
                    # Manual play
                    idx = st.selectbox(
                        "Select action",
                        options=list(range(len(legal_actions))),
                        format_func=lambda i: legal_actions[i].describe(),
                    )
                    chosen = legal_actions[idx]

                    if chosen.cards:
                        preview = render_hand(list(chosen.cards), size_per_card=CARD_SIZE_MAIN, gap=6)
                        st.image(image_bytes(preview), caption=f"Selected: {chosen.describe()}")

                    st.write("")  # spacing

                    if st.button("Play action"):
                        st.session_state.history.append(f"P0: {chosen.describe()}")
                        st.session_state.state = env.step(chosen)
                        st.rerun()

            st.write("")  # spacing

            if st.button("Reset game"):
                st.session_state.state = env.reset()
                st.session_state.history = []
                st.rerun()

            if st.session_state.state.done:
                st.success(f"Game over. Winner: Player {env.winner}")
                st.session_state.history.append(f"Winner: Player {env.winner}")

    else:
        # ---------------------------- Training dashboard ---------------------- #
        st.title("Training Dashboard")
        metrics_path = os.path.join("runs", "metrics.csv")
        if os.path.exists(metrics_path):
            df = pd.read_csv(metrics_path)
            st.subheader("Win rate")
            st.line_chart(df.set_index("episode")[["win_rate"]])
            st.subheader("Loss terms")
            st.line_chart(df.set_index("episode")[["policy_loss", "value_loss"]])
        else:
            st.info("No metrics.csv found. Run training to populate logs.")


if __name__ == "__main__":
    main()
