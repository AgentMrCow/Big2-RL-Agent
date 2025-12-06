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
from big2_rl.utils.vis import image_bytes, render_card, render_hand, render_back_row


@lru_cache(maxsize=4)
def load_agent(checkpoint: str, obs_dim: int, device: str = "cpu") -> PPOAgent:
    agent = PPOAgent(obs_dim, device=device)
    state_dict = torch.load(checkpoint, map_location=device)
    agent.model.load_state_dict(state_dict)
    return agent


def action_display(actions):
    return [f"{i}: {a.describe()}" for i, a in enumerate(actions)]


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
        top1, top2, top3, top4 = st.columns(4)
        current_combo = state.info.get("current_combo")
        with top1:
            st.metric("Current player", f"P{env.current_player}")
        with top2:
            st.metric("Passes in row", state.info.get("passes_in_row", 0))
        with top3:
            st.metric("On table", current_combo.describe() if current_combo else "Empty")
        with top4:
            st.metric("Your cards left", len(env.hands[0]))

        col_board, col_actions = st.columns([2, 1])

        with col_board:
            st.subheader("Table")
            table_cols = st.columns(3)
            with table_cols[1]:
                st.caption("Opponents")
                opps = env.hands[1:]
                if opps:
                    opp_row = st.columns(len(opps))
                    for idx, ocol in enumerate(opp_row, start=1):
                        with ocol:
                            ocol.image(
                                image_bytes(render_back_row(len(env.hands[idx]), size_per_card=(70, 110), gap=6)),
                                caption=f"P{idx} ({len(env.hands[idx])} cards)",
                                width="stretch",
                            )
                st.caption("On table")
                if current_combo and current_combo.cards:
                    st.caption(current_combo.describe())
                else:
                    st.info("Empty (new trick)")
                # 3D view removed; show 2D table
                if current_combo and current_combo.cards:
                    st.image(
                        image_bytes(render_hand(list(current_combo.cards), size_per_card=(100, 150), gap=10)),
                        caption=current_combo.describe(),
                        width="stretch",
                    )

            st.subheader("Your hand (2D)")
            hand_img = render_hand(env.hands[0])
            st.image(image_bytes(hand_img), caption="Your hand", width="stretch")
            st.caption(pretty_cards(env.hands[0]))

            st.subheader("Last moves (latest first)")
            if state.events:
                st.session_state.history.extend(state.events)
                state.events = []
            history = list(reversed(st.session_state.history[-20:]))
            if history:
                st.dataframe({"Move": history}, hide_index=True)
            else:
                st.info("No moves yet.")

        with col_actions:
            st.subheader("Play a move")
            legal_actions = state.legal_actions
            if not legal_actions:
                st.info("No legal actions available.")
            else:
                if st.session_state.autopilot and ckpt_path and os.path.exists(ckpt_path):
                    agent = load_agent(ckpt_path, len(state.observation))
                    action_out = agent.act(torch.from_numpy(state.observation).float(), legal_actions, deterministic=False)
                    chosen = action_out.action
                    st.write(f"RL agent proposes: {chosen.describe()}")
                    if chosen.cards:
                        st.image(image_bytes(render_hand(list(chosen.cards), size_per_card=(90, 130), gap=6)), caption="RL move")
                    if st.button("Apply RL move"):
                        st.session_state.history.append(f"P0: {chosen.describe()}")
                        st.session_state.state = env.step(chosen)
                        st.rerun()
                else:
                    idx = st.selectbox(
                        "Select action", options=list(range(len(legal_actions))), format_func=lambda i: legal_actions[i].describe()
                    )
                    if st.button("Play action"):
                        chosen = legal_actions[idx]
                        st.session_state.history.append(f"P0: {chosen.describe()}")
                        st.session_state.state = env.step(chosen)
                        st.rerun()
            if st.button("Reset game"):
                st.session_state.state = env.reset()
                st.session_state.history = []
                st.rerun()
            if st.session_state.state.done:
                st.success(f"Game over. Winner: Player {env.winner}")
                st.session_state.history.append(f"Winner: Player {env.winner}")
    else:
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
