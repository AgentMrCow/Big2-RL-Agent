# Big Two Deep RL Project

End-to-end Big Two card game with a rule-based baseline, PPO self-play agent, training loop, and Streamlit UI for gameplay and metrics.

## Setup
```bash
python3 -m venv .venv
. .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

## Train PPO (self-play vs. rule-based bots)
```bash
.venv/bin/python -m big2_rl.training.run --episodes 200 --logdir runs --device cpu
```
- Checkpoints: `runs/checkpoints/agent_ep*.pt`
- Metrics CSV: `runs/metrics.csv`
- Quick eval of a checkpoint:
```bash
.venv/bin/python -m big2_rl.training.eval --checkpoint runs/checkpoints/agent_ep200.pt --episodes 50
```

## Streamlit App (play and visualize training)
```bash
.venv/bin/streamlit run big2_rl/ui/streamlit_app.py
```
- Play tab: human (seat 0) vs. bots, optionally load a checkpoint and toggle RL autopilot.
- Training dashboard: plots win rate and losses from `runs/metrics.csv`.
- Uses rendered card faces (tilted for a 3D feel) and card backs for opponents. (3D STL preview removed because textures aren’t supported.)

## Console Mode (full visibility for testing)
```bash
.venv/bin/python -m big2_rl.cli.console_play --players 4 --seed 1 --show-hands --checkpoint runs/checkpoints/agent_ep2000.pt --autopilot
```
- Shows all player hands, table state, and move log in the terminal.
- Use `--show-hands` for full info; omit to hide others’ cards.
- Cards render in suit colors; add `--no-color` if your terminal doesn’t support ANSI.
- With `--autopilot`, PPO plays seat 0 using the provided checkpoint.

## Project Structure
- `big2_rl/game/` – card utilities, combo classification, Big Two environment.
- `big2_rl/agents/` – rule-based baseline and PPO policy/value model.
- `big2_rl/training/` – PPO trainer and CLI entry.
- `big2_rl/ui/` – Streamlit app for gameplay + metrics.
- `runs/` – sample training logs and checkpoint (`agent_ep10.pt`).

## Notes on Rules & State
- Supports 3–4 players; player with `3♦` starts the first trick.
- Legal plays: singles, pairs, triples, and five-card combos (straight, flush, full house, four-of-a-kind, straight flush); pass allowed except on a fresh trick.
- Five-card comparisons follow Big Two ordering: straight < flush < full house < four-of-a-kind < straight flush; ties break by combo high card.

## Tests
```bash
.venv/bin/python -m unittest discover -s tests
```

## Quick Demo
1) Activate venv and run the training command once (creates metrics + checkpoint).
2) Start Streamlit, load `runs/checkpoints/agent_ep10.pt`, toggle RL autopilot, and play a game.
