# Connect Four RL Project

A reinforcement learning project where an agent learns to play Connect Four through self-play. The approach is REINFORCE with a state value baseline.

## Structure
- `environment.py` — Connect Four game logic and RL environment
- `model.py` — Neural network (`Policy`), `step`, `train`, and `eval_vs_untrained`
- `play.py` — `play_game` (human vs agent or agent vs agent) and `show_game` (interactive replay)
- `main.ipynb` — Training loop and experiments
- `main.py` — where claude can run code from to debug or test

update this file structure as you write new code that's meant to stay