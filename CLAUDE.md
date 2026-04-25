# Connect Four RL Project

A reinforcement learning project where an agent learns to play Connect Four through self-play. The approach is REINFORCE with a state value baseline.

## Structure
- `environment.py` — Connect Four game logic (`Environment`) and simplified connect-three variant (`Small_Environment`: 3×7 board, middle 3 cols only 2 tall)
- `model.py` — Neural networks (`Policy` for 6×7, `SmallPolicy` for 3×7), `step`, `train`, and `eval_vs_untrained`
- `play.py` — `play_game` (human vs agent or agent vs agent) and `show_game` (interactive replay)
- `main.ipynb` — Training loop and experiments
- `main.py` — where claude can run code from to debug or test. Free to delete and rewrite code at any time.

update this file structure as you write new code that's meant to stay.
Run script from C:\Users\edgar\Projekte\Python\Machine_Learning_venv\Scripts