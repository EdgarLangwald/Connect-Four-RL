# Connect Four RL Project

A reinforcement learning project where an agent learns to play Connect Four through self-play. The approach is REINFORCE with GAE.

## Structure
- `environment.py` — Connect Four game logic (`Environment`) and simplified connect-three variant (`Small_Environment`: 3×7 board, middle 3 cols only 2 tall)
- `model.py` — Neural networks (`Policy` for 6×7, `SmallPolicy` for 3×7 and random model)
- `play.py` — Everything for rendering games (replay, human vs ai, ai vs ai) with nice visual UI
- `main.ipynb` — Training loop and experiments
- `main.py` — Where claude can run code from to debug or test. Free to delete, edit or rewrite at any time.
- `train.py`— Training loop with GAE

update this file structure as you write new code that's meant to stay.
Run script from C:\Users\edgar\Projekte\Python\Machine_Learning_venv\Scripts