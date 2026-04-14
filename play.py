from environment import Environment
from model import Policy
from IPython.display import clear_output
import sys, time, torch, statistics

def play_game(pol : Policy, env : Environment, pol2 = None, play_as = 1, device="cpu"):
    pol.to(device)
    if pol2 is not None:
        pol2.to(device)
    env.clear()
    moves = []
    with torch.no_grad():
        while env.winner == 0:
            if play_as == env.current_player:
                obs, mask = env.get_obs(env.current_player)
                dist, _ = pol(obs.to(device), mask.to(device))
                action = dist.sample().item()
                env.play(action)
            elif pol2 is not None:
                obs, mask = env.get_obs(env.current_player)
                dist, _ = pol2(obs.to(device), mask.to(device))
                action = dist.sample().item()
                env.play(action)
            else:
                mask = torch.tensor(env.board[0]) == 0
                valid = [str(c + 1) for c in range(env.m) if mask[c]]
                while True:
                    clear_output(wait=False)
                    sys.stdout.flush()
                    env.show_board()
                    raw = input(f"Your move {{{', '.join(valid)}}}: ").strip()
                    if not raw.isdigit():
                        continue
                    col = int(raw) - 1
                    if not (0 <= col < env.m) or not mask[col]:
                        continue
                    action = col
                    break
                env.play(action)
            clear_output(wait=False)
            sys.stdout.flush()
            env.show_board()
            moves.append(action)
    return moves

def evaluate(model, opponent=None, n_games=100, print_boards=0, device="cpu", verbose=True):
    model.to(device)
    model.eval()
    if opponent is not None:
        opponent.to(device)
        opponent.eval()

    wins, draws, losses = 0, 0, 0
    game_lengths = []
    boards_to_print = []  # (board, model_player, winner, length)

    with torch.no_grad():
        for game_idx in range(n_games):
            model_player = 1 if game_idx < n_games // 2 else 2
            env = Environment()

            while env.winner == 0:
                cur = env.current_player
                obs, mask = env.get_obs(cur)
                obs, mask = obs.to(device), mask.to(device)

                if cur == model_player:
                    action = model(obs, mask)[0].sample().item()
                elif opponent is not None:
                    action = opponent(obs, mask)[0].sample().item()
                else:
                    action = torch.distributions.Categorical(probs=mask.float()).sample().item()

                env.play(action)

            length = sum(env.board[r][c] != 0 for r in range(env.n) for c in range(env.m))
            game_lengths.append(length)

            if env.winner == model_player:
                wins += 1
                outcome = "W"
            elif env.winner == -1:
                draws += 1
                outcome = "D"
            else:
                losses += 1
                outcome = "L"

            if print_boards > 0 and len(boards_to_print) < print_boards:
                boards_to_print.append((
                    [row[:] for row in env.board],
                    model_player,
                    outcome,
                    length
                ))

    if verbose:
        print(f"{n_games} games — {wins}W {draws}D {losses}L")
        print(f"game length — min: {min(game_lengths)}, max: {max(game_lengths)}, "
              f"avg: {statistics.mean(game_lengths):.1f}, median: {statistics.median(game_lengths):.1f}")
        symbols = {0: "."}
        for board, model_player, outcome, length in boards_to_print:
            symbols[model_player] = "X"
            symbols[3 - model_player] = "O"
            print(f"\n[{outcome}, {length} moves, model={'first' if model_player == 1 else 'second'}]")
            for row in board:
                print("|" + "|".join(symbols[c] for c in row) + "|")
            print("+" + "-" * (2 * len(board[0]) - 1) + "+")
    else:
        print(f"{wins}W")

def show_game(env, moves):
    step = 0
    while True:
        clear_output(wait=False)
        sys.stdout.flush()
        env.clear()
        for move in moves[:step]:
            env.play(move)
        env.show_board()
        if step == len(moves):
            print("End of game.")
        else:
            print(f"Move {step}/{len(moves)}")
        sys.stdout.flush()
        cmd = input("Enter → b ← q quit: ").strip().lower()
        if cmd == "" and step < len(moves):
            step += 1
        elif cmd == "b" and step > 0:
            step -= 1
        elif cmd == "q":
            break
