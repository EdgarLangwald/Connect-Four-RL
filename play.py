import copy
import os
import pickle
import statistics
from datetime import datetime

import ipywidgets as widgets
import torch
from IPython.display import display

from environment import Environment
from model import Policy, SmallPolicy, Random


# ── File / model utilities ────────────────────────────────────────────────────

def _file_dialog(title, filetypes, initialdir):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes('-topmost', 1)
        path = filedialog.askopenfilename(
            title=title, filetypes=filetypes,
            initialdir=initialdir if os.path.isdir(initialdir) else os.getcwd()
        )
        root.destroy()
        return path or None
    except Exception:
        return None


def _save_dialog(title, filetypes, initialdir, default_name):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes('-topmost', 1)
        path = filedialog.asksaveasfilename(
            title=title, filetypes=filetypes, defaultextension='.pkl',
            initialdir=initialdir if os.path.isdir(initialdir) else os.getcwd(),
            initialfile=default_name
        )
        root.destroy()
        return path or None
    except Exception:
        return None


def _load_model(path):
    try:
        state = torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        state = torch.load(path, map_location='cpu')
    model = Policy() if 'conv2.weight' in state else SmallPolicy()
    model.load_state_dict(state)
    model.cpu()
    model.eval()
    return model



# ── Game session (state + navigation logic) ───────────────────────────────────

class _Session:
    def __init__(self, env, m1, m2, human_player, recorded):
        self.env = copy.deepcopy(env)
        self.env.clear()
        self.m1 = m1                  # model for player 1, or None
        self.m2 = m2                  # model for player 2, or None
        self.human_player = human_player
        self.recorded = recorded      # list[int] in watch mode, else None
        self.history: list[int] = []
        self.future:  list[int] = []
        if recorded is not None:
            self.mode = 'watch'
        elif human_player is not None:
            self.mode = 'human'
        else:
            self.mode = 'ai'

    def is_human_turn(self):
        return self.mode == 'human' and self.env.current_player == self.human_player

    def can_back(self):
        return bool(self.history)

    def can_forward(self):
        if self.mode == 'watch':
            return len(self.history) < len(self.recorded)
        if self.future:
            return True
        if self.env.winner != 0:
            return False
        if self.mode == 'ai':
            return True
        return not self.is_human_turn()  # human mode: AI's turn

    def has_future(self):
        return self.mode != 'watch' and bool(self.future)

    def forward_is_new(self):
        """True when → will generate a brand-new move (not replay from history)."""
        return self.mode != 'watch' and not self.future and self.env.winner == 0

    def step_forward(self):
        """Advance one move. Returns True on success."""
        if self.mode == 'watch':
            idx = len(self.history)
            if idx >= len(self.recorded):
                return False
            self._commit(self.recorded[idx])
            return True

        if self.future:
            self._commit(self.future.pop(0))
            return True

        if self.env.winner != 0:
            return False

        cur = self.env.current_player
        model = self.m1 if cur == 1 else self.m2
        if model is None:
            return False  # human's turn — can't auto-advance
        dev = next(model.parameters()).device
        with torch.no_grad():
            obs, mask = self.env.get_obs(cur)
            dist, _ = model(obs.to(dev), mask.to(dev))
            col = dist.sample().item()
        self._commit(col)
        return True

    def step_back(self):
        if not self.history:
            return False
        col = self.history.pop()
        if self.mode != 'watch':
            self.future.insert(0, col)
        self.env.clear()
        for c in self.history:
            self.env.play(c)
        return True

    def play_human(self, col):
        if not self.is_human_turn() or self.env.winner != 0:
            return False
        if self.env.board[self.env.min_row[col]][col] != 0:
            return False
        self._commit(col)
        self.future = []
        return True

    def clear_future(self):
        self.future = []

    def _commit(self, col):
        self.env.play(col)
        self.history.append(col)


# ── UI ────────────────────────────────────────────────────────────────────────

class _UI:
    C1      = '#e53935'   # player 1 — red
    C2      = '#fdd835'   # player 2 — yellow
    EMPTY   = '#546e7a'
    BLOCKED = '#1a1a2e'
    BG      = '#0d1b2a'
    SZ      = 58          # cell diameter px

    def __init__(self, env):
        self._proto      = env
        self._envname    = type(env).__name__
        self._sess       = None
        self._rematch_fn = None
        self._end_shown  = False
        self._v1         = None   # value estimate for player 1 (from their model)
        self._v2         = None   # value estimate for player 2 (from their model)
        self._box        = widgets.VBox([])
        display(self._box)
        self._main_menu()

    # ── Menu screens ─────────────────────────────────────────────────────────

    def _main_menu(self):
        w = widgets.Button(description='Watch Game', button_style='info',
                           layout=widgets.Layout(width='140px', height='40px'))
        p = widgets.Button(description='Play', button_style='success',
                           layout=widgets.Layout(width='140px', height='40px'))
        w.on_click(lambda _: self._watch_flow())
        p.on_click(lambda _: self._play_flow())
        self._set([
            widgets.HTML('<h3 style="margin:4px 0 14px 0">Connect Four</h3>'),
            widgets.HBox([w, p]),
        ])

    def _watch_flow(self):
        path = _file_dialog('Select game file',
                            [('Pickle', '*.pkl'), ('All', '*.*')],
                            os.path.abspath('saves/games'))
        if not path:
            return
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            moves = data['moves'] if isinstance(data, dict) else data
        except Exception as e:
            self._error(f'Could not load file: {e}')
            return
        self._sess = _Session(copy.deepcopy(self._proto), None, None, None, moves)
        self._open_game()

    def _play_flow(self):
        path = _file_dialog('Select model',
                            [('PyTorch model', '*.pt'), ('All', '*.*')],
                            os.path.abspath('saves'))
        if not path:
            return
        try:
            m1 = _load_model(path)
        except Exception as e:
            self._error(f'Could not load model: {e}')
            return
        self._model_menu(m1, os.path.basename(path))

    def _model_menu(self, m1, n1):
        back  = self._back_btn(self._main_menu)
        start = widgets.Button(description='Start', button_style='success',
                               layout=widgets.Layout(width='110px', height='40px'))
        opp   = widgets.Button(description='Choose Opponent', button_style='warning',
                               layout=widgets.Layout(width='168px', height='40px'))
        start.on_click(lambda _: self._pick_side_human(m1, n1))
        opp.on_click(lambda _: self._pick_opponent(m1, n1))
        self._set([widgets.HTML(f'<b>Model:</b> {n1}'),
                   widgets.HBox([start, opp]), back])

    def _pick_side_human(self, ai, n1):
        back = self._back_btn(lambda: self._model_menu(ai, n1))
        p1 = widgets.Button(description='Player 1', button_style='danger',
                            layout=widgets.Layout(width='120px', height='40px'))
        p2 = widgets.Button(description='Player 2', button_style='warning',
                            layout=widgets.Layout(width='120px', height='40px'))
        rematch = lambda: self._pick_side_human(ai, n1)
        p1.on_click(lambda _: self._start_human(ai, 1, rematch))
        p2.on_click(lambda _: self._start_human(ai, 2, rematch))
        self._set([widgets.HTML('<b>You play as:</b>'),
                   widgets.HBox([p1, p2]), back])

    def _pick_opponent(self, m1, n1):
        path = _file_dialog('Select opponent model',
                            [('PyTorch model', '*.pt'), ('All', '*.*')],
                            os.path.abspath('saves'))
        if not path:
            return
        try:
            m2 = _load_model(path)
        except Exception as e:
            self._error(f'Could not load model: {e}')
            return
        self._pick_side_ai(m1, n1, m2, os.path.basename(path))

    def _pick_side_ai(self, m1, n1, m2, n2):
        back = self._back_btn(lambda: self._model_menu(m1, n1))
        p1 = widgets.Button(description='Player 1', button_style='danger',
                            layout=widgets.Layout(width='120px', height='40px'))
        p2 = widgets.Button(description='Player 2', button_style='warning',
                            layout=widgets.Layout(width='120px', height='40px'))
        rematch = lambda: self._pick_side_ai(m1, n1, m2, n2)
        p1.on_click(lambda _: self._start_ai(m1, m2, rematch))
        p2.on_click(lambda _: self._start_ai(m2, m1, rematch))
        self._set([widgets.HTML(f'<b>{n1}</b> plays as:'),
                   widgets.HBox([p1, p2]), back])

    def _start_human(self, ai, human_p, rematch_fn):
        self._rematch_fn = rematch_fn
        m1 = None if human_p == 1 else ai
        m2 = None if human_p == 2 else ai
        self._sess = _Session(copy.deepcopy(self._proto), m1, m2, human_p, None)
        self._open_game()

    def _start_ai(self, m1, m2, rematch_fn):
        self._rematch_fn = rematch_fn
        self._sess = _Session(copy.deepcopy(self._proto), m1, m2, None, None)
        self._open_game()

    # ── Game screen ──────────────────────────────────────────────────────────

    def _open_game(self):
        self._compute_values()
        L = widgets.Layout
        self._w_status = widgets.HTML(self._status_html())
        self._w_board  = widgets.HTML(self._board_html())
        self._w_cols   = self._make_cols()

        self._b_back  = widgets.Button(description='←', layout=L(width='50px', height='40px'))
        self._b_fwd   = widgets.Button(description='→', layout=L(width='50px', height='40px'))
        self._b_clear = widgets.Button(description='×', button_style='danger',
                                       layout=L(width='50px', height='40px'))
        self._b_menu  = widgets.Button(description='Menu', layout=L(width='70px', height='40px'))

        self._b_back.on_click(lambda _: self._on_back())
        self._b_fwd.on_click(lambda _: self._on_fwd())
        self._b_clear.on_click(lambda _: self._on_clear())
        self._b_menu.on_click(lambda _: self._on_menu())

        nav = widgets.HBox([self._b_back, self._b_clear, self._b_fwd,
                            widgets.Label('   '), self._b_menu])
        self._end_shown  = False
        # layout: [status=0, cols=1, board=2, nav=3, (end_btns=4 when game over)]
        self._set([self._w_status, self._w_cols, self._w_board, nav])
        self._sync_nav()

    def _make_cols(self):
        s = self._sess
        env = s.env
        active = s.is_human_turn() and env.winner == 0
        btns = []
        for c in range(env.m):
            full = env.board[env.min_row[c]][c] != 0
            b = widgets.Button(description=str(c + 1),
                               disabled=not active or full,
                               layout=widgets.Layout(width=f'{self.SZ + 6}px', height='28px'))
            b.on_click(lambda _, c=c: self._on_col(c))
            btns.append(b)
        return widgets.HBox(btns)

    def _sync_nav(self):
        s = self._sess
        self._b_back.disabled = not s.can_back()
        self._b_fwd.disabled  = not s.can_forward()
        self._b_fwd.button_style = 'success' if s.forward_is_new() else ''
        self._b_clear.layout.display = '' if s.has_future() else 'none'

    def _redraw(self):
        self._compute_values()
        self._w_status.value = self._status_html()
        self._w_board.value  = self._board_html()
        new_cols = self._make_cols()
        ch = list(self._box.children)
        ch[1] = new_cols
        # Remove end-game row if the user navigated back to a live state
        if self._end_shown and self._sess.env.winner == 0:
            ch = ch[:4]
            self._end_shown = False
        self._box.children = ch
        self._w_cols = new_cols
        self._sync_nav()

    # ── Event handlers ───────────────────────────────────────────────────────

    def _on_col(self, col):
        s = self._sess
        if not s.play_human(col):
            return
        self._redraw()
        if s.env.winner != 0:
            self._on_game_over()

    def _on_fwd(self):
        s = self._sess
        if not s.step_forward():
            return
        self._redraw()
        if s.env.winner != 0:
            self._on_game_over()

    def _on_back(self):
        self._sess.step_back()
        self._redraw()

    def _on_clear(self):
        s = self._sess
        s.clear_future()
        self._redraw()
        if s.mode == 'human' and not s.is_human_turn() and s.env.winner == 0:
            self._ai_step()

    def _on_menu(self):
        self._main_menu()

    def _ai_step(self):
        s = self._sess
        if s.env.winner != 0:
            return
        if s.step_forward():
            self._redraw()
            if s.env.winner != 0:
                self._on_game_over()

    def _on_game_over(self):
        self._show_end_btns()

    def _show_end_btns(self):
        if self._end_shown:
            return
        L = widgets.Layout
        export_btn = widgets.Button(description='Export Game', button_style='info',
                                    layout=L(width='120px', height='36px'))
        again_btn  = widgets.Button(description='Play Again', button_style='success',
                                    layout=L(width='110px', height='36px'))
        export_btn.on_click(lambda _: self._export_game())
        again_btn.on_click(lambda _: self._rematch_fn() if self._rematch_fn else None)
        ch = list(self._box.children)
        ch.append(widgets.HBox([export_btn, again_btn]))
        self._box.children = ch
        self._end_shown = True

    def _export_game(self):
        s = self._sess
        if not s or not s.history:
            return
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        path = _save_dialog('Export game',
                            [('Pickle', '*.pkl'), ('All', '*.*')],
                            os.path.abspath('saves/games'),
                            f'game_{ts}.pkl')
        if not path:
            return
        with open(path, 'wb') as f:
            pickle.dump({'moves': s.history, 'env': self._envname}, f)

    # ── Rendering ────────────────────────────────────────────────────────────

    def _compute_values(self):
        s = self._sess
        if s is None:
            self._v1 = self._v2 = None
            return
        env = s.env
        for player, attr in [(1, '_v1'), (2, '_v2')]:
            model = s.m1 if player == 1 else s.m2
            if model is None:
                setattr(self, attr, None)
                continue
            try:
                dev = next(model.parameters()).device
            except StopIteration:
                setattr(self, attr, None)
                continue
            with torch.no_grad():
                obs, _ = env.get_obs(player)
                _, val = model(obs.to(dev))
            setattr(self, attr, val.item())

    def _value_bar_html(self, value, color, height):
        fill = max(0.0, min(100.0, (value + 1) / 2 * 100))
        return (
            f'<div style="width:16px;height:{height}px;background:#1a1a2e;'
            f'border-radius:6px;position:relative;overflow:hidden">'
            f'<div style="position:absolute;bottom:0;width:100%;height:{fill:.1f}%;'
            f'background:{color}"></div>'
            f'</div>'
        )

    def _board_html(self):
        if self._sess is None:
            return ''
        env = self._sess.env
        mr = env.min_row
        SZ = self.SZ
        rows = []
        for r in range(env.n):
            cells = []
            for c in range(env.m):
                if r < mr[c]:
                    color = self.BLOCKED
                else:
                    v = env.board[r][c]
                    color = (self.EMPTY, self.C1, self.C2)[v]
                cells.append(
                    f'<td style="padding:3px">'
                    f'<div style="width:{SZ}px;height:{SZ}px;border-radius:50%;'
                    f'background:{color};box-shadow:inset 0 3px 6px rgba(0,0,0,.5)">'
                    f'</div></td>'
                )
            rows.append('<tr>' + ''.join(cells) + '</tr>')
        table = (
            f'<table style="border-collapse:collapse;background:{self.BG};'
            f'padding:10px;border-radius:12px;box-shadow:0 4px 12px rgba(0,0,0,.4)">'
            + ''.join(rows) + '</table>'
        )
        bar_h = env.n * (SZ + 6) + 20
        left  = self._value_bar_html(self._v1, self.C1, bar_h) if self._v1 is not None else ''
        right = self._value_bar_html(self._v2, self.C2, bar_h) if self._v2 is not None else ''
        return (f'<div style="display:inline-flex;align-items:center;gap:8px">'
                f'{left}{table}{right}</div>')

    def _status_html(self):
        s = self._sess
        if s is None:
            return ''
        env = s.env
        w = env.winner
        if w == 1:
            msg = f'<span style="color:{self.C1};font-weight:bold">Player 1 wins!</span>'
        elif w == 2:
            msg = f'<span style="color:{self.C2};font-weight:bold">Player 2 wins!</span>'
        elif w == -1:
            msg = '<b>Draw!</b>'
        else:
            p   = env.current_player
            clr = self.C1 if p == 1 else self.C2
            lbl = ('Your turn'
                   if s.mode == 'human' and p == s.human_player
                   else f"Player {p}'s turn")
            msg = f'<span style="color:{clr}">{lbl}</span>'

        note = ''
        if s.mode == 'watch':
            note = f'<small style="color:#888"> ({len(s.history)}/{len(s.recorded)})</small>'
        elif s.future:
            note = f'<small style="color:#888"> (+{len(s.future)} ahead)</small>'
        return f'<div style="font-size:14px;margin:6px 0">{msg}{note}</div>'

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _set(self, children):
        self._box.children = children

    def _back_btn(self, target):
        b = widgets.Button(description='← Back',
                           layout=widgets.Layout(width='90px', height='36px'))
        b.on_click(lambda _: target())
        return b

    def _error(self, msg):
        self._set([
            widgets.HTML(f'<span style="color:#e53935">{msg}</span>'),
            self._back_btn(self._main_menu),
        ])


def play(environment):
    """Open the Connect Four interactive UI in a Jupyter notebook."""
    _UI(environment)


# ── Evaluation utility (kept from previous version) ──────────────────────────

def evaluate(model, opponent=None, n_games=100, print_boards=0,
             device='cpu', verbose=True, env_cls=Environment):
    if opponent is None:
        opponent = Random()
    model.to(device)
    model.eval()
    opponent.to(device)
    opponent.eval()

    wins, draws, losses = 0, 0, 0
    game_lengths = []
    boards_to_print = []

    with torch.no_grad():
        for game_idx in range(n_games):
            model_player = 1 if game_idx < n_games // 2 else 2
            env = env_cls()
            while env.winner == 0:
                cur = env.current_player
                obs, mask = env.get_obs(cur)
                obs, mask = obs.to(device), mask.to(device)
                if cur == model_player:
                    action = model(obs, mask)[0].sample().item()
                else:
                    action = opponent(obs, mask)[0].sample().item()
                env.play(action)
            length = sum(env.board[r][c] != 0
                         for r in range(env.n) for c in range(env.m))
            game_lengths.append(length)
            if env.winner == model_player:
                wins += 1; outcome = 'W'
            elif env.winner == -1:
                draws += 1; outcome = 'D'
            else:
                losses += 1; outcome = 'L'
            if print_boards > 0 and len(boards_to_print) < print_boards:
                boards_to_print.append(([row[:] for row in env.board],
                                        model_player, outcome, length))

    if verbose:
        print(f'{n_games} games — {wins}W {draws}D {losses}L')
        print(f'game length — min: {min(game_lengths)}, max: {max(game_lengths)}, '
              f'avg: {statistics.mean(game_lengths):.1f}, '
              f'median: {statistics.median(game_lengths):.1f}')
        syms = {0: '.'}
        for board, mp, outcome, length in boards_to_print:
            syms[mp] = 'X'; syms[3 - mp] = 'O'
            print(f'\n[{outcome}, {length} moves, model={"first" if mp == 1 else "second"}]')
            for row in board:
                print('|' + '|'.join(syms[c] for c in row) + '|')
            print('+' + '-' * (2 * len(board[0]) - 1) + '+')
    else:
        print(f'{wins}W')
