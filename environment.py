import torch

class Environment:
    def __init__(self, n=6, m=7):
        self.n = n  # rows
        self.m = m  # cols
        self.board = [[0] * m for _ in range(n)]
        self.current_player = 1
        self.winner = 0

    def clear(self):
        self.board = [[0] * self.m for _ in range(self.n)]
        self.current_player = 1
        self.winner = 0

    def play(self, col):
        if self.winner != 0:
            return self.winner
        row = None
        for r in range(self.n - 1, -1, -1):
            if self.board[r][col] == 0:
                row = r
                break
        if row is None:
            raise ValueError(f"Column {col} is full")

        self.board[row][col] = self.current_player
        self.winner = self._check_win(row, col)
        self.current_player = 3 - self.current_player  # toggles 1 <-> 2
        return self.winner

    def _check_win(self, row, col):
        player = self.board[row][col]
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            for sign in (1, -1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < self.n and 0 <= c < self.m and self.board[r][c] == player:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= 4:
                return player
        if all(self.board[0][c] != 0 for c in range(self.m)):
            return -1
        return 0

    def get_obs(self, player):
        # Returns a (2, n, m) tensor: channel 0 = player's pieces, channel 1 = opponent's pieces
        board = torch.tensor(self.board, dtype=torch.float32)
        obs = torch.stack([board == player, board == (3 - player)]).float()
        mask = board[0] == 0  # True where column is not full (valid moves)
        return obs.unsqueeze(0), mask  # (1, 2, n, m), (m,)

    def show_board(self):
        symbols = {0: ".", 1: "X", 2: "O"}
        for row in self.board:
            print("|" + "|".join(symbols[c] for c in row) + "|")
        print("+" + "-" * (2 * self.m - 1) + "+")
        print(" " + " ".join(str(c % 10) for c in range(self.m)))