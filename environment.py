import torch

class Environment:
    def __init__(self, n=6, m=7):
        self.n = n
        self.m = m
        self.board = [[0] * m for _ in range(n)]
        self.current_player = 1
        self.winner = 0
        self.min_row = [0] * m  # first valid row per column; rows above are blocked

    def clear(self):
        self.board = [[0] * self.m for _ in range(self.n)]
        self.current_player = 1
        self.winner = 0

    def play(self, col):
        if self.winner != 0:
            return self.winner
        row = None
        for r in range(self.n - 1, self.min_row[col] - 1, -1):
            if self.board[r][col] == 0:
                row = r
                break
        if row is None:
            raise ValueError(f"Column {col} is full")
        self.board[row][col] = self.current_player
        self.winner = self._check_win(row, col)
        self.current_player = 3 - self.current_player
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
        if all(self.board[self.min_row[c]][c] != 0 for c in range(self.m)):
            return -1
        return 0

    def get_obs(self, player):
        board = torch.tensor(self.board, dtype=torch.float32)
        obs = torch.stack([board == player, board == (3 - player)]).float()
        mask = torch.tensor([self.board[self.min_row[c]][c] == 0 for c in range(self.m)])
        return obs.unsqueeze(0), mask  # (1, 2, n, m), (m,)

    def show_board(self):
        symbols = {0: ".", 1: "X", 2: "O"}
        for r, row in enumerate(self.board):
            cells = []
            for c, val in enumerate(row):
                cells.append("#" if r < self.min_row[c] else symbols[val])
            print("|" + "|".join(cells) + "|")
        print("+" + "-" * (2 * self.m - 1) + "+")
        print(" " + " ".join(str(c % 10) for c in range(self.m)))


class Small_Environment(Environment):
    # Connect-three on a 3×7 board; middle 3 columns are one row shorter.
    def __init__(self):
        super().__init__(n=3, m=7)
        self.min_row = [0, 0, 1, 1, 1, 0, 0]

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
            if count >= 3:
                return player
        if all(self.board[self.min_row[c]][c] != 0 for c in range(self.m)):
            return -1
        return 0
