import torch
import torch.nn as nn
import torch.nn.functional as F
from environment import Environment

device = "cuda" if torch.cuda.is_available() else "cpu"

class Policy(nn.Module):
    def __init__(self, n=6, m=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 32, 3, device=device)
        self.conv2 = nn.Conv2d(32, 64, 3, device=device)
        self.pol_head = nn.Sequential(
            nn.Linear(64 * (n-4) * (m-4), 256, device=device),
            nn.ReLU(),
            nn.Linear(256, 256, device=device),
            nn.ReLU(),
            nn.Linear(256, m, device=device)
        )
        self.val_head = nn.Sequential(
            nn.Linear(64 * (n-4) * (m-4), 256, device=device),
            nn.ReLU(),
            nn.Linear(256, 128, device=device),
            nn.ReLU(),
            nn.Linear(128, 1, device=device)
        )
        
    def forward(self, obs, mask=None):
        obs = self.conv1(obs)
        obs = self.conv2(obs)
        obs = obs.flatten(1)
        logits = self.pol_head(obs)
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))
        val = self.val_head(obs)
        return torch.distributions.Categorical(logits=logits), val.squeeze(-1)
    
class SmallPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        n, m = 3, 7
        self.conv1 = nn.Conv2d(2, 32, 3, device=device)
        flat = 32 * (n - 2) * (m - 2)  # 32 * 1 * 5 = 160
        self.pol_head = nn.Sequential(
            nn.Linear(flat, 64, device=device),
            nn.ReLU(),
            nn.Linear(64, m, device=device)
        )
        self.val_head = nn.Sequential(
            nn.Linear(flat, 64, device=device),
            nn.ReLU(),
            nn.Linear(64, 1, device=device)
        )

    def forward(self, obs, mask=None):
        obs = self.conv1(obs)
        obs = obs.flatten(1)
        logits = self.pol_head(obs)
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))
        val = self.val_head(obs)
        return torch.distributions.Categorical(logits=logits), val.squeeze(-1)


class Random(nn.Module):
    def forward(self, obs, mask=None):
        probs = mask.float() if mask is not None else torch.ones(obs.shape[0])
        return torch.distributions.Categorical(probs=probs), None

