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
    
class Random(nn.Module):
    def forward(self, obs, mask=None):
        probs = mask.float() if mask is not None else torch.ones(obs.shape[0])
        return torch.distributions.Categorical(probs=probs), None

def step(envs, pol : Policy, opponent, optimizer, play_as, val_loss_factor, entropy_loss_factor):
    pol.train()
    optimizer.zero_grad()

    for env in envs:
        env.clear()
        
    log_probs_list  = [[] for _ in envs]
    vals            = [[] for _ in envs]
    entropies       = [[] for _ in envs]
    
    pol_losses      = []
    val_losses      = []
    entropy_losses  = []
    
    active = set(range(len(envs)))
    cur_player = 1

    while active:
        active_list = list(active)
        obs_mask = [envs[i].get_obs(cur_player) for i in active_list]
        obs  = torch.cat([o for o, _ in obs_mask]).to(device)
        mask = torch.stack([m for _, m in obs_mask]).to(device)

        if cur_player == play_as:
            dist, val = pol(obs, mask) #val = ()
        else:
            with torch.no_grad():
                dist, val = opponent(obs, mask)

        actions = dist.sample()
        if cur_player == play_as:
            log_probs = dist.log_prob(actions)
            entropy = dist.entropy() # @claude what shape is this?
        for k, i in enumerate(active_list):
            if cur_player == play_as:
                log_probs_list[i].append(log_probs[k])
                vals[i].append(val[k])
                entropies[i].append(entropy[k])
            envs[i].play(actions[k].item())

        for i in list(active):
            if envs[i].winner != 0:
                active.remove(i)
                ret = 0 if envs[i].winner == -1 else (1 if envs[i].winner == play_as else -1)
                val_i = torch.stack(vals[i])
                pol_losses.append(-((ret - val_i.detach()) @ torch.stack(log_probs_list[i])))
                val_losses.append(((ret - val_i) ** 2).mean())
                entropy_losses.append(torch.stack(entropies[i]).mean())

        cur_player = 3 - cur_player

    pol_loss        = torch.stack(pol_losses).mean()
    val_loss        = torch.stack(val_losses).mean()
    entropy_loss    = torch.stack(entropy_losses).mean()
    loss = pol_loss + val_loss_factor * val_loss - entropy_loss_factor * entropy_loss
    loss.backward()
    optimizer.step()

def train(steps, num_eps, lr, pol : Policy, val_loss_factor = 0.5, entropy_loss_factor = 0.1, update_opp_every = 200):
    from play import evaluate
    import copy

    optim = torch.optim.Adam(params=pol.parameters(), lr=lr)
    envs = [Environment() for _ in range(num_eps)]
    play_as = 2
    eval_every = update_opp_every // 10

    for s in range(steps // update_opp_every):
        opponent = copy.deepcopy(pol)
        for t in range(update_opp_every):
            play_as = 3 - play_as
            step(envs=envs, pol=pol, opponent=opponent, optimizer=optim, play_as=play_as, val_loss_factor=val_loss_factor, entropy_loss_factor=entropy_loss_factor)
            if t > 0 and t % eval_every == 0:
                evaluate(pol, opponent, 20, 0, "cuda", False)
        evaluate(pol, opponent, 100, 0, "cuda", True)