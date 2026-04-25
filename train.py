import torch
from environment import Environment
from model import device, Policy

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

def train(steps, num_eps, lr, pol, env_cls=Environment, val_loss_factor=0.5, entropy_loss_factor=0.1, drag_opp=200):
    from play import evaluate
    import copy
    from collections import deque

    optim = torch.optim.Adam(params=pol.parameters(), lr=lr)
    envs = [env_cls() for _ in range(num_eps)]
    play_as = 2
    snap_interval = drag_opp // 4
    snapshots = deque(maxlen=4)
    opponent = pol  # phase 1: self-play

    for t in range(steps):
        play_as = 3 - play_as
        step(envs=envs, pol=pol, opponent=opponent, optimizer=optim, play_as=play_as,
             val_loss_factor=val_loss_factor, entropy_loss_factor=entropy_loss_factor)

        if (t + 1) % snap_interval == 0:
            snapshots.append(copy.deepcopy(pol))
            if len(snapshots) == 4:
                opponent = snapshots[0]
            evaluate(pol, None, 100, 0, "cuda", True, env_cls=env_cls)