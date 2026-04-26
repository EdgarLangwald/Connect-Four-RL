import torch
from environment import Environment
from model import device, Policy

def step(envs, pol, opponent, optimizer, play_as, val_loss_factor, entropy_loss_factor, gamma=1.0, lam=0.95):
    pol.train()
    optimizer.zero_grad()

    for env in envs:
        env.clear()

    obs_list       = [[] for _ in envs]   # (1, 2, n, m) CPU tensors per policy turn
    mask_list      = [[] for _ in envs]   # (m,) CPU tensors per policy turn
    action_list    = [[] for _ in envs]   # int actions per policy turn
    log_probs_list = [[] for _ in envs]
    vals           = [[] for _ in envs]
    entropies      = [[] for _ in envs]

    pol_losses     = []
    val_losses     = []
    entropy_losses = []

    active = set(range(len(envs)))
    cur_player = 1

    while active:
        active_list = list(active)
        obs_mask = [envs[i].get_obs(cur_player) for i in active_list]
        obs  = torch.cat([o for o, _ in obs_mask]).to(device)
        mask = torch.stack([m for _, m in obs_mask]).to(device)

        if cur_player == play_as:
            dist, val = pol(obs, mask)
        else:
            with torch.no_grad():
                dist, val = opponent(obs, mask)

        actions = dist.sample()
        if cur_player == play_as:
            log_probs = dist.log_prob(actions)
            entropy   = dist.entropy()

        for k, i in enumerate(active_list):
            if cur_player == play_as:
                obs_list[i].append(obs_mask[k][0])       # (1, 2, n, m) CPU
                mask_list[i].append(obs_mask[k][1])      # (m,) CPU
                action_list[i].append(actions[k].item())
                log_probs_list[i].append(log_probs[k])
                vals[i].append(val[k])
                entropies[i].append(entropy[k])
            envs[i].play(actions[k].item())

        for i in list(active):
            if envs[i].winner != 0:
                active.remove(i)
                m_cols = envs[i].m
                ret = 0.0 if envs[i].winner == -1 else (1.0 if envs[i].winner == play_as else -1.0)
                T = len(vals[i])

                vals_t   = torch.stack(vals[i])    # (T,) with grad
                vals_det = vals_t.detach()

                # GAE with terminal masking: V(s_T) = 0
                rewards   = torch.zeros(T, device=device)
                rewards[-1] = ret
                vals_next = torch.cat([vals_det[1:], torch.zeros(1, device=device)])
                deltas    = rewards + gamma * vals_next - vals_det

                adv = torch.zeros(T, device=device)
                gae = 0.0
                for t in reversed(range(T)):
                    gae    = deltas[t].item() + gamma * lam * gae
                    adv[t] = gae

                returns = adv + vals_det   # fixed GAE return targets

                log_p = torch.stack(log_probs_list[i])
                pol_losses.append(-(adv.detach() @ log_p))
                val_losses.append(((returns - vals_t) ** 2).mean())
                entropy_losses.append(torch.stack(entropies[i]).mean())

                # Augmentation: horizontal flip
                obs_aug  = torch.cat([o.flip(-1) for o in obs_list[i]]).to(device)   # (T, 2, n, m)
                mask_aug = torch.stack([mk.flip(-1) for mk in mask_list[i]]).to(device)  # (T, m)
                acts_aug = torch.tensor([m_cols - 1 - a for a in action_list[i]], device=device)

                dist_aug, val_aug = pol(obs_aug, mask_aug)
                log_p_aug         = dist_aug.log_prob(acts_aug)
                entropy_aug       = dist_aug.entropy()

                pol_losses.append(-(adv.detach() @ log_p_aug))
                val_losses.append(((returns - val_aug) ** 2).mean())
                entropy_losses.append(entropy_aug.mean())

        cur_player = 3 - cur_player

    pol_loss     = torch.stack(pol_losses).mean()
    val_loss     = torch.stack(val_losses).mean()
    entropy_loss = torch.stack(entropy_losses).mean()
    loss = pol_loss + val_loss_factor * val_loss - entropy_loss_factor * entropy_loss
    loss.backward()
    optimizer.step()


def train(steps, num_eps, lr, pol, env_cls=Environment, val_loss_factor=0.5, entropy_loss_factor=0.1,
          drag_opp=200, gamma=1.0, lam=0.95):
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
             val_loss_factor=val_loss_factor, entropy_loss_factor=entropy_loss_factor,
             gamma=gamma, lam=lam)

        if (t + 1) % snap_interval == 0:
            snapshots.append(copy.deepcopy(pol))
            if len(snapshots) == 4:
                opponent = snapshots[0]
            evaluate(pol, None, 100, 0, "cuda", True, env_cls=env_cls)
