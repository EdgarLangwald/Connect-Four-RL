import torch
from model import SmallPolicy, device
from environment import Small_Environment
from train import train

pol = SmallPolicy().to(device)
train(steps=2000, num_eps=128, lr=1e-4, pol=pol, env_cls=Small_Environment,
      drag_opp=400, val_loss_factor=1, entropy_loss_factor=0.15, lam=0.8)
torch.save(pol.state_dict(), "saves/small.pt")
print("Saved to small.pt")
