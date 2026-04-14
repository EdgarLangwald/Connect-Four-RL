from model import Policy, train, eval_vs_untrained

pol = Policy()

print("Running 100-step train...")
train(steps=100, num_eps=16, lr=1e-3, pol=pol)

print("\nEvaluating vs untrained (40 games)...")
w, d, l = eval_vs_untrained(pol, n_games=40)
print(f"Result: {w}W {d}D {l}L")
