"""Mean episode return over the first vs last 20% of updates (from metrics.csv)."""
import sys

import numpy as np
import pandas as pd

for path in sys.argv[1:]:
    d = pd.read_csv(path, comment="#")
    k = max(1, int(0.2 * len(d)))
    f, l = d.iloc[:k], d.iloc[-k:]
    wf = np.nansum(f.mean_ep_return * f.n_episodes) / f.n_episodes.sum()
    wl = np.nansum(l.mean_ep_return * l.n_episodes) / l.n_episodes.sum()
    print(f"{path}: updates={len(d)} first20%={wf:.1f} last20%={wl:.1f} improved={wl > wf} "
          f"| step_reward first={f.mean_step_reward.mean():.2f} last={l.mean_step_reward.mean():.2f} "
          f"| entropy {d.entropy.iloc[0]:.3f}->{d.entropy.iloc[-1]:.3f}")
