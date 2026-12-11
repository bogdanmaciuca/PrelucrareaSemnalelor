import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# a)
N = 1000
t = np.arange(N)


fig, axs = plt.subplots(4, figsize=(12, 8))

trend_a = 0.00004
trend_b = 0.002
trend_c = 20
trend = trend_a * t ** 2 + trend_b * t + trend_c
axs[0].set_title("trend")
axs[0].plot(trend)

A1 = 2.5
f1 = 1/35
A2 = 1
f2 = 1/20
season = A1 * np.sin(2 * np.pi * f1 * t) + A2 * np.sin(2 * np.pi * f2 * t)
axs[1].set_title("season")
axs[1].plot(t, season)

sigma = 1
noise = np.random.normal(0, sigma, 1000)
axs[2].set_title("noise")
axs[2].plot(t, noise)

y_raw = trend + season + noise
axs[3].set_title("trend + season + noise")
axs[3].plot(t, y_raw)

plt.tight_layout()
plt.savefig("a.pdf")
plt.show()

# b)
y = y_raw - np.mean(y_raw)

autocorr = np.correlate(y, y, mode="full")[N-1:]
autocorr /= autocorr[0]
plt.plot(t, autocorr)
plt.savefig("b.pdf")
plt.show()

# c)
y = y_raw
p = 20
X = sliding_window_view(y[:-1], window_shape=p)
Y = y[p:]

w = np.linalg.lstsq(X, Y, rcond=None)[0]
y_pred = X @ w

fig, axs = plt.subplots(2, figsize=(8, 8))

axs[0].plot(t[p:], y[p:], label="y")
axs[0].plot(t[p:], y_pred, label="y_pred")
axs[0].legend()

axs[1].plot(t[p:], y[p:] - y_pred)

plt.savefig("c.pdf")
plt.show()

# d)
def eval_ar(y, p, m):
    assert(m > p)

    errors = []
    for k in range(m, len(y)):
        X_win = sliding_window_view(y[k-m:k-1], window_shape=p)
        Y_win = y[k - m + p:k]

        w = np.linalg.lstsq(X_win, Y_win, rcond=None)[0]

        pred_k = y[k - p : k] @ w
        errors.append((y[k] - pred_k) ** 2)

    return np.mean(errors)

ps = [3, 5, 10, 20, 40, 60, 80]
ms = [100, 200, 400, 500]
total = len(ps) * len(ms)

mse_grid = np.full((len(ms), len(ps)), np.nan)

fig, ax = plt.subplots(figsize=(len(ps), len(ms)))
for i, m in enumerate(ms):
    for j, p in enumerate(ps):
        mse_grid[i, j] = eval_ar(y_raw, p, m)
        ax.text(j, i, f"m={m}\np={p}\nmse={mse_grid[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)
        print(f"{i * len(ps) + j}/{total}")

ax.imshow(mse_grid, cmap="viridis_r")
plt.savefig("d.pdf")
plt.show()

