import matplotlib.pyplot as plt
import numpy as np

B = 8

fs = [1, 1.5, 2, 4]
Ts = [1 / f for f in fs]

t = np.arange(-3, 3 + 6/1000, 6 / 1000)
x = np.sinc(B * t) ** 2

fig, axs = plt.subplots(len(fs), figsize=(8, 8))

for i, T in enumerate(Ts):
    ts = np.arange(-3, 3 + T, T)
    xs = np.sinc(B * ts) ** 2
    n = np.arange(len(xs))
    xhat = xs @ np.sinc((ts[:, None] - t[None, :]) / T)

    axs[i].plot(t, x)
    axs[i].plot(t, xhat)
    axs[i].stem(ts, xs)
    axs[i].set_title(f"fs={fs[i]}, B={B}", pad=0.0)

plt.tight_layout()
plt.savefig("ex1.pdf")
plt.show()

