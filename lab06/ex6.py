import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

# a)
data = pd.read_csv("Train.csv", skiprows=24*139, nrows=24*3)

t = data.iloc[:, 0].to_numpy()
x = data.iloc[:, 2].to_numpy()

# b)
ws = [5, 9, 13, 17]
fig, axs = plt.subplots(len(ws), figsize=(8,8))
for i, w in enumerate(ws):
    axs[i].plot(t, (np.convolve(x, np.ones(w)) / w)[:72])

plt.savefig("ex6_a.pdf")
plt.show()

# c)
wn = 0.25

# d), e)
N = 5
rp = 5
b_but, a_but = signal.butter(N, wn, btype="low")
b_cheb, a_cheb = signal.cheby1(N, rp, wn, btype="low")
y_but = signal.filtfilt(b_but, a_but, x)
y_cheb = signal.filtfilt(b_cheb, a_cheb, x)
plt.figure(figsize=(8, 6))
plt.plot(t, x, label="x")
plt.plot(t, y_but, label=f"y_but")
plt.plot(t, y_cheb, label="y_cheb")
plt.legend()
plt.savefig("ex6_e.pdf")
plt.show()

# f)
orders = [2, 5, 9]
fig, axs = plt.subplots(len(orders), 1, figsize=(8, 10), sharex=True)

for ax, N in zip(axs, orders):
    b_but, a_but = signal.butter(N, wn)
    b_cheb, a_cheb = signal.cheby1(N, rp, wn)

    y_but = signal.filtfilt(b_but, a_but, x)
    y_cheb = signal.filtfilt(b_cheb, a_cheb, x)

    ax.plot(t, x, label="x", alpha=0.45)
    ax.plot(t, y_but, label=f"y_but")
    ax.plot(t, y_cheb, label=f"y_cheb")
    ax.set_title(f"N = {N}")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("ex6_f1.pdf")
plt.show()

N = 5
rps = [0.5, 2, 5]

fig, axs = plt.subplots(len(rps), 1, figsize=(8, 10))
b_but, a_but = signal.butter(N, wn)
y_but = signal.filtfilt(b_but, a_but, x)

for ax, rp_val in zip(axs, rps):
    b_cheb, a_cheb = signal.cheby1(N, rp_val, wn)
    y_cheb = signal.filtfilt(b_cheb, a_cheb, x)

    ax.plot(t, x, label="x")
    ax.plot(t, y_but, label=f"y_but (N={N})")
    ax.plot(t, y_cheb, label=f"y_cheb (N={N}, rp={rp_val})")
    ax.set_title(f"rp = {rp_val}")
    ax.legend()

axs[-1].set_xlabel("Timp")
plt.tight_layout()
plt.savefig("ex6_f_rp.pdf")
plt.show()
