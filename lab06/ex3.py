import matplotlib.pyplot as plt
import numpy as np

N = 100

p = np.random.randint(0, N, size=N)
q = np.random.randint(0, N, size=N)

r = np.convolve(p, q)
n_fft = len(p) + len(q) - 1
r2 = np.fft.ifft(np.fft.fft(p, n=n_fft) * np.fft.fft(q, n=n_fft))

fig, axs = plt.subplots(2, figsize=(8, 4))
axs[0].plot(np.arange(len(r)), r)
axs[1].plot(np.arange(len(r2)), r2)
plt.savefig("ex3.pdf")
plt.show()

