import matplotlib.pyplot as plt
import numpy as np

def rect(N):
    return np.ones(N)

def hanning(N):
    return 0.5 * (1 - np.cos(2 * np.pi * np.arange(N) / N))

N = 200
Fs = 2000
t = np.arange(N) / Fs
x = np.sin(2 * np.pi * 100 * t)

plt.plot(t, x * rect(N))
plt.plot(t, x * hanning(N))

plt.savefig("ex5.pdf")
plt.show()

