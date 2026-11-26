import matplotlib.pyplot as plt
import numpy as np

N = 100
# y = np.random.uniform(0, 1, size=N)
y = np.array([np.floor(2 * t) % 2 for t in np.linspace(0, 100, 1000)])

y2 = np.convolve(y, y)
y3 = np.convolve(y2, y)
y4 = np.convolve(y3, y)

print(y.shape, y2.shape)

fig, axs = plt.subplots(4, figsize=(8, 8))

axs[0].plot(np.linspace(0, 1, len(y)), y)
axs[1].plot(np.linspace(0, 1, len(y2)), y2)
axs[2].plot(np.linspace(0, 1, len(y3)), y3)
axs[3].plot(np.linspace(0, 1, len(y4)), y4)

plt.savefig("ex2.pdf")
plt.show()


