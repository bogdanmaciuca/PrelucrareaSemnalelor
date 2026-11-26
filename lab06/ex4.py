import matplotlib.pyplot as plt
import numpy as np

def signal(t):
    return np.sin(2 * np.pi * t) + np.cos(2 * np.pi * 3 * t) + np.random.rand(len(t))

N = 20
t = np.arange(0, 1, 1 / N)
d = 3

fig, axs = plt.subplots(2, figsize=(8, 4))
x = signal(t)
y = np.roll(x, d)
axs[0].plot(t, x)
axs[0].plot(t, y)

mul_ifft = np.fft.ifft(np.fft.fft(y) * np.conj(np.fft.fft(x)))
div_ifft = np.fft.ifft(np.fft.fft(y) / np.fft.fft(x))
axs[1].plot(t, np.abs(mul_ifft))
axs[1].plot(t, np.abs(div_ifft))

idx_mul = np.argmax(np.abs(mul_ifft))
idx_div = np.argmax(np.abs(div_ifft))
axs[1].set_title(f"idx_mul={idx_mul}, idx_div={idx_div}")

plt.tight_layout()
plt.savefig("ex4.pdf")
plt.show()

