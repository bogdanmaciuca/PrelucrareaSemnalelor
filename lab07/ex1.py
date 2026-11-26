import matplotlib.pyplot as plt
import numpy as np

N = 128
t = np.arange(N) / N
n1, n2 = np.meshgrid(t, t)

fig, axs = plt.subplots(2, 5, figsize=(15, 6))

X = np.sin(2 * np.pi * n1 + 3 * np.pi * n2)
axs[0, 0].imshow(X)
axs[1, 0].imshow(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(X)))))

X = np.sin(4 * np.pi * n1) + np.cos(6 * np.pi * n2)
axs[0, 1].imshow(X)
axs[1, 1].imshow(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(X)))))

Y = np.zeros((N, N), dtype=complex)
Y[0, 5] = Y[0, N-5] = 1
axs[0, 2].imshow(np.real(np.fft.ifftshift(np.fft.ifft2(Y))))
axs[1, 2].imshow(np.log1p(np.abs(np.fft.fftshift(Y))))

Y = np.zeros((N, N), dtype=complex)
Y[5, 0] = Y[N-5, 0] = 1
axs[0, 3].imshow(np.real(np.fft.ifftshift(np.fft.ifft2(Y))))
axs[1, 3].imshow(np.log1p(np.abs(np.fft.fftshift(Y))))

Y = np.zeros((N, N), dtype=complex)
Y[5, 5] = Y[N-5, N-5] = 1
axs[0, 4].imshow(np.real(np.fft.ifftshift(np.fft.ifft2(Y))))
axs[1, 4].imshow(np.log1p(np.abs(np.fft.fftshift(Y))))

plt.savefig("ex1.pdf")
plt.show()

