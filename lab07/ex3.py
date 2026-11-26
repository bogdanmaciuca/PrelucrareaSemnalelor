import matplotlib.pyplot as plt
import numpy as np
from scipy.datasets import face


def gaussian_lowpass_fft(img, sigma):
  rows, cols = img.shape
  crow, ccol = rows // 2, cols // 2
  y, x = np.ogrid[:rows, :cols]
  dist_sq = (x - ccol) ** 2 + (y - crow) ** 2
  mask = np.exp(-dist_sq / (2 * (sigma**2)))

  fshift = np.fft.fftshift(np.fft.fft2(img))
  out = np.fft.ifft2(np.fft.ifftshift(fshift * mask)).real
  return out


def snr_db(clean, test):
  clean_f = clean.astype(np.float64)
  test_f = test.astype(np.float64)
  signal_power = np.sum(clean_f**2)
  noise_power = np.sum((test_f - clean_f) ** 2)
  if noise_power == 0:
    return np.inf
  return 10.0 * np.log10(signal_power / noise_power)


def find_best_sigma_denoise(clean, noisy, s_min=1.0, s_max=200.0, steps=120):
  sigmas = np.linspace(s_min, s_max, steps)
  best_sigma = s_min
  best_snr = -np.inf
  best_img = None

  for s in sigmas:
    denoised = gaussian_lowpass_fft(noisy, s)
    cur_snr = snr_db(clean, denoised)
    if cur_snr > best_snr:
      best_snr = cur_snr
      best_sigma = float(s)
      best_img = denoised

  return best_sigma, float(best_snr), best_img


np.random.seed(1337)
X = face(gray=True).astype(np.float64)
pixel_noise = 100
noise = np.random.randint(-pixel_noise, high=pixel_noise + 1, size=X.shape)
X_noisy = X + noise

snr_before = snr_db(X, X_noisy)
sigma_found, snr_after, X_denoised = find_best_sigma_denoise(
    X,
    X_noisy,
    s_min=1.0,
    s_max=200.0,
    steps=150
)

print(f"snr before: {snr_before:.2f} dB")
print(f"snr after:  {snr_after:.2f} dB  (sigma={sigma_found:.2f})")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(X, cmap="gray")
axes[1].imshow(np.clip(X_noisy, X.min(), X.max()), cmap="gray")
axes[2].imshow(np.clip(X_denoised, X.min(), X.max()), cmap="gray")
plt.show()
