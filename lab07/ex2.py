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


def find_sigma_for_compression_snr(img, target_snr_db, s_min=1.0, s_max=200.0, steps=80):
  sigmas = np.linspace(s_min, s_max, steps)
  for s in sigmas:
    comp = gaussian_lowpass_fft(img, s)
    cur_snr = snr_db(img, comp)
    if cur_snr >= target_snr_db:
      return float(s), float(cur_snr), comp

  comp = gaussian_lowpass_fft(img, s_max)
  return float(s_max), float(snr_db(img, comp)), comp


X = face(gray=True).astype(np.float64)
target_snr = 15
sigma_found, actual_snr, img_compressed = find_sigma_for_compression_snr(
    X, target_snr_db=target_snr, s_min=1.0, s_max=250.0, steps=120
)

print(f"sigma={sigma_found:.2f} snr={actual_snr:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(X, cmap="gray")
axes[1].imshow(np.clip(img_compressed, X.min(), X.max()), cmap="gray")
plt.savefig("ex2.pdf")
plt.show()

