
Seed 2374: 0.7 repeat bit-identical to the saved control: True (decode check: True)

| Ratio | Reference rows kept | Total rows | Sampling s | Speedup | SSIM to reference, all / first half / second half | PSNR to disabled dB | PSNR to 0.7 dB | Audio corr. to 0.7 |
|---|---|---|---|---|---|---|---|---|
| disabled (saved control) | 17,204 of 17,204 | 27,110 | 397.2 | 1.00x | 0.471 / 0.491 / 0.450 | - | 10.89 | 0.04 |
| 0.3 | 12,043 of 17,204 | 21,949 | 279.0 | 1.42x | 0.461 / 0.464 / 0.457 | 11.39 | 10.73 | 0.02 |
| 0.5 | 8,602 of 17,204 | 18,508 | 212.1 | 1.87x | 0.732 / 0.722 / 0.743 | 10.86 | 24.74 | 0.10 |
| 0.7 (saved control) | 5,161 of 17,204 | 15,067 | 152.0 | 2.61x | 0.736 / 0.733 / 0.739 | 10.89 | - | - |

0.3 against 0.5: PSNR 10.68 dB, SSIM 0.460
SSIM to reference by frame:
  disabled (saved control): [0.519, 0.519, 0.505, 0.48, 0.475, 0.461, 0.457, 0.453, 0.449, 0.447, 0.446, 0.449]
  0.3: [0.463, 0.47, 0.467, 0.469, 0.465, 0.452, 0.454, 0.459, 0.456, 0.458, 0.457, 0.459]
  0.5: [0.713, 0.714, 0.715, 0.722, 0.731, 0.73, 0.736, 0.742, 0.742, 0.746, 0.747, 0.742]
  0.7 (saved control): [0.717, 0.715, 0.719, 0.735, 0.753, 0.753, 0.749, 0.751, 0.739, 0.738, 0.728, 0.719]

Seed 41: 0.7 repeat bit-identical to the saved control: True (decode check: True)

| Ratio | Reference rows kept | Total rows | Sampling s | Speedup | SSIM to reference, all / first half / second half | PSNR to disabled dB | PSNR to 0.7 dB | Audio corr. to 0.7 |
|---|---|---|---|---|---|---|---|---|
| disabled (saved control) | 17,204 of 17,204 | 27,110 | 396.7 | 1.00x | 0.708 / 0.701 / 0.714 | - | 18.45 | 0.72 |
| 0.3 | 12,043 of 17,204 | 21,949 | 278.7 | 1.42x | 0.700 / 0.695 / 0.706 | 25.73 | 18.44 | 0.79 |
| 0.5 | 8,602 of 17,204 | 18,508 | 211.8 | 1.87x | 0.717 / 0.707 / 0.728 | 23.93 | 19.43 | 0.85 |
| 0.7 (saved control) | 5,161 of 17,204 | 15,067 | 151.9 | 2.61x | 0.751 / 0.763 / 0.740 | 18.45 | - | - |

0.3 against 0.5: PSNR 24.67 dB, SSIM 0.870
SSIM to reference by frame:
  disabled (saved control): [0.715, 0.694, 0.684, 0.692, 0.71, 0.716, 0.719, 0.707, 0.707, 0.721, 0.717, 0.715]
  0.3: [0.707, 0.687, 0.681, 0.688, 0.703, 0.711, 0.713, 0.702, 0.696, 0.706, 0.709, 0.708]
  0.5: [0.719, 0.701, 0.684, 0.69, 0.72, 0.729, 0.725, 0.728, 0.729, 0.734, 0.727, 0.725]
  0.7 (saved control): [0.753, 0.748, 0.764, 0.764, 0.777, 0.762, 0.738, 0.735, 0.733, 0.739, 0.75, 0.745]
