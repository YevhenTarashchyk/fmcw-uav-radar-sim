# fmcw-uav-radar-sim

Simulation code for the paper "A Low-Cost FMCW Radar Simulation for Small-UAV
Detection: MTI/CFAR Performance and Micro-Doppler Classification"
(Y. Tarashchyk, O. Malyi — Zaporizhzhia Polytechnic National University).

Everything is synthetic: every figure and number in the paper is regenerated
from fixed random seeds by the scripts below. No hardware or external data.

## Files
- code/fmcw_radar_sim.py   — core library: FMCW beat-signal model, range-Doppler
  processing, 2-/3-pulse MTI, 2-D CA-CFAR, Pd-vs-SNR Monte-Carlo, micro-Doppler
  signature generator and noise-floor-invariant features.
- code/fmcw_extensions.py  — extended experiments: MTI responses and notch
  widths (E1); clutter with internal motion + closed-form attenuation (E2);
  OS-CFAR (Rohling) and the masking experiment (E3); Swerling-0/1 detection
  curves (E4); sweep non-linearity (E5); micro-Doppler robustness: 5-fold CV,
  SNR sweep, SNR-augmented training, PRF transfer (E6).
- code/run_experiments.py  — base pipeline: prints key numbers, writes figs
  fig1, fig2, fig3, fig4 (superseded), fig5, fig6.
- code/regen_figs.py       — vertical single-column versions fig3v, fig5v.
- code/run_extended.py     — runs E1-E6, writes fig4_v2, fig7-fig10 and
  results_extended.json.
- code/run_checks.py       — supplementary checks: noise colour after MTI, features
  without noise-floor subtraction, rotor-to-body ratio; writes results_checks.json.

## Reproduce
    pip install -r code/requirements.txt
    cd code && python run_experiments.py && python regen_figs.py && python run_extended.py && python run_checks.py

## Figure files -> paper figure numbers
fig1 -> Fig. 1 | fig2 -> Fig. 2 | fig3v -> Fig. 3 | fig5v -> Fig. 4 |
fig7 -> Fig. 5 | fig4_v2 -> Fig. 6 | fig8 -> Fig. 7 | fig6 -> Fig. 8 |
fig10 -> Fig. 9 | fig9 -> Fig. 10

## Expected key numbers (fixed seeds)
- Zero-Doppler peak suppression, static test scene: 68.1 dB (2-pulse),
  94.0 dB (3-pulse) — noise-floor-limited.
- Measured Pfa 1.11e-4 (design 1e-4); OS-CFAR alpha = 6.78 (N=416, k=312).
- Masking test, weak target Pd at 16 dB SNR: CA-CFAR 0.00, OS-CFAR 0.82.
- Clutter attenuation at sigma_v = 0.2 m/s: 27.8 dB measured vs 27.6 dB theory
  (2-pulse); 50.8 vs 50.3 dB (3-pulse).
- Micro-Doppler: 5-fold CV 98.7 +/- 0.8 % (random forest); held-out 98.5 %;
  PRF-transfer accuracy 99.3 % with SNR-augmented training.

## Definitions
- Integrated SNR (Pd curves): A^2 * Ns * M / sigma^2, before window weighting and MTI.
- Body-line SNR (micro-Doppler): 20*log10(1/noise), where `noise` is the standard
  deviation in each of the I and Q channels. Relative to the total complex noise
  power the values are 3 dB lower.

## Related publication
Y. Tarashchyk, O. Malyi. Open simulation model of a low-cost SDR FMCW radar for
small-UAV detection: MTI, CFAR and micro-Doppler classification. ATRIC-2026, Lviv,
2026, pp. 257-261.
https://science.lpnu.ua/sites/default/files/attachments/2026/jul/43805/atric-2026_1.pdf

## License
MIT, see LICENSE.
