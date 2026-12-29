"""Regenerate the two multi-panel figures in a vertical layout that fits a
single IEEE column. Fast (no Monte-Carlo)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import fmcw_radar_sim as fr
os.makedirs("figs", exist_ok=True)

plt.rcParams.update({"figure.dpi": 140, "font.size": 9})
SEED = 7
cfg = fr.RadarConfig()

# same scene as the main run
targets = [
    {"range": 60.0,  "velocity": 4.0,  "amp": 3.0},
    {"range": 95.0,  "velocity": -9.0, "amp": 5.0},
    {"range": 30.0,  "velocity": 1.4,  "amp": 2.0},
]
rng = np.random.default_rng(SEED)
clutter = [{"range": r, "velocity": 0.0, "amp": a}
           for r, a in zip(rng.uniform(5, 120, 40), rng.uniform(2.0, 8.0, 40))]
sigma = fr.noise_sigma_for_snr(1.0, 28.0, cfg.Ns, cfg.M)

r_ax, v_ax = cfg.range_axis(), cfg.velocity_axis()
cube = fr.simulate_beat_cube(cfg, targets, clutter=clutter, sigma=sigma,
                             rng=np.random.default_rng(SEED))
rd = fr.range_doppler(cube)
cube_mti = fr.mti_filter(cube, 2)
rd_mti = fr.range_doppler(cube_mti)
v_mti = np.fft.fftshift(np.fft.fftfreq(cube_mti.shape[1], d=cfg.PRI)) * cfg.lam / 2
det, _ = fr.ca_cfar_2d(rd, pfa=1e-4)
det_mti, _ = fr.ca_cfar_2d(rd_mti, pfa=1e-4)
dB = lambda P: 10 * np.log10(P / P.max() + 1e-12)

# ---- fig3 vertical: CFAR before / after MTI ----
fig, axs = plt.subplots(2, 1, figsize=(3.6, 5.2), sharex=True)
for a, (P, D, vx, ttl) in zip(axs, [(rd, det, v_ax, "(a) CA-CFAR on raw map"),
                                    (rd_mti, det_mti, v_mti, "(b) CA-CFAR after 2-pulse MTI")]):
    a.pcolormesh(vx, r_ax, dB(P), shading="auto", vmin=-50, vmax=0, cmap="gray")
    rr, dd = np.where(D)
    a.scatter(vx[dd], r_ax[rr], s=7, c="red", marker="s")
    a.set(ylabel="Range (m)", ylim=(0, 120), title=ttl)
axs[-1].set_xlabel("Radial velocity (m/s)")
fig.tight_layout(); fig.savefig("figs/fig3v_cfar.png", bbox_inches="tight"); plt.close(fig)

# ---- fig5 vertical: micro-Doppler spectrograms ----
mdcfg = fr.MDConfig()
rng = np.random.default_rng(SEED)
fig, axs = plt.subplots(3, 1, figsize=(3.6, 6.2), sharex=True)
for a, kind in zip(axs, ["drone", "car", "pedestrian"]):
    sig = fr.simulate_md_signature(kind, mdcfg, rng)
    v, tt, S = fr.md_spectrogram(sig, mdcfg)
    a.pcolormesh(tt * 1e3, v, 10 * np.log10(S / S.max() + 1e-12),
                 shading="auto", vmin=-45, vmax=0, cmap="magma")
    a.set(ylabel="v (m/s)", ylim=(-40, 40), title=kind.capitalize())
axs[-1].set_xlabel("Time (ms)")
fig.tight_layout(); fig.savefig("figs/fig5v_microdoppler.png", bbox_inches="tight"); plt.close(fig)
print("wrote figs/fig3v_cfar.png and figs/fig5v_microdoppler.png")
