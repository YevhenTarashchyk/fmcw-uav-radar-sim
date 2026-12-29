"""Run all experiments and save figures to ./figs. Prints key numbers."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

import fmcw_radar_sim as fr

os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": False})
SEED = 7

cfg = fr.RadarConfig()
print("=== Radar configuration ===")
print(f"fc={cfg.fc/1e9:.1f} GHz, B={cfg.B/1e6:.0f} MHz, Tc={cfg.Tc*1e6:.0f} us, "
      f"fs={cfg.fs/1e6:.1f} MHz, M={cfg.M}")
print(f"Ns={cfg.Ns}, range res={cfg.range_res:.2f} m, vel res={cfg.vel_res:.3f} m/s")
print(f"R_max={cfg.r_max:.1f} m, v_max=+/-{cfg.v_max:.1f} m/s")

# ---- scene: one UAV + a slow car + a pedestrian, plus strong ground clutter ----
targets = [
    {"range": 60.0,  "velocity": 4.0,  "amp": 3.0},   # small UAV
    {"range": 95.0,  "velocity": -9.0, "amp": 5.0},   # car receding
    {"range": 30.0,  "velocity": 1.4,  "amp": 2.0},   # pedestrian
]
rng = np.random.default_rng(SEED)
clutter = [{"range": r, "velocity": 0.0, "amp": a}
           for r, a in zip(rng.uniform(5, 120, 40), rng.uniform(2.0, 8.0, 40))]

sigma = fr.noise_sigma_for_snr(1.0, 28.0, cfg.Ns, cfg.M)   # noise ref level

r_ax, v_ax = cfg.range_axis(), cfg.velocity_axis()

def rd_db(power):
    return 10 * np.log10(power / power.max() + 1e-12)

# ---------- Fig 1: range-Doppler before MTI ----------
cube = fr.simulate_beat_cube(cfg, targets, clutter=clutter, sigma=sigma,
                             rng=np.random.default_rng(SEED))
rd = fr.range_doppler(cube)
fig, ax = plt.subplots(figsize=(6, 4.2))
im = ax.pcolormesh(v_ax, r_ax, rd_db(rd), shading="auto", vmin=-50, vmax=0, cmap="viridis")
ax.set(xlabel="Radial velocity (m/s)", ylabel="Range (m)", ylim=(0, 120),
       title="Range–Doppler map (no clutter rejection)")
fig.colorbar(im, ax=ax, label="Normalised power (dB)")
fig.tight_layout(); fig.savefig("figs/fig1_range_doppler.png"); plt.close(fig)

# ---------- Fig 2: range-Doppler after 2-pulse MTI ----------
cube_mti = fr.mti_filter(cube, n_pulse=2)
rd_mti = fr.range_doppler(cube_mti)
v_ax_mti = np.fft.fftshift(np.fft.fftfreq(cube_mti.shape[1], d=cfg.PRI)) * cfg.lam / 2
fig, ax = plt.subplots(figsize=(6, 4.2))
im = ax.pcolormesh(v_ax_mti, r_ax, rd_db(rd_mti), shading="auto", vmin=-50, vmax=0, cmap="viridis")
ax.set(xlabel="Radial velocity (m/s)", ylabel="Range (m)", ylim=(0, 120),
       title="Range–Doppler after 2-pulse MTI")
fig.colorbar(im, ax=ax, label="Normalised power (dB)")
fig.tight_layout(); fig.savefig("figs/fig2_range_doppler_mti.png"); plt.close(fig)

# zero-Doppler clutter suppression figure of merit
cz = rd.shape[1] // 2
clutter_before = rd[:, cz].max()
czm = rd_mti.shape[1] // 2
clutter_after = rd_mti[:, czm].max()
rd_mti3 = fr.range_doppler(fr.mti_filter(cube, n_pulse=3))
czm3 = rd_mti3.shape[1] // 2
print("\n=== MTI clutter suppression (noise-floor-limited for ideal static clutter) ===")
print(f"Peak zero-Doppler return reduced by "
      f"{10*np.log10(clutter_before/clutter_after):.1f} dB (2-pulse), "
      f"{10*np.log10(clutter_before/rd_mti3[:, czm3].max()):.1f} dB (3-pulse)")

# ---------- Fig 3: CA-CFAR detections ----------
det, thr = fr.ca_cfar_2d(rd, guard=(2, 2), train=(8, 8), pfa=1e-4)
det_mti, _ = fr.ca_cfar_2d(rd_mti, guard=(2, 2), train=(8, 8), pfa=1e-4)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
for a, (P, D, vx, ttl) in zip(
        axs, [(rd, det, v_ax, "CA-CFAR on raw map"),
              (rd_mti, det_mti, v_ax_mti, "CA-CFAR after MTI")]):
    a.pcolormesh(vx, r_ax, rd_db(P), shading="auto", vmin=-50, vmax=0, cmap="gray")
    rr, dd = np.where(D)
    a.scatter(vx[dd], r_ax[rr], s=10, c="red", marker="s", label="detections")
    a.set(xlabel="Radial velocity (m/s)", ylim=(0, 120), title=ttl)
    a.legend(loc="upper right", fontsize=8)
axs[0].set_ylabel("Range (m)")
fig.tight_layout(); fig.savefig("figs/fig3_cfar_detections.png"); plt.close(fig)

# ---------- Fig 4: Pd vs SNR (Monte-Carlo) ----------
snr_grid = np.arange(4, 21, 2.0)
mc = fr.pd_vs_snr(cfg, snr_grid, target_rv=(60.0, 4.0), clutter=clutter,
                  pfa=1e-4, n_trials=200, seed=SEED)
print("\n=== Detection performance (Monte-Carlo, 200 trials/point) ===")
print(f"Mean measured Pfa ~ {mc['pfa_meas'].mean():.2e} (design 1e-4)")
for s, a, b in zip(mc["snr"], mc["pd_cfar"], mc["pd_mti"]):
    print(f"  SNR {s:4.0f} dB : Pd(CFAR)={a:.2f}   Pd(MTI+CFAR)={b:.2f}")
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(mc["snr"], mc["pd_cfar"], "o-", label="CA-CFAR only")
ax.plot(mc["snr"], mc["pd_mti"], "s--", label="2-pulse MTI + CA-CFAR")
ax.set(xlabel="Integrated SNR (dB)", ylabel="Probability of detection $P_d$",
       title="Detection of a small UAV in ground clutter", ylim=(-0.02, 1.02))
ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig("figs/fig4_pd_vs_snr.png"); plt.close(fig)

# ---------- Fig 5: example micro-Doppler spectrograms ----------
mdcfg = fr.MDConfig()
rng = np.random.default_rng(SEED)
fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for a, kind in zip(axs, ["drone", "car", "pedestrian"]):
    sig = fr.simulate_md_signature(kind, mdcfg, rng)
    v, tt, S = fr.md_spectrogram(sig, mdcfg)
    SdB = 10 * np.log10(S / S.max() + 1e-12)
    a.pcolormesh(tt * 1e3, v, SdB, shading="auto", vmin=-45, vmax=0, cmap="magma")
    a.set(xlabel="Time (ms)", ylim=(-40, 40), title=kind.capitalize())
axs[0].set_ylabel("Radial velocity (m/s)")
fig.suptitle("Simulated micro-Doppler signatures", y=1.02)
fig.tight_layout(); fig.savefig("figs/fig5_microdoppler.png", bbox_inches="tight"); plt.close(fig)

# ---------- Fig 6: classification confusion matrix ----------
X, y, classes, _ = fr.build_md_dataset(n_per_class=150, seed=3)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
sc = StandardScaler().fit(Xtr)
clf = RandomForestClassifier(n_estimators=300, random_state=0)
clf.fit(sc.transform(Xtr), ytr)
pred = clf.predict(sc.transform(Xte))
acc = accuracy_score(yte, pred)
cm = confusion_matrix(yte, pred)
print("\n=== Micro-Doppler classification ===")
print(f"Test accuracy = {acc*100:.1f}%  (n={len(yte)} test, 3 classes)")
print("Confusion matrix (rows=true, cols=pred):")
print(cm)
fig, ax = plt.subplots(figsize=(5, 4.3))
im = ax.imshow(cm, cmap="Blues")
ax.set(xticks=range(3), yticks=range(3), xticklabels=classes, yticklabels=classes,
       xlabel="Predicted", ylabel="True",
       title=f"Micro-Doppler classification\n(accuracy {acc*100:.1f}%)")
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout(); fig.savefig("figs/fig6_confusion.png"); plt.close(fig)

print("\nSaved figures to ./figs/:")
for f in sorted(os.listdir("figs")):
    print("  ", f)
