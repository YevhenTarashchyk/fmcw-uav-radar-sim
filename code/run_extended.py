"""Run the strengthening experiments (E1-E6) and save figures + results.json."""
import os, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fmcw_radar_sim as fr
import fmcw_extensions as fx

os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"figure.dpi": 200, "font.size": 8.5})
SEED = 7
cfg = fr.RadarConfig()
R = {}
t0 = time.time()

# ---------------- E1: 2- vs 3-pulse MTI characterisation -------------------
fd_uav = 2 * 4.0 / cfg.lam
R['mti'] = {
    'notch_halfwidth_6dB_2p': fx.mti_notch_halfwidth(cfg, 2, -6.0),
    'notch_halfwidth_6dB_3p': fx.mti_notch_halfwidth(cfg, 3, -6.0),
    'gain_uav_2p_db': float(10*np.log10(fx.mti_power_response(fd_uav, cfg.PRI, 2))),
    'gain_uav_3p_db': float(10*np.log10(fx.mti_power_response(fd_uav, cfg.PRI, 3))),
    'noise_gain_2p_db': 10*np.log10(2.0),
    'noise_gain_3p_db': 10*np.log10(6.0),
}
print("E1  notch +/-6dB HW: 2p %.2f m/s, 3p %.2f m/s | gain@4m/s: %.2f / %.2f dB"
      % (R['mti']['notch_halfwidth_6dB_2p'], R['mti']['notch_halfwidth_6dB_3p'],
         R['mti']['gain_uav_2p_db'], R['mti']['gain_uav_3p_db']))

# static-clutter suppression of the test scene (noise-floor-limited)
rng = np.random.default_rng(SEED)
clutter0 = [{"range": r, "velocity": 0.0, "amp": a}
            for r, a in zip(rng.uniform(5, 120, 40), rng.uniform(2.0, 8.0, 40))]
targets = [{"range": 60.0, "velocity": 4.0, "amp": 3.0},
           {"range": 95.0, "velocity": -9.0, "amp": 5.0},
           {"range": 30.0, "velocity": 1.4, "amp": 2.0}]
sigma28 = fr.noise_sigma_for_snr(1.0, 28.0, cfg.Ns, cfg.M)
cube = fr.simulate_beat_cube(cfg, targets, clutter=clutter0, sigma=sigma28,
                             rng=np.random.default_rng(SEED))
rd = fr.range_doppler(cube)
rd2 = fr.range_doppler(fr.mti_filter(cube, 2))
rd3 = fr.range_doppler(fr.mti_filter(cube, 3))
sup2 = 10*np.log10(rd[:, rd.shape[1]//2].max() / rd2[:, rd2.shape[1]//2].max())
sup3 = 10*np.log10(rd[:, rd.shape[1]//2].max() / rd3[:, rd3.shape[1]//2].max())
R['mti']['static_suppression_2p_db'] = float(sup2)
R['mti']['static_suppression_3p_db'] = float(sup3)
print("E1  static-scene zero-Doppler suppression: %.1f dB (2p), %.1f dB (3p)"
      % (sup2, sup3))

# ---------------- E2: clutter internal motion ------------------------------
sv_grid = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5])
att2, att3 = fx.clutter_spread_study(cfg, sv_grid, n_trials=40, seed=1)  # noise floor at 85 dB int-SNR
th_sv = np.linspace(0.02, 0.55, 120)
ca2_th = fx.clutter_attenuation_theory(th_sv, cfg, 2)
ca3_th = fx.clutter_attenuation_theory(th_sv, cfg, 3)
R['clutter_spread'] = {
    'sigma_v': sv_grid.tolist(),
    'att2_db': (10*np.log10(att2)).tolist(),
    'att3_db': (10*np.log10(att3)).tolist(),
}
print("E2  attenuation @ sigma_v=0.2: %.1f dB (2p), %.1f dB (3p) | theory %.1f / %.1f"
      % (10*np.log10(att2[3]), 10*np.log10(att3[3]),
         10*np.log10(fx.clutter_attenuation_theory(0.2, cfg, 2)),
         10*np.log10(fx.clutter_attenuation_theory(0.2, cfg, 3))))

fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.plot(th_sv, 10*np.log10(ca2_th), '-', color='C0', lw=1.2, label='2-pulse, theory')
ax.plot(th_sv, 10*np.log10(ca3_th), '-', color='C1', lw=1.2, label='3-pulse, theory')
ax.plot(sv_grid, 10*np.log10(att2), 'o', color='C0', ms=4.5, label='2-pulse, measured')
ax.plot(sv_grid, 10*np.log10(att3), 's', color='C1', ms=4.5, label='3-pulse, measured')
ax.set(xlabel=r'Clutter velocity spread $\sigma_v$ (m/s)',
       ylabel='Clutter attenuation (dB)', ylim=(0, 100), xlim=(-0.02, 0.55))
ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig7_clutter_spread.png", bbox_inches="tight")
plt.close(fig)

# ---------------- E3: CA- vs OS-CFAR --------------------------------------
pfa_ca, pfa_os = fx.verify_cfar_pfa(pfa=1e-4, n_maps=4, seed=2)
R['cfar'] = {'pfa_ca_meas': float(pfa_ca), 'pfa_os_meas': float(pfa_os),
             'alpha_os': float(fx.os_cfar_alpha(416, 312, 1e-4))}
print("E3  empirical Pfa on noise: CA %.2e, OS %.2e (design 1e-4), alpha_OS=%.2f"
      % (pfa_ca, pfa_os, R['cfar']['alpha_os']))

snr_mask = np.arange(8, 25, 2.0)
pd_ca, pd_os = fx.masking_experiment(cfg, snr_mask, sep_bins=5,
                                     strong_rel_db=20.0, n_trials=150, seed=3)
R['masking'] = {'snr': snr_mask.tolist(), 'pd_ca': pd_ca.tolist(),
                'pd_os': pd_os.tolist()}
print("E3  masking Pd @ 16 dB: CA %.2f vs OS %.2f" %
      (pd_ca[list(snr_mask).index(16)], pd_os[list(snr_mask).index(16)]))

fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.plot(snr_mask, pd_ca, 'o-', label='CA-CFAR')
ax.plot(snr_mask, pd_os, 's--', label='OS-CFAR (k = 0.75N)')
ax.set(xlabel='Integrated SNR of the weak target (dB)',
       ylabel='Probability of detection $P_d$', ylim=(-0.02, 1.02))
ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
fig.tight_layout(); fig.savefig("figs/fig8_os_vs_ca.png", bbox_inches="tight")
plt.close(fig)

# ---------------- E4: Pd vs SNR, Swerling 0 and 1 --------------------------
snr_grid = np.arange(4, 21, 2.0)
mc0 = fx.pd_vs_snr_sw(cfg, snr_grid, (60.0, 4.0), clutter0, n_trials=200,
                      seed=SEED, swerling=0)
mc1 = fx.pd_vs_snr_sw(cfg, snr_grid, (60.0, 4.0), clutter0, n_trials=200,
                      seed=SEED + 1, swerling=1)
R['pd'] = {'snr': snr_grid.tolist(),
           'sw0_cfar': mc0['pd_cfar'].tolist(), 'sw0_mti': mc0['pd_mti'].tolist(),
           'sw1_cfar': mc1['pd_cfar'].tolist(), 'sw1_mti': mc1['pd_mti'].tolist(),
           'pfa_meas': float(np.mean(mc0['pfa_meas']))}
print("E4  Pfa (Monte-Carlo) = %.2e | Pd@14dB: SW0 %.2f/%.2f  SW1 %.2f/%.2f"
      % (R['pd']['pfa_meas'], mc0['pd_cfar'][5], mc0['pd_mti'][5],
         mc1['pd_cfar'][5], mc1['pd_mti'][5]))

fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.plot(snr_grid, mc0['pd_cfar'], 'o-', color='C0', label='Swerling 0, CA-CFAR')
ax.plot(snr_grid, mc0['pd_mti'], 's--', color='C0', alpha=0.75,
        label='Swerling 0, MTI+CA-CFAR')
ax.plot(snr_grid, mc1['pd_cfar'], 'o-', color='C3', label='Swerling 1, CA-CFAR')
ax.plot(snr_grid, mc1['pd_mti'], 's--', color='C3', alpha=0.75,
        label='Swerling 1, MTI+CA-CFAR')
ax.set(xlabel='Average integrated SNR (dB)',
       ylabel='Probability of detection $P_d$', ylim=(-0.02, 1.02))
ax.grid(alpha=0.3); ax.legend(fontsize=6.8)
fig.tight_layout(); fig.savefig("figs/fig4_pd_vs_snr_v2.png", bbox_inches="tight")
plt.close(fig)

# ---------------- E5: chirp non-linearity ----------------------------------
gam = np.array([0.0, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
loss, width = fx.chirp_nonlinearity_study(cfg, gam)
R['nonlinearity'] = {'gamma': gam.tolist(),
                     'loss_db': loss.tolist(), 'width_m': width.tolist()}
print("E5  peak loss @ gamma=1e-2: %s dB | width@140m: %.2f m (ideal %.2f m)"
      % (np.round(loss[4], 2).tolist(), width[4, 2], width[0, 2]))

fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.4), sharex=True)
for ri, Rm in enumerate((50, 100, 140)):
    axs[0].semilogx(gam[1:], loss[1:, ri], 'o-', label=f'R = {Rm} m')
    axs[1].semilogx(gam[1:], width[1:, ri], 'o-', label=f'R = {Rm} m')
axs[0].set(ylabel='Peak loss (dB)'); axs[0].grid(alpha=0.3, which='both')
axs[1].set(xlabel=r'Sweep non-linearity $\gamma$ (fraction of $B$)',
           ylabel='-3 dB width (m)'); axs[1].grid(alpha=0.3, which='both')
axs[1].axhline(width[0, 0], color='k', lw=0.7, ls=':')
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig9_nonlinearity.png", bbox_inches="tight")
plt.close(fig)

# ---------------- E6: micro-Doppler robustness ------------------------------
(cv_scores, nz_grid, acc_nz, snr_db, acc_prf,
 acc_nz_aug, acc_prf_aug) = fx.md_robustness()
R['md'] = {'cv': cv_scores, 'noise_grid': nz_grid.tolist(),
           'acc_noise': acc_nz.tolist(), 'acc_noise_aug': acc_nz_aug.tolist(),
           'snr_db': snr_db.tolist(),
           'acc_prf10k': acc_prf, 'acc_prf10k_aug': acc_prf_aug}
print("E6  5-fold CV:", {k: f"{m*100:.1f}+/-{s*100:.1f}%" for k, (m, s) in cv_scores.items()})
print("E6  acc vs test noise (fixed-SNR train):",
      dict(zip(nz_grid.tolist(), np.round(acc_nz, 3).tolist())))
print("E6  acc vs test noise (augmented train):",
      dict(zip(nz_grid.tolist(), np.round(acc_nz_aug, 3).tolist())))
print("E6  acc @ PRF 10 kHz: %.3f (fixed) / %.3f (augmented)" % (acc_prf, acc_prf_aug))

fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.plot(snr_db, 100*acc_nz, 'o-', label='trained at 26 dB')
ax.plot(snr_db, 100*acc_nz_aug, 's--', label='SNR-augmented training')
ax.set(xlabel='Test-set body-line SNR (dB)', ylabel='Accuracy (%)', ylim=(30, 102))
ax.invert_xaxis(); ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig10_md_robustness.png", bbox_inches="tight")
plt.close(fig)

json.dump(R, open("results_extended.json", "w"), indent=1)
print(f"\nDone in {time.time()-t0:.0f} s. Figures in ./figs, numbers in results_extended.json")
