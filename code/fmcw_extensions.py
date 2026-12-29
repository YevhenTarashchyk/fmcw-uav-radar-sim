"""
fmcw_extensions.py
==================
Additional experiments that strengthen the base study in fmcw_radar_sim.py:

  E1. 2- vs 3-pulse MTI: frequency responses, notch widths, measured suppression
  E2. Clutter with internal motion: attenuation vs spectral width + closed-form theory
  E3. OS-CFAR vs CA-CFAR in a multi-target (masking) scene, Rohling-style
  E4. Swerling-1 fluctuating target in the Pd-vs-SNR study
  E5. Chirp non-linearity: range-peak loss and broadening vs ripple amplitude
  E6. Micro-Doppler robustness: k-fold CV, classifier comparison,
      accuracy vs test SNR, and PRF (train/test) mismatch

All signals are synthetic; every number is produced by running this code.
"""

import numpy as np
from scipy.ndimage import rank_filter
from scipy.special import gammaln, betaln
from scipy.optimize import brentq

import fmcw_radar_sim as fr

C = fr.C


# ----------------------------------------------------------------------------
# E1 / E2. MTI responses and clutter with internal motion
# ----------------------------------------------------------------------------
def mti_power_response(f, T, n_pulse=2):
    """|H(f)|^2 of the binomial canceller (unit target gain reference)."""
    if n_pulse == 2:
        return 4 * np.sin(np.pi * f * T) ** 2
    if n_pulse == 3:
        return 16 * np.sin(np.pi * f * T) ** 4
    raise ValueError


def mti_notch_halfwidth(cfg, n_pulse=2, level_db=-6.0):
    """Velocity half-width of the MTI notch where the target power gain is
    below `level_db` (relative to unit gain)."""
    lev = 10 ** (level_db / 10)
    if n_pulse == 2:                    # 4 sin^2 = lev
        x = np.arcsin(np.sqrt(lev) / 2)
    else:                               # 16 sin^4 = lev
        x = np.arcsin(lev ** 0.25 / 2)
    f = x / (np.pi * cfg.PRI)
    return f * cfg.lam / 2              # m/s


def clutter_attenuation_theory(sigma_v, cfg, n_pulse=2):
    """Closed-form clutter attenuation of the binomial canceller for clutter
    whose Doppler spectrum is Gaussian with velocity std sigma_v.
    Derivation: E|H2|^2 = 2 - 2 e^{-u^2/2},
                E|H3|^2 = 6 - 8 e^{-u^2/2} + 2 e^{-2 u^2},  u = 2*pi*sigma_f*T,
    with sigma_f = 2 sigma_v / lambda."""
    u = 2 * np.pi * (2 * np.asarray(sigma_v, float) / cfg.lam) * cfg.PRI
    if n_pulse == 2:
        eh2 = 2 - 2 * np.exp(-u ** 2 / 2)
    else:
        eh2 = 6 - 8 * np.exp(-u ** 2 / 2) + 2 * np.exp(-2 * u ** 2)
    with np.errstate(divide='ignore'):
        return 1.0 / eh2


def clutter_spread_study(cfg, sigma_v_grid, n_scat=40, n_trials=40,
                         noise_snr_db=85.0, seed=0):
    """Measured total-power clutter attenuation of the 2- and 3-pulse
    cancellers vs clutter internal-motion spread sigma_v.

    Each clutter scatterer gets a fixed random radial velocity ~N(0, sigma_v)
    for the dwell (wind-driven internal motion). Attenuation is the ratio of
    total map power before/after the canceller; the noise floor (set deep via
    noise_snr_db) caps the measurable attenuation at sigma_v -> 0."""
    rng = np.random.default_rng(seed)
    sigma = fr.noise_sigma_for_snr(1.0, noise_snr_db, cfg.Ns, cfg.M)
    att2, att3 = [], []
    for sv in sigma_v_grid:
        a2 = a3 = 0.0
        for _ in range(n_trials):
            cl = [{'range': r, 'velocity': v, 'amp': a}
                  for r, v, a in zip(rng.uniform(5, 120, n_scat),
                                     rng.normal(0.0, sv, n_scat) if sv > 0
                                     else np.zeros(n_scat),
                                     rng.uniform(2.0, 8.0, n_scat))]
            cube = fr.simulate_beat_cube(cfg, [], clutter=cl, sigma=sigma, rng=rng)
            p0 = fr.range_doppler(cube).sum()
            a2 += p0 / fr.range_doppler(fr.mti_filter(cube, 2)).sum()
            a3 += p0 / fr.range_doppler(fr.mti_filter(cube, 3)).sum()
        att2.append(a2 / n_trials)
        att3.append(a3 / n_trials)
    return np.asarray(att2), np.asarray(att3)


# ----------------------------------------------------------------------------
# E3. OS-CFAR (Rohling) and the masking experiment
# ----------------------------------------------------------------------------
def os_cfar_alpha(N, k, pfa):
    """Threshold multiplier of OS-CFAR for exponential (square-law) noise.
    Solves  Pfa = k * C(N,k) * B(alpha + N - k + 1, k)  for alpha
    (Rohling 1983)."""
    def log_pfa_err(a):
        return (np.log(k) + gammaln(N + 1) - gammaln(k + 1)
                - gammaln(N - k + 1) + betaln(a + N - k + 1, k)) - np.log(pfa)
    return brentq(log_pfa_err, 1e-6, 1e5)


def os_cfar_2d(power, guard=(2, 2), train=(8, 8), pfa=1e-4, k_frac=0.75):
    """2-D ordered-statistic CFAR with the same window geometry as ca_cfar_2d.
    The k-th smallest training cell (k = k_frac*N) estimates the noise level,
    which makes the threshold insensitive to a few strong interfering targets
    inside the training window."""
    gr, gd = guard
    tr, td = train
    fp = np.ones((2 * (gr + tr) + 1, 2 * (gd + td) + 1), bool)
    fp[tr:tr + 2 * gr + 1, td:td + 2 * gd + 1] = False   # exclude guard + CUT
    N = int(fp.sum())
    k = int(round(k_frac * N))
    xk = rank_filter(power, rank=k - 1, footprint=fp, mode='reflect')
    thr = os_cfar_alpha(N, k, pfa) * xk
    return power > thr, thr


def verify_cfar_pfa(pfa=1e-4, shape=(600, 400), n_maps=4, seed=0):
    """Empirical Pfa of both detectors on pure exponential noise maps."""
    rng = np.random.default_rng(seed)
    fa_ca = fa_os = cells = 0
    for _ in range(n_maps):
        power = rng.exponential(1.0, size=shape)
        det_ca, _ = fr.ca_cfar_2d(power, pfa=pfa)
        det_os, _ = os_cfar_2d(power, pfa=pfa)
        fa_ca += det_ca.sum(); fa_os += det_os.sum(); cells += power.size
    return fa_ca / cells, fa_os / cells


def masking_experiment(cfg, snr_grid_db, sep_bins=5, strong_rel_db=20.0,
                       v_t=6.0, r_weak=60.0, pfa=1e-4, n_trials=150, seed=0):
    """Pd of a WEAK target whose CFAR training window contains a much stronger
    target `sep_bins` range bins away (same Doppler): CA- vs OS-CFAR."""
    rng = np.random.default_rng(seed)
    r_strong = r_weak + sep_bins * cfg.range_res
    a_strong = 10 ** (strong_rel_db / 20)
    r_ax = cfg.range_axis()
    rb = int(np.argmin(np.abs(r_ax - r_weak)))
    d_ax = cfg.velocity_axis()
    db = int(np.argmin(np.abs(d_ax - v_t)))

    # evaluate CFAR on a crop around the weak target (contains the full
    # training geometry) so the rank filter stays cheap
    H = 30
    pd_ca, pd_os = [], []
    for snr in snr_grid_db:
        sigma = fr.noise_sigma_for_snr(1.0, snr, cfg.Ns, cfg.M)
        hits_ca = hits_os = 0
        tgts = [{'range': r_weak, 'velocity': v_t, 'amp': 1.0},
                {'range': r_strong, 'velocity': v_t, 'amp': a_strong}]
        for _ in range(n_trials):
            cube = fr.simulate_beat_cube(cfg, tgts, sigma=sigma, rng=rng)
            power = fr.range_doppler(cube)[rb - H:rb + H + 1, db - H:db + H + 1]
            det_ca, _ = fr.ca_cfar_2d(power, pfa=pfa)
            det_os, _ = os_cfar_2d(power, pfa=pfa)
            sl = (slice(H - 1, H + 2), slice(H - 1, H + 2))
            hits_ca += det_ca[sl].any()
            hits_os += det_os[sl].any()
        pd_ca.append(hits_ca / n_trials)
        pd_os.append(hits_os / n_trials)
    return np.asarray(pd_ca), np.asarray(pd_os)


# ----------------------------------------------------------------------------
# E4. Pd vs SNR with Swerling-0 and Swerling-1 targets
# ----------------------------------------------------------------------------
def pd_vs_snr_sw(cfg, snr_grid_db, target_rv, clutter, pfa=1e-4,
                 n_trials=200, seed=0, swerling=0):
    """Same protocol as fr.pd_vs_snr, with optional Swerling-1 amplitude
    fluctuation (Rayleigh amplitude with E[a^2] = 1, drawn per trial;
    the SNR axis is then the AVERAGE integrated SNR)."""
    rng = np.random.default_rng(seed)
    out = {'snr': np.asarray(snr_grid_db, float),
           'pd_cfar': [], 'pd_mti': [], 'pfa_meas': []}
    for snr in snr_grid_db:
        sigma = fr.noise_sigma_for_snr(1.0, snr, cfg.Ns, cfg.M)
        d1 = d2 = fa = cells = 0
        for _ in range(n_trials):
            amp = rng.rayleigh(1 / np.sqrt(2)) if swerling == 1 else 1.0
            tgt = [{'range': target_rv[0], 'velocity': target_rv[1], 'amp': amp}]
            cube = fr.simulate_beat_cube(cfg, tgt, clutter=clutter,
                                         sigma=sigma, rng=rng)
            ok, nfa, ncell = fr._evaluate(cfg, fr.range_doppler(cube),
                                          target_rv, pfa)
            ok2, _, _ = fr._evaluate(cfg, fr.range_doppler(fr.mti_filter(cube, 2)),
                                     target_rv, pfa)
            d1 += ok; d2 += ok2; fa += nfa; cells += ncell
        out['pd_cfar'].append(d1 / n_trials)
        out['pd_mti'].append(d2 / n_trials)
        out['pfa_meas'].append(fa / max(cells, 1))
    for k in ('pd_cfar', 'pd_mti', 'pfa_meas'):
        out[k] = np.asarray(out[k])
    return out


# ----------------------------------------------------------------------------
# E5. Chirp non-linearity
# ----------------------------------------------------------------------------
def chirp_nonlinearity_study(cfg, gamma_grid, ranges=(50.0, 100.0, 140.0), pad=8):
    # NOTE: 140 m (not 150 m) keeps the beat tone clear of the Nyquist edge:
    # at R = 150 m the beat frequency equals exactly fs/2 and half of the
    # response mainlobe would fall outside the positive-frequency spectrum.
    """Stretch processing with a sinusoidally non-linear sweep.

    The transmit instantaneous frequency is f(t) = f0 + S t + gamma*B*sin(2*pi*t/Tc);
    the receiver mixes with the SAME (non-linear) chirp, so only the residual
    phase  phi_nl(t) - phi_nl(t - tau)  reaches the beat signal, which grows
    with the delay tau = 2R/c (worse at long range).

    Returns peak loss (dB, vs gamma = 0) and -3 dB width (in metres) of the
    windowed, zero-padded range response for each (gamma, range)."""
    t = np.arange(cfg.Ns) / cfg.fs
    w = np.hanning(cfg.Ns)
    nfft = pad * cfg.Ns
    df = cfg.fs / nfft
    dR_bin = df * C / (2 * cfg.S)

    def phase(x, gamma):        # transmit phase (carrier term omitted: cancels)
        lin = 2 * np.pi * 0.5 * cfg.S * x ** 2
        nl = gamma * cfg.B * cfg.Tc * (1 - np.cos(2 * np.pi * x / cfg.Tc))
        return lin + nl

    loss = np.zeros((len(gamma_grid), len(ranges)))
    width = np.zeros_like(loss)
    ref_peak = {}
    for gi, g in enumerate(gamma_grid):
        for ri, R in enumerate(ranges):
            tau = 2 * R / C
            beat = np.exp(1j * (phase(t, g) - phase(t - tau, g)))
            spec = np.abs(np.fft.fft(beat * w, n=nfft)) ** 2
            spec = spec[: nfft // 2]
            pk = spec.max()
            if g == 0:
                ref_peak[ri] = pk
            loss[gi, ri] = 10 * np.log10(pk / ref_peak[ri])
            above = spec >= pk / 2
            width[gi, ri] = above.sum() * dR_bin
    return loss, width


# ----------------------------------------------------------------------------
# E6. Micro-Doppler robustness
# ----------------------------------------------------------------------------
def md_generate_set(n_per_class, cfg, seed, noise=0.05):
    rng = np.random.default_rng(seed)
    classes = ['drone', 'car', 'pedestrian']
    X, y = [], []
    for ci, k in enumerate(classes):
        for _ in range(n_per_class):
            sig = fr.simulate_md_signature(k, cfg, rng, noise=noise)
            X.append(fr.md_features(sig, cfg))
            y.append(ci)
    return np.asarray(X), np.asarray(y)


def md_robustness(base_noise=0.05, n_per_class=150, seed_train=3, seed_test=11):
    """(a) 5-fold CV of three classifiers on the standard dataset,
       (b) accuracy vs test-set noise level (train fixed at base_noise),
       (c) accuracy on a test set generated at half the PRF (10 kHz)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import cross_val_score, StratifiedKFold

    cfg = fr.MDConfig()
    X, y = md_generate_set(n_per_class, cfg, seed_train, noise=base_noise)

    models = {
        'Random forest': RandomForestClassifier(n_estimators=300, random_state=0),
        'SVM (RBF)': SVC(C=10, gamma='scale', random_state=0),
        'Logistic regression': LogisticRegression(max_iter=5000),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    cv_scores = {}
    for name, mdl in models.items():
        pipe = make_pipeline(StandardScaler(), mdl)
        s = cross_val_score(pipe, X, y, cv=cv)
        cv_scores[name] = (float(s.mean()), float(s.std()))

    # fixed trained model for the robustness sweeps
    pipe = make_pipeline(StandardScaler(),
                         RandomForestClassifier(n_estimators=300, random_state=0))
    pipe.fit(X, y)

    noise_grid = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
    acc_noise = []
    for i, nz in enumerate(noise_grid):
        Xt, yt = md_generate_set(45, cfg, seed_test + i, noise=float(nz))
        acc_noise.append(float(pipe.score(Xt, yt)))

    cfg10 = fr.MDConfig(prf=10e3)
    Xp, yp = md_generate_set(45, cfg10, seed_test + 100, noise=base_noise)
    acc_prf = float(pipe.score(Xp, yp))

    # --- noise-AUGMENTED training: per-signature noise ~ U(0.05, 0.5) --------
    rng = np.random.default_rng(seed_train)
    classes = ['drone', 'car', 'pedestrian']
    Xa, ya = [], []
    for ci, kind in enumerate(classes):
        for _ in range(n_per_class):
            nz = rng.uniform(0.05, 0.5)
            Xa.append(fr.md_features(
                fr.simulate_md_signature(kind, cfg, rng, noise=nz), cfg))
            ya.append(ci)
    pipe_a = make_pipeline(StandardScaler(),
                           RandomForestClassifier(n_estimators=300, random_state=0))
    pipe_a.fit(np.asarray(Xa), np.asarray(ya))
    acc_noise_aug = []
    for i, nz in enumerate(noise_grid):
        Xt, yt = md_generate_set(45, cfg, seed_test + i, noise=float(nz))
        acc_noise_aug.append(float(pipe_a.score(Xt, yt)))
    acc_prf_aug = float(pipe_a.score(Xp, yp))

    snr_db = 20 * np.log10(1.0 / noise_grid)     # body-line amp = 1
    return (cv_scores, noise_grid, np.asarray(acc_noise), snr_db, acc_prf,
            np.asarray(acc_noise_aug), acc_prf_aug)
