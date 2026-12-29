"""Supplementary checks quoted in the paper but not covered by run_extended.py.

  C1. Per-bin noise power after the 2-pulse canceller vs 4 sin^2(pi f T).
  C2. Ablation: micro-Doppler features WITHOUT noise-floor subtraction.
  C3. Average rotor-to-body power ratio of the simulated drone signatures.
"""
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fmcw_radar_sim as fr
import fmcw_extensions as fx

R = {}
cfg = fr.RadarConfig()

# ---- C1: coloured noise after MTI ------------------------------------------
rng = np.random.default_rng(0)
acc = 0.0
for _ in range(40):
    cube = fr.simulate_beat_cube(cfg, [{'range': 60.0, 'amp': 0.0}], sigma=1.0, rng=rng)
    acc = acc + fr.range_doppler(fr.mti_filter(cube, 2)).mean(axis=0)
f = np.fft.fftshift(np.fft.fftfreq(cfg.M - 1, d=cfg.PRI))
theory = fx.mti_power_response(f, cfg.PRI, 2)
b4 = int(np.argmin(np.abs(f * cfg.lam / 2 - 4.0)))
R['noise_colour'] = {'correlation': float(np.corrcoef(acc, theory)[0, 1]),
                     'bin_4mps_vs_mean_db': float(10 * np.log10(acc[b4] / acc.mean()))}

# ---- C2: features without noise-floor subtraction ---------------------------
def features_raw(sig, c):
    v, tt, S = fr.md_spectrogram(sig, c)
    spec = S.mean(axis=1)
    spec = spec / spec.sum()
    cen = float((v * spec).sum())
    bw = float(np.sqrt(((v - cen) ** 2 * spec).sum()))
    p95 = float(np.percentile(np.abs(v - cen)[spec > spec.max() * 0.02], 95))
    ent = float(-(spec * np.log(spec + 1e-12)).sum())
    env = S.sum(axis=0)
    fe = np.abs(np.fft.rfft(env - env.mean())); fe[0] = 0
    cad = float(np.fft.rfftfreq(env.size, d=tt[1] - tt[0])[np.argmax(fe)])
    return np.array([bw, p95, ent, cad, float(spec[np.abs(v - cen) > 2.0].sum())])

def dataset(n, seed, noise, feat, c=None):
    c = c or fr.MDConfig()
    g = np.random.default_rng(seed)
    X, y = [], []
    for i, kind in enumerate(['drone', 'car', 'pedestrian']):
        for _ in range(n):
            nz = noise(g) if callable(noise) else noise
            X.append(feat(fr.simulate_md_signature(kind, c, g, noise=nz), c)); y.append(i)
    return np.array(X), np.array(y)

grid = [0.05, 0.1, 0.2, 0.4, 0.8]
R['no_floor_subtraction'] = {'noise_grid': grid}
for name, nz in (('fixed', 0.05), ('augmented', lambda g: g.uniform(0.05, 0.5))):
    m = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=0))
    m.fit(*dataset(150, 3, nz, features_raw))
    R['no_floor_subtraction'][name] = [float(m.score(*dataset(45, 11 + i, s, features_raw)))
                                       for i, s in enumerate(grid)]
    R['no_floor_subtraction'][name + '_prf10k'] = float(
        m.score(*dataset(45, 111, 0.05, features_raw, fr.MDConfig(prf=10e3))))

# ---- C3: rotor-to-body average power ratio (body amplitude = 1) ---------------
g = np.random.default_rng(3)
c = fr.MDConfig(); t = np.arange(c.n) / c.prf
ratio = []
for _ in range(300):
    cb = g.uniform(0.8, 1.0); g.uniform(-8, 8)
    nr = g.choice([2, 4]); fr0 = g.uniform(80, 160); bl = g.uniform(0.06, 0.13)
    mic = sum(0.35 * fr._rotor_return(t + g.uniform(0, 1e-3), c.lam,
                                      fr0 * g.uniform(0.95, 1.05), 2, bl, cb) for _ in range(nr))
    ratio.append(10 * np.log10(np.var(mic)))
R['rotor_to_body_db'] = {'median': float(np.median(ratio)),
                         'p5': float(np.percentile(ratio, 5)), 'p95': float(np.percentile(ratio, 95))}
json.dump(R, open('results_checks.json', 'w'), indent=1)
print(json.dumps(R, indent=1))
