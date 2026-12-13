"""Exploratory follow-up to E3, not pre-specified: which predicates carry the supervised
logistic regression. Refits it with each predicate removed and with the NTLM share alone or
paired with one neural score, on the same host split as round3.py. Saved scores only, CPU only.

CUDA_VISIBLE_DEVICES="" python round3_explore.py ROOT OUT_JSON [--threads 8]
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument('root'); ap.add_argument('out')
ap.add_argument('--threads', type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)
assert not torch.cuda.is_available()
R = os.path.join(a.root, 'results'); PREP = os.path.join(a.root, 'data', 'prep')
SEEDS, t0 = range(5), time.time()
HOSTS = ['C17693', 'C19932', 'C22409', 'C18025']
log = lambda *m: print(f'[{time.time() - t0:7.0f}s]', *m, flush=True)
# ---------------------------------------------------------------- data and features (as round2.py)
P = dict(np.load(os.path.join(R, 'pairs.npz')))
fit, te = P['split'] == 0, P['split'] == 1
assert te.sum() == 2_000_525, te.sum()
names = np.load(os.path.join(PREP, 'nodes.npy'), allow_pickle=True)
isC = np.array([str(n).startswith('C') for n in names])
src, dst, win, y = P['src'][te], P['dst'][te], P['win'][te], P['y'][te].astype(int)
src_n = names[src]; keep = src_n != 'C17693'
assert y.sum() == 525 and (y[keep] == 1).sum() == 21

parts = []
for f in sorted(os.listdir(PREP)):
    if f.startswith('day_'):
        z = np.load(os.path.join(PREP, f))
        parts.append(pd.DataFrame({k: z[k] for k in ['win', 'src', 'dst', 'cnt', 'ntlm', 'nov_dst']}))
E = pd.concat(parts, ignore_index=True); del parts
df = pd.DataFrame({'win': win, 'src': src, 'dst': dst}).merge(E, on=['win', 'src', 'dst'], how='left'); del E
assert df['cnt'].notna().all() and len(df) == len(y)
ntlm_lo = np.log((df['ntlm'].values + 0.5) / (df['cnt'].values - df['ntlm'].values + 0.5))
first_lo = np.where(df['nov_dst'].values > 0, 1.0, -1.0)
log('features ready')
rng = np.random.default_rng(0)                         # identical split to round3.py
perm = rng.permutation(np.flatnonzero(y == 0))
half_a, half_b = np.sort(perm[:len(perm) // 2]), np.sort(perm[len(perm) // 2:])
pos_c = np.flatnonzero((y == 1) & ~keep); pos_off = np.flatnonzero((y == 1) & keep)
fi, ti = np.r_[pos_c, half_a], np.r_[pos_off, half_b]
SUBSETS = {'all five (S4)': ['main', 'auth', 'encg', 'ntlm', 'first']}
for p in ['main', 'auth', 'encg', 'ntlm', 'first']:
    SUBSETS[f'without {p}'] = [q for q in SUBSETS['all five (S4)'] if q != p]
SUBSETS |= {'main + ntlm': ['main', 'ntlm'], 'encg + ntlm': ['encg', 'ntlm'], 'auth + ntlm': ['auth', 'ntlm'],
            'ntlm only': ['ntlm'], 'main only': ['main']}
out = {'note': 'EXPLORATORY, not pre-specified; host split of E3a, same benign halves', 'res': {}}
for sd in SEEDS:
    ld = lambda n: np.load(os.path.join(R, f'{n}_scores_seed{sd}.npz'))['logit'].astype(np.float64)
    feats = {'main': -ld('main')[te], 'auth': ld('auth')[te], 'encg': -ld('encg')[te], 'ntlm': ntlm_lo, 'first': first_lo}
    for name, pr in SUBSETS.items():
        X = np.stack([feats[p] for p in pr], 1)
        lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', C=1.0, max_iter=2000)).fit(X[fi], y[fi])
        s = lr.decision_function(X)[ti]; yy = y[ti]
        thr = np.quantile(s[yy == 0], 0.995); hit = (s > thr) & (yy == 1)
        out['res'].setdefault(name, {})[sd] = {'off': int(hit.sum()), 'hosts_k': {h: int((hit & (src_n[ti] == h)).sum()) for h in HOSTS[1:]},
                                              'coef': [round(float(c), 3) for c in lr[-1].coef_[0]]}
    log(f'seed {sd}:', {k: v[sd]['off'] for k, v in out['res'].items()})
json.dump(out, open(a.out, 'w'), indent=1)
log('done')
