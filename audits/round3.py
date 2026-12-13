"""Supervision with real attacks and the cluster bootstrap (protocols/round3.txt, E2 and E3).
First checks that the proxy-fitted KnowGraph re-implementation reproduces round 2, then fits
rule weights on C17693's labelled edges (host split) or its earlier edges (time split) and
scores the other hosts; finally resamples positives in (host, window) and (host, day)
clusters. Uses the saved scores only, CPU only.

CUDA_VISIBLE_DEVICES="" python round3.py ROOT OUT_JSON [--threads 16] [--B 2000]
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument('root'); ap.add_argument('out')
ap.add_argument('--threads', type=int, default=16); ap.add_argument('--B', type=int, default=2000)
ap.add_argument('--skip_e2', action='store_true')
a = ap.parse_args()
torch.set_num_threads(a.threads)
assert not torch.cuda.is_available(), 'round 3 must run on CPU: set CUDA_VISIBLE_DEVICES=""'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from mln import ExactMLN, KNOWGRAPH_RULES

R = os.path.join(a.root, 'results'); PREP = os.path.join(a.root, 'data', 'prep')
EVIL_W, SEEDS, t0 = 150885 // 1800, range(5), time.time()
HOSTS = ['C17693', 'C19932', 'C22409', 'C18025']
KRULES = {'R1': [('main', False), ('ntlm', True)], 'R2': [('encg', False), ('main', True)],
          'R3': [('encg', True), ('main', False)], 'R4': [('first', False), ('main', True)]}
out = {'protocol': 'protocols/round3.txt', 'started': time.strftime('%Y-%m-%d %H:%M:%S')}


def log(*m):
    print(f'[{time.time() - t0:7.0f}s]', *m, flush=True)


def save():
    json.dump(out, open(a.out, 'w'), indent=1, default=float)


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
E = E[(E.src != E.dst) & isC[E.src.values] & isC[E.dst.values]].reset_index(drop=True)
E['dkey'] = (E.src.values.astype(np.int64) << 20) | E.dst.values.astype(np.int64)
fw = E.groupby('dkey')['win'].min()
E['N1'] = (E['win'].values == fw.reindex(E['dkey'].values).values).astype(np.int8)
fs = np.full(len(names), np.iinfo(np.int32).max, np.int64)
np.minimum.at(fs, E.src.values, E.win.values); np.minimum.at(fs, E.dst.values, E.win.values)
E['age_h'] = (E.win.values - fs[E.src.values]) * 0.5
df = pd.DataFrame({'win': win, 'src': src, 'dst': dst}).merge(
    E[['win', 'src', 'dst', 'cnt', 'ntlm', 'nov_dst', 'N1', 'age_h']], on=['win', 'src', 'dst'], how='left')
assert df['cnt'].notna().all() and len(df) == len(y)
del E, fw
ntlm_lo = np.log((df['ntlm'].values + 0.5) / (df['cnt'].values - df['ntlm'].values + 0.5))
first_lo = np.where(df['nov_dst'].values > 0, 1.0, -1.0)
rule = (df['ntlm'].values > 0).astype(float) + (df['nov_dst'].values > 0)
hostage = -np.log1p(df['age_h'].values)
newedge = df['N1'].values.astype(float)
log('features ready')


def tp_at(yy, s, f=0.005):
    fp, tp, _ = roc_curve(yy, s); return float(np.interp(f, fp, tp))


def run(m, L):
    with torch.no_grad():
        return m(torch.tensor(L, dtype=torch.float32)).numpy().astype(np.float64)


def load_ev(sd):
    ld = lambda n: np.load(os.path.join(R, f'{n}_scores_seed{sd}.npz'))['logit'].astype(np.float64)
    return {'main': -ld('main'), 'auth': ld('auth'), 'encg': -ld('encg')}


# ---------------------------------------------------------------- proxy-fitted detectors per seed + sanity check
r2 = json.load(open(os.path.join(R, 'round2.json')))
S = {}          # name -> test scores
sanity = {}
for sd in SEEDS:
    ev = load_ev(sd)
    pr = ['main', 'auth', 'encg']
    m0 = ExactMLN(pr, KNOWGRAPH_RULES, 'main')
    m0.fit(torch.tensor(np.stack([ev[p][fit] for p in pr], 1), dtype=torch.float32), torch.tensor(P['y'][fit]))
    kg = run(m0, np.stack([ev[p][te] for p in pr], 1))
    m2 = ExactMLN(['main', 'encg'], {k: v for k, v in KNOWGRAPH_RULES.items() if k != 'R1_auth'}, 'main')
    m2.fit(torch.tensor(np.stack([ev[p][fit] for p in ['main', 'encg']], 1), dtype=torch.float32), torch.tensor(P['y'][fit]))
    me = run(m2, np.stack([ev[p][te] for p in ['main', 'encg']], 1))
    km4 = ExactMLN(['main', 'ntlm', 'encg', 'first'], KRULES, 'main', init_w=4.0)
    kmln = run(km4, np.stack([ev['main'][te], ntlm_lo, ev['encg'][te], first_lo], 1))
    S[f'Main GNN|s{sd}'] = ev['main'][te]; S[f'EncG|s{sd}'] = ev['encg'][te]
    S[f'MLN main+EncG (R2,R3)|s{sd}'] = me; S[f'KnowGraph re-impl.|s{sd}'] = kg; S[f'Knowledge MLN w=4|s{sd}'] = kmln
    ref = r2['R2_2']['KnowGraph re-impl.'][str(sd)]['0.5%']['tp_interp_all']
    got = tp_at(y, kg)
    sanity[sd] = {'kg_tp_interp': got, 'round2': ref, 'diff': got - ref, 'R1_weight': float(m0.w.data[0])}
    log(f'seed {sd}: KnowGraph TPR@0.5% {got:.4f} (round2 {ref:.4f}), R1 {float(m0.w.data[0]):.3f}')
S['Rule (NTLM+first access)'] = rule; S['HostAge'] = hostage; S['N1 NewEdge'] = newedge
out['sanity'] = sanity
out['sanity_ok'] = bool(all(abs(v['diff']) < 1e-3 for v in sanity.values()))
save()
if not out['sanity_ok']:
    log('SANITY CHECK FAILED: proxy-fitted KnowGraph does not reproduce round 2; aborting'); sys.exit(2)
log('sanity check passed')

# ---------------------------------------------------------------- E3 real-attack supervision
rng = np.random.default_rng(0)
ben_idx = np.flatnonzero(y == 0)
perm = rng.permutation(ben_idx)
half_a, half_b = np.sort(perm[:len(perm) // 2]), np.sort(perm[len(perm) // 2:])
pos_c = np.flatnonzero((y == 1) & ~keep); pos_off = np.flatnonzero((y == 1) & keep)
med_w = np.median(win[pos_c])
pos_c_early, pos_c_late = pos_c[win[pos_c] <= med_w], pos_c[win[pos_c] > med_w]
splits = {'E3a host split': (np.r_[pos_c, half_a], np.r_[pos_off, half_b]),
          'E3b time split': (np.r_[pos_c_early, half_a], np.r_[pos_c_late, pos_off, half_b])}
out['E3_split_sizes'] = {'c17693_early': int(len(pos_c_early)), 'c17693_late': int(len(pos_c_late)),
                         'off_host': int(len(pos_off)), 'benign_half': int(len(half_a)), 'median_window': float(med_w)}


def fit_weighted(preds, rules, L, yy, l2=1e-3, iters=200):
    m = ExactMLN(preds, rules, 'main')
    Lt, yt = torch.tensor(L, dtype=torch.float32), torch.tensor(yy, dtype=torch.float32)
    pw = torch.tensor(float((yy == 0).sum()) / float((yy == 1).sum()))
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.LBFGS(m.parameters(), max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = bce(m(Lt), yt) + l2 * (m.w.pow(2).sum() + (m.a - 1).pow(2).sum())
        loss.backward(); return loss
    opt.step(closure)
    prm = {n: round(float(v), 3) for n, v in zip(m.rule_names, m.w.tolist())} | \
          {f'scale_{p}': round(float(v), 3) for p, v in zip(preds, m.a.tolist())}
    return m, prm


def eval_test(s, ti):
    yy = y[ti]; ss = s[ti]
    thr = np.quantile(ss[yy == 0], 0.995)
    hit = (ss > thr) & (yy == 1)
    o = {'tp_interp': tp_at(yy, ss), 'off_host_hits': int((hit & keep[ti]).sum()),
         'hosts_k': {h: int((hit & (src_n[ti] == h)).sum()) for h in HOSTS}}
    late = np.isin(ti, pos_c_late)
    if late.any():
        o['late_c17693_hits'] = int((hit & late).sum()); o['late_c17693_n'] = int(late.sum())
    return o


E3 = {}
for sd in SEEDS:
    ev = load_ev(sd)
    feats = {'main': ev['main'][te], 'auth': ev['auth'][te], 'encg': ev['encg'][te], 'ntlm': ntlm_lo, 'first': first_lo}
    cfg = {'S1 KnowGraph rules, learned auth': (['main', 'auth', 'encg'], KNOWGRAPH_RULES),
           'S2 R1-R3, observed NTLM': (['main', 'ntlm', 'encg'], {k: KRULES[k] for k in ('R1', 'R2', 'R3')}),
           'S3 R1-R4, observed NTLM + first': (['main', 'ntlm', 'encg', 'first'], KRULES)}
    for sname, (fi, ti) in splits.items():
        res = {}
        for cname, (pr, rules) in cfg.items():
            L = np.stack([feats[p] for p in pr], 1)
            m, prm = fit_weighted(pr, rules, L[fi], y[fi])
            res[cname] = eval_test(run(m, L), ti) | {'params': prm}
        X = np.stack([feats[p] for p in ['main', 'auth', 'encg', 'ntlm', 'first']], 1)
        lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', C=1.0, max_iter=2000))
        lr.fit(X[fi], y[fi])
        res['S4 logistic regression (no rules)'] = eval_test(lr.decision_function(X), ti) | \
            {'coef': [round(float(c), 3) for c in lr[-1].coef_[0]]}
        res['ref KnowGraph re-impl. (proxy-fitted)'] = eval_test(S[f'KnowGraph re-impl.|s{sd}'], ti)
        res['ref Knowledge MLN w=4'] = eval_test(S[f'Knowledge MLN w=4|s{sd}'], ti)
        E3.setdefault(sname, {})[sd] = res
        log(f'E3 {sname} seed {sd}: off-host hits', {k: v['off_host_hits'] for k, v in res.items()})
    out['E3'] = E3; save()

# decision rule (E3a)
dec = {}
for cname in E3['E3a host split'][0]:
    if cname.startswith('ref'):
        continue
    hits = [E3['E3a host split'][sd][cname]['off_host_hits'] for sd in SEEDS]
    dec[cname] = {'hits_per_seed': hits, 'le2_in_4of5': sum(h <= 2 for h in hits) >= 4,
                  'ge5_in_4of5': sum(h >= 5 for h in hits) >= 4}
verdict = ('supervision matters' if any(v['ge5_in_4of5'] for v in dec.values()) else
           'no change off-host' if all(v['le2_in_4of5'] for v in dec.values()) else 'inconclusive')
out['E3_decision'] = {'per_config': dec, 'verdict': verdict}; save()
log('E3 verdict:', verdict)
if a.skip_e2:
    sys.exit(0)

# ---------------------------------------------------------------- E2 cluster bootstrap
pos = np.flatnonzero(y == 1)
ph, pw_, pd_ = src_n[pos], win[pos], win[pos] // 48
ben_scores = {k: s[y == 0] for k, s in S.items()}
pos_scores = {k: s[pos] for k, s in S.items()}
schemes = {}
for sch, cl in (('C1 host-window', pw_), ('C2 host-day', pd_)):
    groups = {h: [np.flatnonzero((ph == h) & (cl == c)) for c in np.unique(cl[ph == h])] for h in HOSTS}
    schemes[sch] = groups
out['E2_n_clusters'] = {sch: {h: len(g) for h, g in groups.items()} for sch, groups in schemes.items()}
obs = {}
for k in S:
    thr = np.quantile(ben_scores[k], 0.995); hit = pos_scores[k] > thr
    obs[k] = {'strict_tpr_all': float(hit.mean()), 'off_host_hits': int(hit[ph != 'C17693'].sum())}
out['E2_observed'] = obs; save()

rng = np.random.default_rng(0); nb = int((y == 0).sum())
acc = {sch: {k: {'tpr_all': [], 'tpr_off': []} for k in S} for sch in schemes}
for b in range(a.B):
    idx = rng.integers(0, nb, nb)
    thr = {k: np.quantile(ben_scores[k][idx], 0.995) for k in S}
    for sch, groups in schemes.items():
        sel = {h: np.concatenate([groups[h][i] for i in rng.integers(0, len(groups[h]), len(groups[h]))]) for h in HOSTS}
        allp = np.concatenate(list(sel.values())); offp = np.concatenate([sel[h] for h in HOSTS[1:]])
        for k in S:
            hit = pos_scores[k] > thr[k]
            acc[sch][k]['tpr_all'].append(float(hit[allp].mean())); acc[sch][k]['tpr_off'].append(float(hit[offp].mean()))
    if b % 100 == 0 or b == a.B - 1:
        log(f'E2 replicate {b + 1}/{a.B}')
        pct = lambda v: [float(np.percentile(v, q)) for q in (2.5, 50, 97.5)]
        out['E2'] = {sch: {k: {m: pct(v) for m, v in d.items()} | {'B_done': b + 1} for k, d in A.items()}
                     for sch, A in acc.items()}
        save()


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


out['E2_wilson_off_host'] = {k: wilson(v['off_host_hits'], 21) for k, v in obs.items()}
out['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); save()
log('done')
