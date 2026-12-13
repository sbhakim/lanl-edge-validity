"""Fidelity checks (protocols/round3.txt, E4 and addendum C): the same detectors and baselines
scored from new score files, either with EncG retrained at larger subgraph caps or with all
models retrained on the NTLM-only graph. Reports pooled TPR at 0.5% FPR, strict per-host hits
(above the 99.5th percentile of benign scores), off-host hits and the learned R1 weight.

Larger caps: --prep data/prep --pairs results/pairs.npz --main results --auth results
             --encg results/caps --encg_tag _cap1000
NTLM-only:   --prep data/prep_ntlm --pairs results/ntlm/pairs.npz --main results/ntlm --encg results/ntlm

python fidelity.py --name NAME --prep DIR --pairs PAIRS.npz --main DIR [--auth DIR] --encg DIR --out OUT_JSON
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_curve, roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from mln import ExactMLN, KNOWGRAPH_RULES

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--prep', required=True); ap.add_argument('--pairs', required=True)
ap.add_argument('--main', required=True); ap.add_argument('--auth', default=None)
ap.add_argument('--encg', required=True); ap.add_argument('--encg_tag', default='')
ap.add_argument('--seeds', default='0,1,2,3,4')
ap.add_argument('--out', required=True)
a = ap.parse_args()
torch.set_num_threads(8)
FPR = 0.005
seeds = [int(s) for s in a.seeds.split(',')]

P = dict(np.load(a.pairs))
fit, te = P['split'] == 0, P['split'] == 1
names = np.load(os.path.join(a.prep, 'nodes.npy'), allow_pickle=True)
src_n = names[P['src'][te]]; y = P['y'][te].astype(int); win = P['win'][te]
parts = []
for f in sorted(os.listdir(a.prep)):
    if f.startswith('day_'):
        z = np.load(os.path.join(a.prep, f))
        parts.append(pd.DataFrame({k: z[k] for k in ['win', 'src', 'dst', 'cnt', 'ntlm', 'nov_dst']}))
E = pd.concat(parts, ignore_index=True)
df = pd.DataFrame({'win': win, 'src': P['src'][te], 'dst': P['dst'][te]}).merge(E, on=['win', 'src', 'dst'], how='left')
assert df['cnt'].notna().all()
ntlm = (df['ntlm'].values > 0).astype(float); first = (df['nov_dst'].values > 0).astype(float)
hosts = sorted(np.unique(src_n[y == 1]).tolist())
isC = np.array([str(n).startswith('C') for n in names])
cc = E[(E['src'] != E['dst']) & isC[E['src'].values] & isC[E['dst'].values]]
fs = np.full(len(names), np.iinfo(np.int32).max, np.int64)
np.minimum.at(fs, cc['src'].values, cc['win'].values); np.minimum.at(fs, cc['dst'].values, cc['win'].values)
age_h = (win - fs[P['src'][te]]) * 0.5
pk = (cc['src'].values.astype(np.int64) << 20) | cc['dst'].values
first_pair = pd.Series(cc['win'].values).groupby(pk).min()
te_pk = (P['src'][te].astype(np.int64) << 20) | P['dst'][te]
new_edge = (win == first_pair.reindex(te_pk).values).astype(float)
del E, parts, cc
keep = src_n != 'C17693'
KR = {'R1': [('main', False), ('ntlm', True)], 'R2': [('encg', False), ('main', True)],
      'R3': [('encg', True), ('main', False)], 'R4': [('first', False), ('main', True)]}


def tp_at(yy, s, f=FPR):
    fp, tp, _ = roc_curve(yy, s)
    return float(np.interp(f, fp, tp))


def summ(s):
    thr = np.quantile(s[y == 0], 1 - FPR)
    ph = {h: int(((src_n == h) & (y == 1) & (s > thr)).sum()) for h in hosts}
    return {'tp': tp_at(y, s), 'auc': float(roc_auc_score(y, s)), 'tp_excl': tp_at(y[keep], s[keep]),
            'per_host': ph, 'off_host': int(sum(v for h, v in ph.items() if h != 'C17693')),
            'strict_total': int(sum(ph.values()))}


def mln_fit_score(preds, rules, ev):
    m = ExactMLN(preds, rules, 'main')
    params = m.fit(torch.tensor(np.stack([ev[p][fit] for p in preds], 1), dtype=torch.float32), torch.tensor(P['y'][fit]))
    with torch.no_grad():
        s = m(torch.tensor(np.stack([ev[p][te] for p in preds], 1), dtype=torch.float32)).numpy()
    return s, params


res = {'name': a.name, 'args': vars(a), 'hosts': hosts,
       'n_mal_per_host': {h: int(((src_n == h) & (y == 1)).sum()) for h in hosts}, 'seeds': {}}
for sd in seeds:
    ld = lambda d, n: np.load(os.path.join(d, n))['logit']
    ev = {'main': -ld(a.main, f'main_scores_seed{sd}.npz'),
          'encg': -ld(a.encg, f'encg{a.encg_tag}_scores_seed{sd}.npz')}
    S, W = {}, {}
    S['Main GNN'] = ev['main'][te]; S['EncG'] = ev['encg'][te]
    S['MLN main+EncG (R2,R3)'], W['R2R3'] = mln_fit_score(
        ['main', 'encg'], {k: v for k, v in KNOWGRAPH_RULES.items() if k != 'R1_auth'}, ev)
    if a.auth:
        ev['auth'] = ld(a.auth, f'auth_scores_seed{sd}.npz')
        S['KnowGraph re-impl.'], W['KG'] = mln_fit_score(['main', 'auth', 'encg'], KNOWGRAPH_RULES, ev)
    evk = {'main': ev['main'][te], 'encg': ev['encg'][te],
           'ntlm': np.log((df['ntlm'].values + 0.5) / (df['cnt'].values - df['ntlm'].values + 0.5)),
           'first': np.where(first > 0, 1.0, -1.0)}
    kp = ['main', 'ntlm', 'encg', 'first'] if a.auth else ['main', 'encg', 'first']
    kr = KR if a.auth else {k: v for k, v in KR.items() if k != 'R1'}
    km = ExactMLN(kp, kr, 'main', init_w=4.0)
    with torch.no_grad():
        S['Knowledge MLN (w=4)' + ('' if a.auth else ', no R1')] = km(torch.tensor(np.stack([evk[p] for p in kp], 1),
                                                                                  dtype=torch.float32)).numpy()
    if sd == seeds[0]:
        S['Rule (NTLM + first)' if a.auth else 'Rule (first access)'] = (ntlm + first) if a.auth else first
        S['Host age'] = -np.log1p(age_h); S['New edge'] = new_edge
    res['seeds'][sd] = {'models': {k: summ(s) for k, s in S.items()}, 'weights': W,
                        'encg_val_auc': float(np.load(os.path.join(a.encg, f'encg{a.encg_tag}_scores_seed{sd}.npz'))['best_val_auc'])}
    print(f'seed {sd}:', {k: (round(v['tp'], 4), v['off_host'], v['per_host']) for k, v in res['seeds'][sd]['models'].items()},
          {k: round(v.get('R1_auth', np.nan), 3) for k, v in W.items()}, flush=True)
json.dump(res, open(a.out, 'w'), indent=1, default=float)
print('wrote', a.out)
