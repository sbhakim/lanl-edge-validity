"""Alternative proxy labels for the rule weights (protocols/round3.txt, E1 and addendum A).
Rescores proxy pairs in the four held-out pre-attack windows with the saved seed models and
refits R1-R3 under each proxy: P0 sampled non-edges, P1 time-shifted real edges, P2
degree-matched non-edges. CPU only.

CUDA_VISIBLE_DEVICES="" python round3_proxies.py ROOT OUT_JSON [--threads 16] [--workers 8]
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_curve

ap = argparse.ArgumentParser()
ap.add_argument('root'); ap.add_argument('out')
ap.add_argument('--threads', type=int, default=16); ap.add_argument('--workers', type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)
assert not torch.cuda.is_available(), 'E1 must run on CPU: set CUDA_VISIBLE_DEVICES=""'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from data import LanlWindows, score_pairs
from main_model import Encoder, logits
from auth_model import AuthModel
from encg import SEAL, extract, to_batch
from mln import ExactMLN, KNOWGRAPH_RULES

R = os.path.join(a.root, 'results'); PREP = os.path.join(a.root, 'data', 'prep')
SEEDS, t0 = range(5), time.time()
HOSTS = ['C17693', 'C19932', 'C22409', 'C18025']
R13 = {'R1': [('main', False), ('ntlm', True)], 'R2': [('encg', False), ('main', True)], 'R3': [('encg', True), ('main', False)]}
out = {'protocol': 'protocols/round3.txt (E1, addendum A)', 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
log = lambda *m: print(f'[{time.time() - t0:7.0f}s]', *m, flush=True)
save = lambda: json.dump(out, open(a.out, 'w'), indent=1, default=float)

P = dict(np.load(os.path.join(R, 'pairs.npz')))
fit, te = P['split'] == 0, P['split'] == 1
HW = [int(w) for w in P['holdout_windows']]
D = LanlWindows(PREP, max_day=2)                      # covers every window up to the fit windows
assert all(w in D.bounds for w in HW) and max(HW) < D.evil_win
names = np.load(os.path.join(PREP, 'nodes.npy'), allow_pickle=True)
rng = np.random.default_rng(0)
ntlm_lo = lambda n, c: np.log((n + 0.5) / (c - n + 0.5))

# ---------------------------------------------------------------- proxy construction
c = D.c
pre = c['win'] < min(HW)
pk = (c['src'][pre].astype(np.int64) << 20) | c['dst'][pre].astype(np.int64)
order = np.argsort(c['win'][pre], kind='stable')
last = pd.DataFrame({'pk': pk[order], 'ntlm': c['ntlm'][pre][order], 'cnt': c['cnt'][pre][order]}).groupby('pk').last()
prior_pk, prior_ntlm, prior_cnt = last.index.values, last['ntlm'].values, last['cnt'].values
log(f'distinct pre-fit pairs: {len(prior_pk):,}')

V = {'P0': {}, 'P1': {}, 'P2': {}}     # per window: src, dst, y, ntlm, cnt (ntlm/cnt NaN where undefined)
for w in HW:
    e = D.window_edges(w)
    n = len(e['src'])
    obs_pk = (e['src'].astype(np.int64) << 20) | e['dst'].astype(np.int64)
    m0 = (P['win'] == w) & fit
    assert int((P['y'][m0] == 0).sum()) == n
    V['P0'][w] = dict(src=P['src'][m0], dst=P['dst'][m0], y=P['y'][m0].astype(int),
                      ntlm=np.full(m0.sum(), np.nan), cnt=np.full(m0.sum(), np.nan))
    # observed edges carry their own NTLM counts (same order as P0's observed part)
    ob = dict(zip(obs_pk.tolist(), zip(e['ntlm'].tolist(), e['cnt'].tolist())))
    p0k = (V['P0'][w]['src'].astype(np.int64) << 20) | V['P0'][w]['dst'].astype(np.int64)
    isobs = V['P0'][w]['y'] == 0
    V['P0'][w]['ntlm'][isobs] = [ob[k][0] for k in p0k[isobs]]
    V['P0'][w]['cnt'][isobs] = [ob[k][1] for k in p0k[isobs]]
    so, do_, no, co = e['src'], e['dst'], e['ntlm'].astype(float), e['cnt'].astype(float)
    # P1: time-shifted real edges
    cand = np.flatnonzero(~np.isin(prior_pk, obs_pk))
    pick = rng.choice(cand, size=n, replace=False)
    V['P1'][w] = dict(src=np.r_[so, (prior_pk[pick] >> 20)].astype(np.int64), dst=np.r_[do_, prior_pk[pick] & ((1 << 20) - 1)].astype(np.int64),
                      y=np.r_[np.zeros(n, int), np.ones(n, int)], ntlm=np.r_[no, prior_ntlm[pick]], cnt=np.r_[co, prior_cnt[pick]])
    # P2: degree-matched non-edges
    obs_set = set(obs_pk.tolist()); ps, pd_ = [], []
    while len(ps) < n:
        u = rng.choice(so, size=2 * n); v = rng.choice(do_, size=2 * n)
        for uu, vv in zip(u.tolist(), v.tolist()):
            if uu != vv and ((uu << 20) | vv) not in obs_set:
                ps.append(uu); pd_.append(vv)
                if len(ps) == n:
                    break
    V['P2'][w] = dict(src=np.r_[so, ps].astype(np.int64), dst=np.r_[do_, pd_].astype(np.int64), y=np.r_[np.zeros(n, int), np.ones(n, int)],
                      ntlm=np.r_[no, np.full(n, np.nan)], cnt=np.r_[co, np.full(n, np.nan)])
    log(f'window {w}: {n} observed edges; proxies built')

flat = {}
for v, d in V.items():
    flat[v] = {k: np.concatenate([d[w][k] for w in HW]) for k in ('src', 'dst', 'y', 'ntlm', 'cnt')}
    flat[v]['win'] = np.concatenate([np.full(len(d[w]['src']), w) for w in HW])
out['sizes'] = {v: int(len(f['y'])) for v, f in flat.items()}
out['P1_reused_pairs_in_other_fit_windows'] = None
save()

# ---------------------------------------------------------------- EncG subgraphs (seed independent: rng seeded by window)
subs = {}
for v in flat:
    req = {w: (V[v][w]['src'], V[v][w]['dst']) for w in HW}
    res = extract(D, HW, req, min(a.workers, len(HW)))
    subs[v] = [s for lst in res for s in lst]
    log(f'{v}: {len(subs[v]):,} subgraphs extracted')


def score_main_auth(sd, f):
    pairs = {'win': f['win'], 'src': f['src'], 'dst': f['dst']}
    mm = Encoder(D.n_nodes); mm.load_state_dict(torch.load(os.path.join(R, f'main_seed{sd}.pt'), map_location='cpu')); mm.eval()
    am = AuthModel(D.n_nodes); am.load_state_dict(torch.load(os.path.join(R, f'auth_seed{sd}.pt'), map_location='cpu')); am.eval()
    m = score_pairs(D, pairs, lambda ei, h: mm.gru(mm.snapshot(ei), h), logits, 'cpu')
    au = score_pairs(D, pairs, lambda ei, h: am.enc.gru(am.enc.snapshot(ei), h), am.edge_logit, 'cpu')
    return m.astype(np.float64), au.astype(np.float64)


def score_encg(sd, items):
    model = SEAL(); model.load_state_dict(torch.load(os.path.join(R, f'encg_seed{sd}.pt'), map_location='cpu')); model.eval()
    with torch.no_grad():
        return np.concatenate([model(to_batch(items[i:i + 4096])).numpy() for i in range(0, len(items), 4096)]).astype(np.float64)


# test-set evidence (same as round3.py)
src_t, win_t, y_t = P['src'][te], P['win'][te], P['y'][te].astype(int)
src_n = names[src_t]; keep = src_n != 'C17693'
parts = []
for f_ in sorted(os.listdir(PREP)):
    if f_.startswith('day_'):
        z = np.load(os.path.join(PREP, f_)); parts.append(pd.DataFrame({k: z[k] for k in ['win', 'src', 'dst', 'cnt', 'ntlm']}))
E = pd.concat(parts, ignore_index=True); del parts
df = pd.DataFrame({'win': win_t, 'src': src_t, 'dst': P['dst'][te]}).merge(E, on=['win', 'src', 'dst'], how='left'); del E
assert df['cnt'].notna().all()
ntlm_te = ntlm_lo(df['ntlm'].values.astype(float), df['cnt'].values.astype(float))


def evaluate(s):
    fp, tp, _ = roc_curve(y_t, s); thr = np.quantile(s[y_t == 0], 0.995); hit = (s > thr) & (y_t == 1)
    return {'tp_interp': float(np.interp(0.005, fp, tp)), 'strict_tpr': float(hit.sum() / 525),
            'off_host_hits': int((hit & keep).sum()), 'hosts_k': {h: int((hit & (src_n == h)).sum()) for h in HOSTS}}


res = {}
for sd in SEEDS:
    ld = lambda n: np.load(os.path.join(R, f'{n}_scores_seed{sd}.npz'))['logit'].astype(np.float64)
    sv = {'main': ld('main'), 'auth': ld('auth'), 'encg': ld('encg')}
    ev_te = {'main': -sv['main'][te], 'auth': sv['auth'][te], 'encg': -sv['encg'][te], 'ntlm': ntlm_te}
    sres = {}
    for v, f in flat.items():
        m_l, a_l = score_main_auth(sd, f); e_l = score_encg(sd, subs[v])
        if v == 'P0':   # sanity: CPU rescoring reproduces the saved fit-pair logits
            i0 = np.flatnonzero(fit)
            ok = {'main_maxdiff': float(np.abs(m_l - sv['main'][i0]).max()), 'auth_maxdiff': float(np.abs(a_l - sv['auth'][i0]).max()),
                  'encg_corr': float(np.corrcoef(e_l, sv['encg'][i0])[0, 1]), 'encg_maxdiff': float(np.abs(e_l - sv['encg'][i0]).max())}
            out.setdefault('sanity', {})[sd] = ok
            if not (ok['main_maxdiff'] < 1e-3 and ok['auth_maxdiff'] < 1e-3 and ok['encg_corr'] > 0.999):
                save(); log('SANITY FAILED', ok); sys.exit(2)
            log(f'seed {sd} sanity ok', {k: round(x, 6) for k, x in ok.items()})
        ev = {'main': -m_l, 'auth': a_l, 'encg': -e_l}
        yf = torch.tensor(f['y'])
        pa = 1 / (1 + np.exp(-a_l))
        d_learn = float(pa[f['y'] == 1].mean() - pa[f['y'] == 0].mean())
        # learned auth fit (KnowGraph rules)
        pr = ['main', 'auth', 'encg']
        m = ExactMLN(pr, KNOWGRAPH_RULES, 'main')
        prm = m.fit(torch.tensor(np.stack([ev[p] for p in pr], 1), dtype=torch.float32), yf)
        with torch.no_grad():
            s = m(torch.tensor(np.stack([ev_te[p] for p in pr], 1), dtype=torch.float32)).numpy().astype(np.float64)
        sres[f'{v} learned auth'] = {'R1': prm['R1_auth'], 'scale_auth': prm['scale_auth'], 'params': prm,
                                     'delta_learned_prob (original, superseded)': d_learn} | evaluate(s)
        # observed NTLM fit, only where defined for proxies (P1)
        if v == 'P1':
            share = f['ntlm'] / f['cnt']
            d_obs = float(share[f['y'] == 1].mean() - share[f['y'] == 0].mean())
            evo = {'main': -m_l, 'ntlm': ntlm_lo(f['ntlm'], f['cnt']), 'encg': -e_l}
            pr2 = ['main', 'ntlm', 'encg']
            m2 = ExactMLN(pr2, R13, 'main')
            prm2 = m2.fit(torch.tensor(np.stack([evo[p] for p in pr2], 1), dtype=torch.float32), yf)
            with torch.no_grad():
                s2 = m2(torch.tensor(np.stack([ev_te[p] for p in pr2], 1), dtype=torch.float32)).numpy().astype(np.float64)
            sres['P1 observed NTLM'] = {'R1': prm2['R1'], 'params': prm2, 'delta_obs_share': d_obs,
                                        'proxy_majority_ntlm': float((share[f['y'] == 1] > 0.5).mean()),
                                        'observed_majority_ntlm': float((share[f['y'] == 0] > 0.5).mean())} | evaluate(s2)
        log(f'seed {sd} {v}: R1 learned {prm["R1_auth"]:+.3f} (a_auth {prm["scale_auth"]:+.3f})'
            + (f' | R1 observed {sres["P1 observed NTLM"]["R1"]:+.3f}, d_obs {sres["P1 observed NTLM"]["delta_obs_share"]:+.4f}' if v == 'P1' else ''))
    res[sd] = sres; out['E1'] = res; save()

# hypotheses (addendum A)
hp = {}
for v in ('P0', 'P1', 'P2'):
    r1 = [res[sd][f'{v} learned auth']['R1'] for sd in SEEDS]
    hp[v] = {'R1_per_seed': r1, 'neg_in_4of5': sum(x < 0 for x in r1) >= 4, 'pos_in_4of5': sum(x > 0 for x in r1) >= 4}
hpred = 'supported' if all(h['neg_in_4of5'] for h in hp.values()) else (
    'refuted for ' + ','.join(v for v, h in hp.items() if h['pos_in_4of5']) if any(h['pos_in_4of5'] for h in hp.values()) else 'mixed')
obs = [(res[sd]['P1 observed NTLM']['R1'], res[sd]['P1 observed NTLM']['delta_obs_share']) for sd in SEEDS]
valid = [(r, d) for r, d in obs if abs(d) >= 0.005]
match = sum(np.sign(r) == np.sign(d) for r, d in valid)
hprox = ('not applicable (|delta| < 0.005)' if len(valid) < 4 else 'supported' if match >= 4 else 'refuted')
out['hypotheses'] = {'H-pred': {'verdict': hpred, 'per_proxy': hp},
                     'H-proxy': {'verdict': hprox, 'R1_and_delta_obs': obs, 'n_valid': len(valid), 'n_match': int(match)}}
out['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); save()
log('H-pred:', hpred, '| H-proxy:', hprox); log('done')
