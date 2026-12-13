"""NTLM-only graph, as built by Euler's public loader, derived from the prepared data without
re-reading the raw logs. Keeps the (window, src, dst) units with at least one NTLM event and sets
cnt to their NTLM event count. First-access counts come from all authentication types and are
capped at the NTLM count.

python prep_ntlm.py data/prep data/prep_ntlm
"""
import glob, json, os, shutil, sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
names = np.load(os.path.join(src, 'nodes.npy'), allow_pickle=True)
isC = np.array([str(n).startswith('C') for n in names])
tot = mal = cc = cc_mal = 0
for f in sorted(glob.glob(os.path.join(src, 'day_*.npz'))):
    z = dict(np.load(f))
    k = z['ntlm'] > 0
    z = {c: v[k] for c, v in z.items()}
    z['cnt'] = z['ntlm'].copy()
    z['nov_dst'] = np.minimum(z['nov_dst'], z['ntlm']); z['nov_src'] = np.minimum(z['nov_src'], z['ntlm'])
    np.savez_compressed(os.path.join(dst, os.path.basename(f)), **z)
    c = (z['src'] != z['dst']) & isC[z['src']] & isC[z['dst']]
    tot += len(z['src']); mal += int(z['label'].sum()); cc += int(c.sum()); cc_mal += int(z['label'][c].sum())
shutil.copy(os.path.join(src, 'nodes.npy'), dst)
meta = json.load(open(os.path.join(src, 'meta.json')))
meta.update(edges=tot, malicious_edges=mal, cc_edges=cc, cc_malicious=cc_mal, derived_from=src, ntlm_only=True)
json.dump(meta, open(os.path.join(dst, 'meta.json'), 'w'), indent=1)
print(json.dumps(meta))
