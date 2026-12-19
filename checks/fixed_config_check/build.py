"""Build rule matrices: for every method, arrays [setting, rep, rule] of log error
for (a) every fixed configuration, (b) restricted-tuning rules, plus the tuned candidate.
Saves a pickle per method to results/chapter6/tuning/fixed_config_check/ (not in the
repository; re-created by this script)."""
# Independent check for Section "Choice of the tuning parameters" (16.12.2026): is there a fixed
# configuration, or a rule in n and the level, that is more accurate than the tuned candidate?
# Written and run by an independent instance of Claude (Fable 5.2) that was given only the candidate
# data and the question. Input: results/chapter6/tuning/cand_extract_for_check.csv.gz (all candidates of
# the main run, 48 settings). Run build.py, then analyse.py; output in results/chapter6/tuning/fixed_config_check/.
# The *_log.txt and *_res.csv files next to this script are the output of the original run.
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import pandas as pd, numpy as np, pickle, os, itertools, re

P = _os.path.join(_ROOT, 'results', 'chapter6', 'tuning', 'cand_extract_for_check.csv.gz')
OUT = _os.path.join(_ROOT, 'results', 'chapter6', 'tuning', 'fixed_config_check')
_os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
MET = ['rel_err_0.99', 'rel_err_0.999', 'rel_err_0.9999', 'RISE_0.9999']
CKPT = [0, 10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000]

d = pd.read_csv(P)
for m in MET:
    v = d[m].where(np.isfinite(d[m]) & (d[m] > 0))
    d['l_' + m] = np.log(v)
LM = ['l_' + m for m in MET]
# validation score: invalid -> NaN (never selectable)
vs = d.valid_score.where(np.isfinite(d.valid_score))
vs = vs.where(~((d.method == 'ERF') & (d.valid_score >= 1e6)))
d['vs'] = vs
settings = sorted(d.setting.unique())
reps = sorted(d.rep.unique())
sidx = {s: i for i, s in enumerate(settings)}
ridx = {r: i for i, r in enumerate(reps)}
d['si'] = d.setting.map(sidx)
d['ri'] = d.rep.map(ridx)
S, R = len(settings), len(reps)


def to_mat(rows):
    """rows: one row per (si, ri) -> array [S,R,4]"""
    a = np.full((S, R, len(MET)), np.nan)
    a[rows.si.values, rows.ri.values, :] = rows[LM].values
    return a


def pick(sub):
    """argmin of validation score within sub, per (setting, rep)"""
    sub = sub[sub.vs.notna()]
    idx = sub.groupby(['si', 'ri']).vs.idxmin()
    return to_mat(sub.loc[idx.values])


for meth in ['GBEX', 'ERF', 'EQRN']:
    g = d[d.method == meth].copy()
    names, kinds, mats = [], [], []
    tuned = to_mat(g[g.chosen == 1])
    # sanity: chosen == argmin valid score over all candidates?
    full = pick(g)
    agree = np.nanmean(np.isclose(full[:, :, 0], tuned[:, :, 0], equal_nan=True))
    print(meth, 'chosen == argmin(valid_score) in share of reps:', round(agree, 4),
          '| tuned missing:', np.isnan(tuned[:, :, 0]).sum())
    if meth == 'GBEX':
        g['dp'] = list(zip(g.depth_sigma.astype(int), g.depth_xi.astype(int)))
        dps = sorted(g.dp.unique())
        gc = g[g.B.isin(CKPT)].drop_duplicates(['si', 'ri', 'dp', 'B'])
        for dp in dps:
            for B in CKPT:
                names.append(f'FIX depth=({dp[0]},{dp[1]}) B={B}'); kinds.append('fixed')
                mats.append(to_mat(gc[(gc.dp == dp) & (gc.B == B)]))
        caps = [50, 100, 200, 300, 500, 1000]
        for dp in dps:  # tune B only, depths fixed
            sub = g[g.dp == dp]
            names.append(f'TUNE B | depth=({dp[0]},{dp[1]})'); kinds.append('restricted'); mats.append(pick(sub))
            for c in caps:
                names.append(f'TUNE B<={c} | depth=({dp[0]},{dp[1]})'); kinds.append('restricted')
                mats.append(pick(sub[sub.B <= c]))
        for ds in sorted(g.depth_sigma.unique()):
            names.append(f'TUNE B,depth_xi | depth_sigma={int(ds)}'); kinds.append('restricted')
            mats.append(pick(g[g.depth_sigma == ds]))
        for dx in sorted(g.depth_xi.unique()):
            names.append(f'TUNE B,depth_sigma | depth_xi={int(dx)}'); kinds.append('restricted')
            mats.append(pick(g[g.depth_xi == dx]))
        for c in caps:
            names.append(f'TUNE all, B<={c}'); kinds.append('restricted'); mats.append(pick(g[g.B <= c]))
        for B in CKPT:
            names.append(f'TUNE depths | B={B}'); kinds.append('restricted'); mats.append(pick(gc[gc.B == B]))
        for lo in [10, 25, 50, 100]:
            names.append(f'TUNE all, B>={lo}'); kinds.append('restricted'); mats.append(pick(g[g.B >= lo]))
    else:
        pars = ['kappa', 'lambda'] if meth == 'ERF' else ['net', 'l2', 'lr']
        cfgs = g[pars].drop_duplicates().sort_values(pars)
        for _, c in cfgs.iterrows():
            mask = np.ones(len(g), bool)
            for p in pars:
                mask &= (g[p] == c[p]).values
            names.append('FIX ' + ' '.join(f'{p}={c[p]}' for p in pars)); kinds.append('fixed')
            mats.append(to_mat(g[mask].drop_duplicates(['si', 'ri'])))
        # restricted tuning: fix any proper non-empty subset of parameters
        for k in range(1, len(pars)):
            for fixp in itertools.combinations(pars, k):
                for _, c in g[list(fixp)].drop_duplicates().sort_values(list(fixp)).iterrows():
                    mask = np.ones(len(g), bool)
                    for p in fixp:
                        mask &= (g[p] == c[p]).values
                    sub = g[mask]
                    if sub[pars].drop_duplicates().shape[0] < 2:
                        continue
                    free = [p for p in pars if p not in fixp]
                    names.append('TUNE ' + ','.join(free) + ' | ' + ' '.join(f'{p}={c[p]}' for p in fixp))
                    kinds.append('restricted'); mats.append(pick(sub))
        if meth == 'EQRN':
            small = g[g.net.isin(['5-3-3', '10-10-10', '20-10-10'])]
            names.append('TUNE all | small nets only'); kinds.append('restricted'); mats.append(pick(small))
            big = g[g.net.isin(['64-64-64', '128-128-128'])]
            names.append('TUNE all | big nets only'); kinds.append('restricted'); mats.append(pick(big))
    E = np.stack(mats, axis=2)  # [S,R,rule,metric]
    dflt = to_mat(g[g.is_default == 1].drop_duplicates(['si', 'ri']))
    pickle.dump(dict(E=E, tuned=tuned, default=dflt, names=names, kinds=kinds, settings=settings, MET=MET),
                open(f'{OUT}/{meth}.pkl', 'wb'))
    print(meth, E.shape, 'rules; fixed', kinds.count('fixed'), 'restricted', kinds.count('restricted'))
