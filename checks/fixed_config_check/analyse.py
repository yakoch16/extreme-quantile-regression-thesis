"""Fixed configuration / simple rule vs. tuned candidate. Hindsight and leave-one-family-out."""
# Independent check for Section "Choice of the tuning parameters" (16.12.2026): is there a fixed
# configuration, or a rule in n and the level, that is more accurate than the tuned candidate?
# Written and run by an independent instance of Claude (Fable 5.2) that was given only the candidate
# data and the question. Input: results/chapter6/tuning/cand_extract_for_check.csv.gz (all candidates of
# the main run, 48 settings). Run build.py, then analyse.py; output in results/chapter6/tuning/fixed_config_check/.
# The *_log.txt and *_res.csv files next to this script are the output of the original run.
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np, pandas as pd, pickle, re, sys
from scipy import stats

OUT = _os.path.join(_ROOT, 'results', 'chapter6', 'tuning', 'fixed_config_check')
_os.makedirs(OUT, exist_ok=True)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60); pd.set_option('display.max_rows', 500)


def n_of(s): return int(re.search(r'_n(\d+)$', s).group(1))
def ngrp(s):
    n = n_of(s); return 'n<=1000' if n <= 1000 else ('n=2000' if n == 2000 else 'n>=5000')
def family(s):
    b = re.sub(r'_n\d+$', '', s)
    if b.startswith('ncurve_'): b = b[7:]
    if b.startswith('E3') or b == 'pe3': return 'E3'
    if b in ('E2', 'pe2'): return 'E2'
    for p in ('shape', 'dim', 'step', 'tail', 'gn'):
        if b.startswith(p): return p if p != 'dim' else 'base'
    return b
def coarse(s):
    f = family(s)
    return 'E' if f[0] == 'E' else ('L' if f[0] == 'L' else 'other')


def summ(m, t, n, settings):
    """m,t,n: per-setting mean log ratio, t-stat, n reps"""
    crit = stats.t.ppf(0.975, np.maximum(n - 1, 1))
    ok = np.isfinite(m)
    w = np.nanargmax(m)
    return dict(med_ratio=np.exp(np.nanmedian(m)), mean_ratio=np.exp(np.nanmean(m)),
                better=int(np.sum((t < -crit) & ok)), worse=int(np.sum((t > crit) & ok)),
                worst=f'{settings[w]} x{np.exp(m[w]):.2f}')


def run(meth, minshare=0.95, verbose=True):
    o = pickle.load(open(f'{OUT}/{meth}.pkl', 'rb'))
    E, T, names, kinds, settings, MET = o['E'], o['tuned'], o['names'], np.array(o['kinds']), o['settings'], o['MET']
    S = len(settings)
    D = E - T[:, :, None, :]                       # [S,R,rule,metric] log(err rule / err tuned)
    n = np.sum(np.isfinite(D), axis=1)             # [S,rule,metric]
    M = np.nanmean(D, axis=1)
    SD = np.nanstd(D, axis=1, ddof=1)
    Tt = M / (SD / np.sqrt(n))
    Tt[SD == 0] = 0
    share = np.isfinite(E[:, :, :, 0]).mean(axis=1).min(axis=0)    # worst-setting availability per rule
    elig = share >= minshare
    fam = np.array([family(s) for s in settings]); co = np.array([coarse(s) for s in settings])
    ng = np.array([ngrp(s) for s in settings]); nn = np.array([n_of(s) for s in settings])
    isF = (kinds == 'fixed') & elig
    isR = (kinds == 'restricted') & elig
    pools = {'fixed': isF, 'restricted': isR}
    print(f'\n################ {meth}: {isF.sum()} eligible fixed configs (of {(kinds=="fixed").sum()}), {isR.sum()} restricted rules')
    # default
    Dd = o['default'] - T
    rows = []
    for k, met in enumerate(MET):
        m = np.nanmean(Dd[:, :, k], 1); sd = np.nanstd(Dd[:, :, k], 1, ddof=1); nd = np.isfinite(Dd[:, :, k]).sum(1)
        rows.append(dict(metric=met, rule='reference default', **summ(m, m / (sd / np.sqrt(nd)), nd, settings)))
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    def select(train, pool, k, groups=None):
        """return rule index per setting: best mean log ratio on training settings (within group if groups given)"""
        idx = np.where(pool)[0]
        out = {}
        if groups is None:
            crit = M[train][:, idx, :][:, :, k].mean(axis=(0, 2)) if isinstance(k, list) else M[train][:, idx, k].mean(0)
            return idx[np.nanargmin(crit)]
        for gname in np.unique(groups):
            tr = train & (groups == gname)
            if tr.sum() == 0: tr = train
            crit = M[tr][:, idx, :][:, :, k].mean(axis=(0, 2)) if isinstance(k, list) else M[tr][:, idx, k].mean(0)
            out[gname] = idx[np.nanargmin(crit)]
        return out

    res = []; picks = []
    allS = np.ones(S, bool)
    for pname, pool in pools.items():
        for k, met in enumerate(MET):
            for selname, ksel in (('per-level', k), ('pooled3', [0, 1, 2])):
                if selname == 'pooled3' and k == 3: continue
                for gname, groups in (('global', None), ('by n-group', ng), ('by n (exact)', nn.astype(str))):
                    # hindsight
                    sel = select(allS, pool, ksel, groups)
                    ch = np.full(S, sel) if groups is None else np.array([sel[g] for g in groups])
                    m = M[np.arange(S), ch, k]; t = Tt[np.arange(S), ch, k]; nr = n[np.arange(S), ch, k]
                    res.append(dict(pool=pname, metric=met, select=selname, rule=gname, eval='hindsight', **summ(m, t, nr, settings)))
                    if groups is None: picks.append((pname, met, selname, gname, names[sel]))
                    else: picks.append((pname, met, selname, gname, '; '.join(f'{g}: {names[v]}' for g, v in sel.items())))
                    if gname == 'by n (exact)': continue
                    # honest: leave one family out / leave coarse block out
                    for ename, part in (('LOFO', fam), ('LO-coarse(3)', co)):
                        ch = np.zeros(S, int)
                        for f in np.unique(part):
                            te = part == f
                            sel = select(~te, pool, ksel, groups)
                            ch[te] = sel if groups is None else np.array([sel[g] for g in groups[te]])
                        m = M[np.arange(S), ch, k]; t = Tt[np.arange(S), ch, k]; nr = n[np.arange(S), ch, k]
                        r = dict(pool=pname, metric=met, select=selname, rule=gname, eval=ename, **summ(m, t, nr, settings))
                        # family-level test of mean log ratio
                        fm = pd.Series(m).groupby(fam).mean()
                        r['fam_p'] = stats.ttest_1samp(fm, 0).pvalue; r['fam_mean_ratio'] = np.exp(fm.mean())
                        r['n_distinct'] = len(set(ch))
                        res.append(r)
    res = pd.DataFrame(res)
    print(res.round(3).to_string(index=False))
    if verbose:
        print('\n-- hindsight picks')
        for p in picks: print('  ', p)
        # top fixed / restricted rules overall per metric (hindsight, mean log ratio over settings)
        for k, met in enumerate(MET):
            tab = []
            for j in np.where(isF | isR)[0]:
                tab.append(dict(rule=names[j], **summ(M[:, j, k], Tt[:, j, k], n[:, j, k], settings)))
            tab = pd.DataFrame(tab).sort_values('mean_ratio')
            print(f'\n-- {meth} {met}: top rules by mean ratio (hindsight)')
            print(tab.head(8).round(3).to_string(index=False))
        # oracle per-setting best fixed (upper bound of what any setting-dependent rule could do)
        for k, met in enumerate(MET):
            idx = np.where(isF)[0]; b = M[:, idx, k].min(1)
            print(f'oracle per-setting best fixed, {met}: median ratio {np.exp(np.median(b)):.3f}')
    return dict(M=M, Tt=Tt, n=n, names=names, kinds=kinds, elig=elig, settings=settings, res=res, share=share)


if __name__ == '__main__':
    for meth in sys.argv[1:] or ['GBEX', 'ERF', 'EQRN']:
        run(meth)
