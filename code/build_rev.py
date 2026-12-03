"""Tables and macros for the revision experiments (reviewer requests), generated from the per-seed run files.
Usage: python -I build_rev.py RUNS_DIR OUT_DIR   (writes OUT_DIR/rev_numbers.tex and OUT_DIR/tables/rev_*.tex)
Statistics follow the main article: per-user values are averaged over seeds, a two-sided paired t-test is the
primary test, Holm correction is applied within each stated family, intervals are 95% paired bootstrap intervals
(2,000 resamples of users), and d_z is the mean paired difference divided by its standard deviation.
"""
import json, glob, os, sys
import numpy as np
from scipy.stats import ttest_rel

RUNS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(f'{OUT}/tables', exist_ok=True)
seeds = sorted(int(os.path.basename(d)[4:]) for d in glob.glob(f'{RUNS}/seed*')
               if os.path.isdir(d) and os.path.exists(f'{d}/results_rev_orig.json'))
assert len(seeds) == 5, seeds
RO = {s: json.load(open(f'{RUNS}/seed{s}/results_rev_orig.json')) for s in seeds}
RI = {s: json.load(open(f'{RUNS}/seed{s}/results_rev_indep.json')) for s in seeds if os.path.exists(f'{RUNS}/seed{s}/results_rev_indep.json')}
R0 = {s: json.load(open(f'{RUNS}/seed{s}/results.json')) for s in seeds}
RL = {s: json.load(open(f'{RUNS}/seed{s}/results_lgcn.json')) for s in seeds}
PO = {s: dict(np.load(f'{RUNS}/seed{s}/per_user_rev_orig.npz')) for s in seeds}
P0 = {s: dict(np.load(f'{RUNS}/seed{s}/per_user.npz')) for s in seeds}
PL = {s: dict(np.load(f'{RUNS}/seed{s}/per_user_lgcn.npz')) for s in seeds}
mac = {}
def put(k, v):
    v = str(v); mac[k] = '\\ensuremath{-}' + v[1:] if v.startswith('-') else v
def num(x, f='.4f'):
    v = format(x, f); return '\\ensuremath{-}' + v[1:] if v.startswith('-') else v
def fmtp(p):
    if p < 1e-300: return '$<10^{-300}$'
    if p < 1e-3:
        e = int(np.floor(np.log10(p))); return f'${p/10**e:.2f}\\times10^{{{e}}}$'
    return f'{p:.3f}'
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj

def per(src, key):           # per-user array averaged over seeds
    return np.mean([src[s][key] for s in seeds], 0)
def seedmeans(src, key):     # mean of each seed (for mean and s.d. over seeds)
    return np.array([src[s][key].mean() for s in seeds])
def single_mean(reg):        # identical-config single model: per user, mean over the five models, then over seeds
    return np.mean([np.mean([PO[s][f'Identical-config BPR, model {j}|{reg}_ndcg10'] for j in range(1, 6)], 0) for s in seeds], 0)
def contrast(a, b, seed_a=None, seed_b=None):
    d = a - b; t = ttest_rel(a, b)
    rng = np.random.RandomState(1); bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)])
    sd = d.std(ddof=1)
    out = {'d': d.mean(), 'lo': np.percentile(bs, 2.5), 'hi': np.percentile(bs, 97.5), 'p': t.pvalue,
           'dz': d.mean() / sd if sd > 0 else 0.0, 'pos': int((d > 0).sum()), 'neg': int((d < 0).sum()), 'zero': int((d == 0).sum())}
    if seed_a is not None:
        out['seeds'] = int(np.sum(np.sign(seed_a - seed_b) == np.sign(out['d'])))
    return out
def cells(c, adj):
    return f"${c['d']:+.4f}$ & $[{c['lo']:+.4f}, {c['hi']:+.4f}]$ & {fmtp(c['p'])} & {fmtp(adj)} & ${c['dz']:+.3f}$"
def ms(vals):
    return f"{num(np.mean(vals))}\\,{{\\scriptsize$\\pm${np.std(vals, ddof=1):.4f}}}"

M = 'MERIDIAN-KGR'
# ---------------------------------------------------------------- 1. sources of the ensemble gain
rows = []
def add_row(label, sv, fv):
    rows.append(f"{label} & {ms(sv)} & {ms(fv)} \\\\\n")
single_s = [np.mean([PO[s][f'Identical-config BPR, model {j}|s_ndcg10'].mean() for j in range(1, 6)]) for s in seeds]
single_f = [np.mean([PO[s][f'Identical-config BPR, model {j}|f_ndcg10'].mean() for j in range(1, 6)]) for s in seeds]
add_row('BPR-MF, single model (baseline configuration)', single_s, single_f)
add_row('BPR-MF, ensemble of five seeds (baseline configuration)', seedmeans(PO, 'Identical-config BPR ensemble, equal weights|s_ndcg10'), seedmeans(PO, 'Identical-config BPR ensemble, equal weights|f_ndcg10'))
add_row('Raw-base ensemble (five member configurations)', seedmeans(PO, 'Raw-base ensemble, equal weights|s_ndcg10'), seedmeans(PO, 'Raw-base ensemble, equal weights|f_ndcg10'))
add_row('MERIDIAN-KGR', seedmeans(PO, f'{M}|s_ndcg10'), seedmeans(PO, f'{M}|f_ndcg10'))
open(f'{OUT}/tables/rev_sources.tex', 'w').write(''.join(rows))
put('SameSingleS', num(np.mean(single_s))); put('SameSingleF', num(np.mean(single_f)))
put('SameEnsS', num(seedmeans(PO, 'Identical-config BPR ensemble, equal weights|s_ndcg10').mean()))
put('SameEnsF', num(seedmeans(PO, 'Identical-config BPR ensemble, equal weights|f_ndcg10').mean()))

CONTR = [  # (label, a, b) per regime; family: all contrasts of this table within a regime
    ('Five-seed ensemble $-$ single model (baseline configuration)',
     lambda r: per(PO, f'Identical-config BPR ensemble, equal weights|{r}_ndcg10'), lambda r: single_mean(r)),
    ('Raw-base ensemble $-$ five-seed ensemble',
     lambda r: per(PO, f'Raw-base ensemble, equal weights|{r}_ndcg10'), lambda r: per(PO, f'Identical-config BPR ensemble, equal weights|{r}_ndcg10')),
    ('MERIDIAN-KGR $-$ five-seed ensemble',
     lambda r: per(PO, f'{M}|{r}_ndcg10'), lambda r: per(PO, f'Identical-config BPR ensemble, equal weights|{r}_ndcg10')),
    ('MERIDIAN-KGR $-$ raw-base ensemble',
     lambda r: per(PO, f'{M}|{r}_ndcg10'), lambda r: per(PO, f'Raw-base ensemble, equal weights|{r}_ndcg10')),
    ('MERIDIAN-KGR $-$ raw-base ensemble, both score-normalised',
     lambda r: per(PO, f'{M}, score-normalised|{r}_ndcg10'), lambda r: per(PO, f'Raw-base ensemble, score-normalised|{r}_ndcg10')),
    ('MERIDIAN-KGR, score-normalised $-$ MERIDIAN-KGR',
     lambda r: per(PO, f'{M}, score-normalised|{r}_ndcg10'), lambda r: per(PO, f'{M}|{r}_ndcg10')),
]
for reg, lab in (('s', 'sampled'), ('f', 'full')):
    cs = [contrast(a(reg), b(reg)) for _, a, b in CONTR]; adj = holm([c['p'] for c in cs])
    with open(f'{OUT}/tables/rev_contrast_{lab}.tex', 'w') as f:
        for (label, _, _), c, a_ in zip(CONTR, cs, adj):
            f.write(f"{label} & {cells(c, a_)} \\\\\n")
    keys = ['SeedEns', 'RawVsSame', 'MerVsSame', 'MerVsRaw', 'ZMerVsZRaw', 'ZMerVsMer']
    R_ = 'S' if reg == 's' else 'F'
    for k, c, a_ in zip(keys, cs, adj):
        put(f'D{R_}{k}', f"{c['d']:+.4f}"); put(f'P{R_}{k}', '\\ensuremath{' + fmtp(a_).replace('$', '') + '}')
        put(f'L{R_}{k}', f"{c['lo']:+.4f}"); put(f'H{R_}{k}', f"{c['hi']:+.4f}")
put('ZMerS', num(seedmeans(PO, f'{M}, score-normalised|s_ndcg10').mean())); put('ZRawS', num(seedmeans(PO, 'Raw-base ensemble, score-normalised|s_ndcg10').mean()))
put('ZMerF', num(seedmeans(PO, f'{M}, score-normalised|f_ndcg10').mean())); put('ZRawF', num(seedmeans(PO, 'Raw-base ensemble, score-normalised|f_ndcg10').mean()))

# ---------------------------------------------------------------- 2. post-processing contrasts (retuned and fixed weights)
LAB = {'SME': 'SME', 'IAN': 'RAR', 'TPDC': 'TPDC', 'CE': 'CE'}
for reg, lab in (('s', 'sampled'), ('f', 'full')):
    with open(f'{OUT}/tables/rev_swap_{lab}.tex', 'w') as f:
        for kind, klab in (('retuned', 'Weights and $T$ reselected'), ('fixed', 'Weights and $T$ of the full model')):
            cs = [contrast(per(PO, f'{M}|{reg}_ndcg10'), per(PO, f'swap_{kind}_{n}|{reg}_ndcg10'),
                           seedmeans(PO, f'{M}|{reg}_ndcg10'), seedmeans(PO, f'swap_{kind}_{n}|{reg}_ndcg10')) for n in LAB]
            adj = holm([c['p'] for c in cs])
            f.write(f"\\multicolumn{{7}}{{l}}{{\\textit{{{klab}}}}} \\\\\n")
            for n, c, a_ in zip(LAB, cs, adj):
                f.write(f"{LAB[n]} & {cells(c, a_)} & {c['seeds']}/{len(seeds)} \\\\\n")
                R_ = 'S' if reg == 's' else 'F'; K = 'R' if kind == 'retuned' else 'X'
                put(f'Sw{R_}{K}{LAB[n]}', f"{c['d']:+.4f}"); put(f'SwP{R_}{K}{LAB[n]}', '\\ensuremath{' + fmtp(a_).replace('$', '') + '}')
                put(f'SwL{R_}{K}{LAB[n]}', f"{c['lo']:+.4f}"); put(f'SwH{R_}{K}{LAB[n]}', f"{c['hi']:+.4f}"); put(f'SwN{R_}{K}{LAB[n]}', c['seeds'])
            if kind == 'retuned': f.write('\\midrule\n')

# ---------------------------------------------------------------- 3. score scales before and after post-processing
with open(f'{OUT}/tables/rev_scale.tex', 'w') as f:
    for n, labn in (('SME', 'SME'), ('RKD', 'BPR-MF$_2$'), ('IAN', 'RAR'), ('TPDC', 'TPDC'), ('CE', 'CE')):
        g = lambda part, key: np.mean([RO[s]['score_stats'][n][part][key] for s in seeds])
        w = np.mean([RO[s]['score_stats'][n]['weight'] for s in seeds])
        f.write(f"{labn} & {g('raw','score_sd_within_user'):.3f} & {g('processed','score_sd_within_user'):.3f} & "
                f"{g('raw','user_norm'):.3f} & {g('processed','user_norm'):.3f} & {g('raw','item_norm'):.3f} & {g('processed','item_norm'):.3f} & {w:.3f} \\\\\n")
        for part in ('raw', 'processed'):
            put(f"Sd{labn.replace('$_2$','Two').replace('-','')}{'Raw' if part=='raw' else 'Pro'}", f"{g(part,'score_sd_within_user'):.2f}")

# ---------------------------------------------------------------- 4. TPDC variants
TV = [('No adjustment (raw base)', 'TPDC-raw', 'swap_retuned_TPDC'),
      ('Period-to-period drift (TPDC, Eq.~\\eqref{eq:tpdc})', 'TPDC', M),
      ('Recent-period centroid added', 'TPDC, recent centroid', 'ensemble with TPDC, recent centroid'),
      ('Recent-period centroid minus whole-history centroid', 'TPDC, recent minus overall centroid', 'ensemble with TPDC, recent minus overall centroid')]
with open(f'{OUT}/tables/rev_tpdc.tex', 'w') as f:
    for lab, solo, ens in TV:
        f.write(f"{lab} & {ms(seedmeans(PO, f'{solo}|s_ndcg10'))} & {ms(seedmeans(PO, f'{solo}|f_ndcg10'))} & "
                f"{ms(seedmeans(PO, f'{ens}|s_ndcg10'))} & {ms(seedmeans(PO, f'{ens}|f_ndcg10'))} \\\\\n")
tcs = []
for reg in ('s', 'f'):
    for alt in ('ensemble with TPDC, recent centroid', 'ensemble with TPDC, recent minus overall centroid'):
        tcs.append(contrast(per(PO, f'{M}|{reg}_ndcg10'), per(PO, f'{alt}|{reg}_ndcg10')))
adj = holm([c['p'] for c in tcs])   # family: the four TPDC-control contrasts
for (k, c), a_ in zip(zip(['SRec', 'SRecDiff', 'FRec', 'FRecDiff'], tcs), adj):
    put(f'Tc{k}', f"{c['d']:+.4f}"); put(f'TcP{k}', '\\ensuremath{' + fmtp(a_).replace('$', '') + '}')
put('TpdcSoloS', num(seedmeans(PO, 'TPDC|s_ndcg10').mean())); put('TpdcRecSoloS', num(seedmeans(PO, 'TPDC, recent centroid|s_ndcg10').mean()))
put('TpdcRecDiffEnsS', num(seedmeans(PO, 'ensemble with TPDC, recent minus overall centroid|s_ndcg10').mean()))
put('TpdcRecEnsS', num(seedmeans(PO, 'ensemble with TPDC, recent centroid|s_ndcg10').mean()))
for reg, R_ in (('s', 'S'), ('f', 'F')):   # share of the TPDC ensemble gain over its raw base recovered by the recent-minus-overall control
    full_ = seedmeans(PO, f'{M}|{reg}_ndcg10').mean(); raw_ = seedmeans(PO, f'swap_retuned_TPDC|{reg}_ndcg10').mean()
    alt_ = seedmeans(PO, f'ensemble with TPDC, recent minus overall centroid|{reg}_ndcg10').mean()
    put(f'TcRecover{R_}', f'{100 * (alt_ - raw_) / (full_ - raw_):.0f}')
put('TpdcElig', RO[seeds[0]]['tpdc']['eligible_users']); w = RO[seeds[0]]['tpdc']['transition_weights']
put('TpdcWa', f'{w[0]:.4f}'); put('TpdcWb', f'{w[1]:.4f}')

# ---------------------------------------------------------------- 5. negative sampling: frequency and filtered retraining
cnt = {k: [] for k in ('uni', 'cand', 'hard')}
for s in seeds:
    for tag, c in RO[s]['neg_counts'].items():
        if tag.startswith('orig:') or tag.startswith('same:'):
            cnt['uni'].append(c['uni_pos'] / c['uni']); cnt['cand'].append(c['cand_pos'] / c['cand']); cnt['hard'].append(c['hard_pos'] / c['hard'])
for k in cnt:
    put(f'NegPos{k.capitalize()}', f"{100 * np.mean(cnt[k]):.1f}")
    put(f'NegPos{k.capitalize()}Lo', f"{100 * np.min(cnt[k]):.1f}"); put(f'NegPos{k.capitalize()}Hi', f"{100 * np.max(cnt[k]):.1f}")
with open(f'{OUT}/tables/rev_negcount.tex', 'w') as f:
    for tagp, lab in (('orig:SME', 'SME'), ('orig:RKD', 'BPR-MF$_2$'), ('orig:IAN', 'RAR'), ('orig:TPDC', 'TPDC'), ('orig:CE', 'CE'),
                      ('orig:BPR-MF', 'BPR-MF baseline'), ('same:', 'Five-seed ensemble members')):
        vals = {k: [] for k in ('uni', 'cand', 'hard')}
        for s_ in seeds:
            for tag, c in RO[s_]['neg_counts'].items():
                if tag == tagp or (tagp == 'same:' and tag.startswith('same:')):
                    vals['uni'].append(100 * c['uni_pos'] / c['uni']); vals['cand'].append(100 * c['cand_pos'] / c['cand']); vals['hard'].append(100 * c['hard_pos'] / c['hard'])
        rho = '0.4' if lab == 'CE' else '0.3'
        f.write(f"{lab} & {rho} & " + ' & '.join(f"{np.mean(vals[k]):.2f}\\,{{\\scriptsize$\\pm${np.std(vals[k], ddof=1):.2f}}}" for k in ('uni', 'cand', 'hard')) + ' \\\\\n')
put('NegPosCandNine', f"{100 * (1 - (1 - np.mean(cnt['cand'])) ** 10):.1f}")
FR = [('BPR-MF', 'BPR-MF', 'BPR-MF, filtered negatives'),
      ('Raw-base ensemble, equal weights', 'Raw-base ensemble, equal weights', 'Raw-base ensemble, equal weights, filtered negatives'),
      ('MERIDIAN-KGR', M, f'{M}, filtered negatives')]
with open(f'{OUT}/tables/rev_neg.tex', 'w') as f:
    for lab, a, b in FR:
        f.write(f"{lab} & {ms(seedmeans(PO, f'{a}|s_ndcg10'))} & {ms(seedmeans(PO, f'{b}|s_ndcg10'))} & "
                f"{ms(seedmeans(PO, f'{a}|f_ndcg10'))} & {ms(seedmeans(PO, f'{b}|f_ndcg10'))} \\\\\n")
    for lab, src, key in (('LightGCN', PL, 'LightGCN'), ('EASE', P0, 'EASE')):
        f.write(f"{lab} & \\multicolumn{{2}}{{c}}{{{ms(seedmeans(src, f'{key}|s_ndcg10'))}}} & "
                f"\\multicolumn{{2}}{{c}}{{{ms(seedmeans(src, f'{key}|f_ndcg10'))}}} \\\\\n")
for lab, key in (('Bpr', 'BPR-MF, filtered negatives'), ('Raw', 'Raw-base ensemble, equal weights, filtered negatives'), ('Mer', f'{M}, filtered negatives')):
    put(f'Filt{lab}S', num(seedmeans(PO, f'{key}|s_ndcg10').mean())); put(f'Filt{lab}F', num(seedmeans(PO, f'{key}|f_ndcg10').mean()))
# filtered family: filtered MERIDIAN vs filtered raw base, vs LightGCN, vs EASE; filtered vs inherited for BPR-MF, raw base, MERIDIAN
FC = [('FiltMerVsRaw', lambda r: per(PO, f'{M}, filtered negatives|{r}_ndcg10'), lambda r: per(PO, f'Raw-base ensemble, equal weights, filtered negatives|{r}_ndcg10')),
      ('FiltMerVsLgcn', lambda r: per(PO, f'{M}, filtered negatives|{r}_ndcg10'), lambda r: per(PL, f'LightGCN|{r}_ndcg10')),
      ('FiltMerVsEase', lambda r: per(PO, f'{M}, filtered negatives|{r}_ndcg10'), lambda r: per(P0, f'EASE|{r}_ndcg10')),
      ('FiltGainBpr', lambda r: per(PO, f'BPR-MF, filtered negatives|{r}_ndcg10'), lambda r: per(PO, f'BPR-MF|{r}_ndcg10')),
      ('FiltGainRaw', lambda r: per(PO, f'Raw-base ensemble, equal weights, filtered negatives|{r}_ndcg10'), lambda r: per(PO, f'Raw-base ensemble, equal weights|{r}_ndcg10')),
      ('FiltGainMer', lambda r: per(PO, f'{M}, filtered negatives|{r}_ndcg10'), lambda r: per(PO, f'{M}|{r}_ndcg10'))]
FLAB = {'FiltMerVsRaw': 'MERIDIAN-KGR $-$ raw-base ensemble (both filtered)', 'FiltMerVsLgcn': 'MERIDIAN-KGR (filtered) $-$ LightGCN',
        'FiltMerVsEase': 'MERIDIAN-KGR (filtered) $-$ EASE', 'FiltGainBpr': 'BPR-MF: filtered $-$ inherited sampler',
        'FiltGainRaw': 'Raw-base ensemble: filtered $-$ inherited sampler', 'FiltGainMer': 'MERIDIAN-KGR: filtered $-$ inherited sampler'}
for reg, lab in (('s', 'sampled'), ('f', 'full')):
    cs = [contrast(a(reg), b(reg)) for _, a, b in FC]; adj = holm([c['p'] for c in cs])
    with open(f'{OUT}/tables/rev_negsig_{lab}.tex', 'w') as f:
        for (k, _, _), c, a_ in zip(FC, cs, adj):
            f.write(f"{FLAB[k]} & {cells(c, a_)} \\\\\n")
            R_ = 'S' if reg == 's' else 'F'; put(f'D{R_}{k}', f"{c['d']:+.4f}"); put(f'P{R_}{k}', '\\ensuremath{' + fmtp(a_).replace('$', '') + '}')

# ---------------------------------------------------------------- 6. Wilcoxon interpretation: signs of per-user differences
for reg in ('s', 'f'):
    c = contrast(per(P0, f'{M}|{reg}_ndcg10'), per(P0, f'ItemKNN (tuned)|{reg}_ndcg10'))
    R_ = 'S' if reg == 's' else 'F'; put(f'Pos{R_}KnnT', c['pos']); put(f'Neg{R_}KnnT', c['neg']); put(f'Zero{R_}KnnT', c['zero'])
    c = contrast(per(P0, f'{M}|{reg}_ndcg10'), per(PL, f'LightGCN|{reg}_ndcg10'))
    put(f'Pos{R_}Lgcn', c['pos']); put(f'Neg{R_}Lgcn', c['neg']); put(f'Zero{R_}Lgcn', c['zero'])

# ---------------------------------------------------------------- 7. non-overlapping member seeds
if len(RI) == len(seeds):
    IR = [('MERIDIAN-KGR', M), ('Raw-base ensemble, equal weights', 'Raw-base ensemble, equal weights'),
          ('Raw-base ensemble, calibrated', 'Raw-base ensemble, calibrated'), ('BPR-MF', 'BPR-MF')]
    def orig_vals(key, reg):
        if key == 'BPR-MF': return [R0[s][reg]['BPR-MF']['ndcg@10'] for s in seeds]
        k0 = {'Raw-base ensemble, equal weights': 'BPR-MF x5 (raw bases, uniform)', 'Raw-base ensemble, calibrated': 'BPR-MF x5 (raw bases, calibrated)'}.get(key, key)
        return [R0[s][reg][k0]['ndcg@10'] for s in seeds]
    with open(f'{OUT}/tables/rev_indep.tex', 'w') as f:
        for lab, key in IR:
            f.write(f"{lab} & {ms(orig_vals(key, 'sampled'))} & {ms([RI[s]['sampled'][key]['ndcg@10'] for s in seeds])} & "
                    f"{ms(orig_vals(key, 'full'))} & {ms([RI[s]['full'][key]['ndcg@10'] for s in seeds])} \\\\\n")
    gi = [RI[s]['sampled'][M]['ndcg@10'] - RI[s]['sampled']['Raw-base ensemble, equal weights']['ndcg@10'] for s in seeds]
    gf = [RI[s]['full'][M]['ndcg@10'] - RI[s]['full']['Raw-base ensemble, equal weights']['ndcg@10'] for s in seeds]
    put('IndepGainS', f"{np.mean(gi):+.4f}"); put('IndepGainF', f"{np.mean(gf):+.4f}")
    put('IndepGainSPos', int(np.sum(np.array(gi) > 0))); put('IndepGainFPos', int(np.sum(np.array(gf) > 0)))
    put('IndepMerSmean', num(np.mean([RI[s]['sampled'][M]['ndcg@10'] for s in seeds]))); put('IndepMerFmean', num(np.mean([RI[s]['full'][M]['ndcg@10'] for s in seeds])))
    put('IndepRawSmean', num(np.mean([RI[s]['sampled']['Raw-base ensemble, equal weights']['ndcg@10'] for s in seeds])))
    put('IndepMerS', ms([RI[s]['sampled'][M]['ndcg@10'] for s in seeds])); put('IndepMerF', ms([RI[s]['full'][M]['ndcg@10'] for s in seeds]))
    with open(f'{OUT}/tables/rev_seedmap.tex', 'w') as f:
        for s in seeds:
            mo, mi = RO[s]['member_seeds'], RI[s]['member_seeds']
            f.write(f"{s} & " + ' & '.join(str(mo[n]) for n in ('SME', 'RKD', 'IAN', 'TPDC', 'CE')) + f" & {s + 10} & "
                    + ' & '.join(str(mi[n]) for n in ('SME', 'RKD', 'IAN', 'TPDC', 'CE')) + f" & {300000 + 100 * s + 10} \\\\\n")

# ---------------------------------------------------------------- 8. measured running times (seconds, mean over seeds)
# each member is trained twice per seed (inherited and filtered sampler) and BPR-MF seven times
# (five identical-configuration models, the filtered and the inherited baseline), so per-model times are divided accordingly
T = {k: np.mean([RO[s]['times_s'][k] for s in seeds]) for k in RO[seeds[0]]['times_s']}
for n in ('SME', 'RKD', 'IAN', 'TPDC', 'CE'): put(f'Time{n}', f"{T[f'train_{n}'] / 2:.0f}")
put('TimeBPR', f"{T['train_BPR'] / 7:.0f}")
mt = [T[f'train_{n}'] / 2 for n in ('SME', 'RKD', 'IAN', 'TPDC', 'CE')]
put('TimeMemLo', f'{min(mt):.0f}'); put('TimeMemHi', f'{max(mt):.0f}')
# measured stage times (time_stages.py), if available
if os.path.exists(f'{RUNS}/timing.json'):
    tj = json.load(open(f'{RUNS}/timing.json'))
    fm = lambda v: '$<$0.1' if v < 0.05 else (f'{v:.1f}' if v < 10 else f'{v:.0f}')
    for k, mk in (('preprocess_split', 'TsPre'), ('kg_build', 'TsKg'), ('sme_propagation', 'TsSme'), ('rar_refinement', 'TsRar'),
                  ('tpdc_drift', 'TsTpdc'), ('ensemble_selection', 'TsSel'), ('sampled_scoring_one_model', 'TsScoreS'),
                  ('full_scoring_one_model', 'TsScoreF'), ('itemknn_similarity', 'TsKnn'), ('ease_fit', 'TsEase')):
        put(mk, fm(tj[k]))
    put('TsCe', fm(tj['ce_similarity'] + tj['ce_smoothing']))
    put('TsLgcnLo', f"{tj['lightgcn_seconds_per_epoch'][0]:.0f}"); put('TsLgcnHi', f"{tj['lightgcn_seconds_per_epoch'][1]:.0f}")
with open(f'{OUT}/rev_numbers.tex', 'w') as f:
    f.write('%% generated by build_rev.py from the per-seed run files; do not edit by hand\n')
    for k, v in mac.items(): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
json.dump(mac, open(f'{OUT}/rev_claims.json', 'w'), indent=1)
print('written', len(mac), 'macros; seeds', seeds, 'indep', sorted(RI))
