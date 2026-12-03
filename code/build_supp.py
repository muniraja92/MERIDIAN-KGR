"""Build the tables and the figure of the Supplementary Material from the per-seed run files.
Nothing in the supplementary tables is typed by hand.
Usage: python -I build_supp.py RUNS_DIR OUT_DIR   (writes OUT_DIR/supp_tables/*.tex and OUT_DIR/fig_lgcn_loss.tex)
"""
import json, glob, os, sys
import numpy as np
from scipy.stats import ttest_rel, wilcoxon

RUNS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(f'{OUT}/supp_tables', exist_ok=True)
seeds = sorted(int(os.path.basename(d)[4:]) for d in glob.glob(f'{RUNS}/seed*')
               if os.path.isdir(d) and os.path.exists(f'{d}/results_lgcn.json'))
R, P, L = {}, {}, {}
for s in seeds:
    d = f'{RUNS}/seed{s}'
    r = json.load(open(f'{d}/results.json')); rl = json.load(open(f'{d}/results_lgcn.json'))
    r['sampled'].update(rl['sampled']); r['full'].update(rl['full']); r['lightgcn_true'] = rl['lightgcn_true']; R[s] = r
    p = dict(np.load(f'{d}/per_user.npz')); p.update(dict(np.load(f'{d}/per_user_lgcn.npz'))); P[s] = p
    L[s] = json.load(open(f'{d}/loss_lgcn.json'))['LightGCN']
S = len(seeds)
NAME = {'MERIDIAN-KGR': 'MERIDIAN-KGR', 'BPR-MF x5 (raw bases, uniform)': 'Raw-base ensemble, equal weights',
        'BPR-MF x5 (raw bases, calibrated)': 'Raw-base ensemble, calibrated', 'MERIDIAN-KGR (uniform)': 'MERIDIAN-KGR, equal weights',
        'LightGCN': 'LightGCN', 'EASE': 'EASE', 'ItemKNN (tuned)': 'ItemKNN (tuned $k$)', 'ItemKNN': 'ItemKNN ($k=100$)',
        'BPR-MF': 'BPR-MF', 'Popularity': 'Popularity', 'TPDC': 'TPDC'}
MEM = {'SME': 'SME', 'RKD': 'BPR-MF$_2$', 'IAN': 'RAR', 'TPDC': 'TPDC', 'CE': 'CE'}
def num(x, f='.4f'):
    v = format(x, f); return '\\ensuremath{-}' + v[1:] if v.startswith('-') else v
def fmtp(p):
    if p < 1e-300: return '$<10^{-300}$'
    if p < 1e-3:
        e = int(np.floor(np.log10(p))); return f'${p/10**e:.2f}\\times10^{{{e}}}$'
    return f'{p:.3f}'
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj

# S1, S2: per-seed test NDCG@10 in both regimes
ROWS = ['MERIDIAN-KGR', 'BPR-MF x5 (raw bases, uniform)', 'LightGCN', 'EASE', 'ItemKNN (tuned)', 'ItemKNN', 'BPR-MF']
for block, fn in (('sampled', 'per_seed_sampled'), ('full', 'per_seed_full')):
    with open(f'{OUT}/supp_tables/{fn}.tex', 'w') as f:
        for n in ROWS:
            if n not in R[seeds[0]][block]: continue
            v = [R[s][block][n]['ndcg@10'] for s in seeds]
            f.write(NAME[n] + ' & ' + ' & '.join(num(x) for x in v) + f' & {num(np.mean(v))} & {num(np.std(v, ddof=1))} \\\\\n')
with open(f'{OUT}/supp_tables/seed_header.tex', 'w') as f:
    f.write(' & '.join(f'Seed {s}' for s in seeds))

# S3: selections made on validation, per seed
with open(f'{OUT}/supp_tables/selection.tex', 'w') as f:
    for s in seeds:
        r = R[s]
        f.write(f"{s} & {r['val_protocol']['T']:g} & {r['raw5_protocol']['T']:g} & {r['itemknn_val']['k']} & {r['ease_val']['lambda']} & "
                f"{r['lightgcn_true']['epochs_run']} & {num(r['lightgcn_true']['best_val_ndcg'])} & {num(r['val_protocol']['ens_ndcg'])} \\\\\n")

# S4: validation grids of ItemKNN and EASE (mean and s.d. over seeds)
def grid_rows(key, label):
    ks = sorted(R[seeds[0]][key]['grid'], key=lambda x: float(x)); out = ''
    best = {s: str(R[s][key]['k' if key == 'itemknn_val' else 'lambda']) for s in seeds}
    for k in ks:
        v = [R[s][key]['grid'][k] for s in seeds]; nsel = sum(best[s] == k for s in seeds)
        out += f"{label} & {k} & {num(np.mean(v))}\\,{{\\scriptsize$\\pm${np.std(v, ddof=1):.4f}}} & {nsel} \\\\\n"
    return out
with open(f'{OUT}/supp_tables/grids.tex', 'w') as f:
    f.write(grid_rows('itemknn_val', 'ItemKNN, $k$') + '\\midrule\n' + grid_rows('ease_val', 'EASE, $\\lambda$'))

# S5: member weights selected on validation and on test (original protocol), and member validation/test NDCG@10
with open(f'{OUT}/supp_tables/weights.tex', 'w') as f:
    for c, lab in MEM.items():
        wv = [R[s]['val_protocol']['weights'][c] for s in seeds]; wt = [R[s]['orig_protocol']['weights'][c] for s in seeds]
        nv = [R[s]['val_protocol']['member_ndcg'][c] for s in seeds]; nt = [R[s]['orig_protocol']['member_test_ndcg'][c] for s in seeds]
        cell = lambda v: f"{num(np.mean(v))}\\,{{\\scriptsize$\\pm${np.std(v, ddof=1):.4f}}}"
        f.write(f"{lab} & {cell(nv)} & {cell(nt)} & {cell(wv)} & {cell(wt)} \\\\\n")

# S6: paired tests on HR@10 (secondary metric), both regimes, Holm within regime
SIGC = ['EASE', 'LightGCN', 'ItemKNN (tuned)', 'ItemKNN', 'BPR-MF', 'BPR-MF x5 (raw bases, uniform)', 'MERIDIAN-KGR (uniform)', 'Popularity']
for key, lab in (('s_hr10', 'sampled'), ('f_hr10', 'full')):
    ref = np.mean([P[s][f'MERIDIAN-KGR|{key}'] for s in seeds], 0); rows = []
    for c in SIGC:
        if f'{c}|{key}' not in P[seeds[0]]: continue
        x = np.mean([P[s][f'{c}|{key}'] for s in seeds], 0); d = ref - x
        t = ttest_rel(ref, x); pw = wilcoxon(ref, x).pvalue; dz = d.mean() / d.std(ddof=1)
        rng = np.random.RandomState(1); bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)])
        rows.append([c, d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), t.pvalue, pw, dz])
    adj = holm(np.array([r[4] for r in rows]))
    with open(f'{OUT}/supp_tables/sig_hr10_{lab}.tex', 'w') as f:
        for r, a in zip(rows, adj):
            f.write(f"{NAME[r[0]]} & ${r[1]:+.4f}$ & $[{r[2]:+.4f}, {r[3]:+.4f}]$ & {fmtp(r[4])} & {fmtp(r[5])} & {fmtp(a)} & ${r[6]:+.3f}$ \\\\\n")

# S7: full-catalogue results of the members (raw and post-processed) and the controls
with open(f'{OUT}/supp_tables/full_members.tex', 'w') as f:
    items = [(f'{c}-raw', f'{lab}, raw base') for c, lab in MEM.items() if c != 'RKD'] + [(c, lab) for c, lab in MEM.items()]
    items += [('MERIDIAN-KGR (uniform)', NAME['MERIDIAN-KGR (uniform)']), ('BPR-MF x5 (raw bases, calibrated)', NAME['BPR-MF x5 (raw bases, calibrated)'])]
    for n, lab in items:
        v = {m: [R[s]['full'][n][m] for s in seeds] for m in ('hr@10', 'ndcg@10', 'hr@20', 'ndcg@20')}
        f.write(lab + ' & ' + ' & '.join(f"{num(np.mean(v[m]))}\\,{{\\scriptsize$\\pm${np.std(v[m], ddof=1):.4f}}}" for m in v) + ' \\\\\n')

# Figure S1: LightGCN training loss per epoch, one line per seed
cols = ['blue!70!black', 'red!75!black', 'green!50!black', 'orange', 'violet']
s_ = ("%% generated by build_supp.py from the per-seed run files; do not edit by hand\n\\begin{tikzpicture}\n"
      "\\begin{axis}[width=0.8\\linewidth, height=6cm, xlabel={Epoch}, ylabel={Training loss (BPR + $L_2$)}, tick label style={font=\\scriptsize},"
      " label style={font=\\small}, legend style={font=\\scriptsize, draw=none, fill=none}, legend cell align=left, ymajorgrids, grid style={gray!25}]\n")
for s, c in zip(seeds, cols):
    s_ += f"\\addplot[color={c}, line width=0.7pt] coordinates {{" + ' '.join(f'({i + 1}, {v:.4f})' for i, v in enumerate(L[s])) + f"}};\n\\addlegendentry{{Seed {s}}}\n"
open(f'{OUT}/fig_lgcn_loss.tex', 'w').write(s_ + "\\end{axis}\n\\end{tikzpicture}\n")

# scalar values used in the supplementary text
mac = {'SuppNSeeds': S, 'SuppSeeds': ', '.join(map(str, seeds)),
       'SuppLgcnEp': f"{min(R[s]['lightgcn_true']['epochs_run'] for s in seeds)}--{max(R[s]['lightgcn_true']['epochs_run'] for s in seeds)}"}
with open(f'{OUT}/supp_numbers.tex', 'w') as f:
    f.write('%% generated by build_supp.py; do not edit by hand\n')
    for k, v in mac.items(): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print('supplementary outputs written for seeds', seeds)
