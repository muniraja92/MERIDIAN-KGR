"""Build every number, table and figure of the revised manuscript from the per-seed run files.

Nothing in the manuscript's results sections is typed by hand: tables are written to tables/*.tex and
scalar values used in the prose are written as LaTeX macros to numbers.tex.
Usage: python -I build_outputs.py RUNS_DIR OUT_DIR
"""
import json, glob, os, sys
import numpy as np
from scipy.stats import wilcoxon, ttest_rel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(f'{OUT}/tables', exist_ok=True); os.makedirs(f'{OUT}/figures', exist_ok=True)
seeds = sorted(int(os.path.basename(d)[4:]) for d in glob.glob(f'{RUNS}/seed*')
               if os.path.exists(f'{d}/results.json') and os.path.exists(f'{d}/results_lgcn.json'))
assert len(seeds) >= 1, 'no complete seeds'
R, P = {}, {}
for s in seeds:
    r = json.load(open(f'{RUNS}/seed{s}/results.json')); rl = json.load(open(f'{RUNS}/seed{s}/results_lgcn.json'))
    r['sampled'].update(rl['sampled']); r['full'].update(rl['full']); r['lightgcn_true'] = rl['lightgcn_true']
    R[s] = r
    p = dict(np.load(f'{RUNS}/seed{s}/per_user.npz')); p.update(dict(np.load(f'{RUNS}/seed{s}/per_user_lgcn.npz')))
    P[s] = p
    assert r['user_ids'] == rl['user_ids']
S = len(seeds)
NAME = {  # internal key -> manuscript label
    'MERIDIAN-KGR': 'MERIDIAN-KGR', 'MERIDIAN-KGR (uniform)': 'MERIDIAN-KGR, equal weights',
    'MERIDIAN-KGR (test-calibrated, original)': 'MERIDIAN-KGR, test-selected weights',
    'BPR-MF x5 (raw bases, calibrated)': 'Raw-base ensemble, calibrated', 'BPR-MF x5 (raw bases, uniform)': 'Raw-base ensemble, equal weights',
    'EASE': 'EASE', 'ItemKNN': 'ItemKNN ($k=100$)', 'ItemKNN (tuned)': 'ItemKNN (tuned $k$)', 'BPR-MF': 'BPR-MF',
    'LightGCN': 'LightGCN', 'LightGCN-PH (original code)': 'LightGCN, propagation at inference only',
    'Popularity': 'Popularity', 'Content': 'Content', 'Random': 'Random',
    'SME': 'SME', 'RKD': 'BPR-MF$_2$', 'IAN': 'RAR', 'TPDC': 'TPDC', 'CE': 'CE',
    'SME-raw': 'SME', 'RKD-raw': 'BPR-MF$_2$', 'IAN-raw': 'RAR', 'TPDC-raw': 'TPDC', 'CE-raw': 'CE'}
COMPS = ['SME', 'RKD', 'IAN', 'TPDC', 'CE']

def ms(block, name, met):
    v = np.array([R[s][block][name][met] for s in seeds]); return v.mean(), (v.std(ddof=1) if S > 1 else 0.0)
def cell(m, sd, bold=False):
    a = f'{m:.4f}'; a = f'\\textbf{{{a}}}' if bold else a
    return f'{a}\\,{{\\scriptsize$\\pm${sd:.4f}}}'

MAIN = ['Random', 'Popularity', 'Content', 'ItemKNN', 'ItemKNN (tuned)', 'BPR-MF', 'LightGCN', 'EASE', 'MERIDIAN-KGR']
METS = ['hr@1', 'hr@5', 'hr@10', 'hr@20', 'ndcg@10', 'mrr@10']
best = {m: max(MAIN, key=lambda n: ms('sampled', n, m)[0]) for m in METS}
with open(f'{OUT}/tables/main.tex', 'w') as f:
    for n in MAIN:
        f.write(NAME[n] + ' & ' + ' & '.join(cell(*ms('sampled', n, m), bold=(best[m] == n)) for m in METS) + ' \\\\\n')
FULL = ['Popularity', 'Content', 'ItemKNN', 'ItemKNN (tuned)', 'BPR-MF', 'LightGCN', 'EASE',
        'BPR-MF x5 (raw bases, uniform)', 'MERIDIAN-KGR']
fm = ['hr@10', 'ndcg@10', 'hr@20', 'ndcg@20']
bestf = {m: max(FULL, key=lambda n: ms('full', n, m)[0]) for m in fm}
with open(f'{OUT}/tables/full.tex', 'w') as f:
    for n in FULL:
        f.write(NAME[n] + ' & ' + ' & '.join(cell(*ms('full', n, m), bold=(bestf[m] == n)) for m in fm) + ' \\\\\n')
CTRL = ['MERIDIAN-KGR', 'MERIDIAN-KGR (uniform)', 'MERIDIAN-KGR (test-calibrated, original)',
        'BPR-MF x5 (raw bases, calibrated)', 'BPR-MF x5 (raw bases, uniform)', 'LightGCN-PH (original code)']
with open(f'{OUT}/tables/ctrl.tex', 'w') as f:
    for n in CTRL:
        fu = ' & '.join(cell(*ms('full', n, m)) if n in R[seeds[0]]['full'] else '--' for m in ['ndcg@10'])
        f.write(NAME[n] + ' & ' + ' & '.join(cell(*ms('sampled', n, m)) for m in ['hr@10', 'ndcg@10', 'mrr@10']) + f' & {fu} \\\\\n')

# component table: raw vs post-processed, validation and test, weight
with open(f'{OUT}/tables/comp.tex', 'w') as f:
    for c in COMPS:
        vn = np.array([R[s]['val_protocol']['member_ndcg'][c] for s in seeds])
        w = np.array([R[s]['val_protocol']['weights'][c] for s in seeds])
        raw = ms('sampled', f'{c}-raw', 'ndcg@10'); post = ms('sampled', c, 'ndcg@10')
        rawf = ms('full', f'{c}-raw', 'ndcg@10'); postf = ms('full', c, 'ndcg@10')
        rawtxt = '\\multicolumn{1}{c}{identical}' if c == 'RKD' else cell(*raw)
        f.write(f"{NAME[c]} & {cell(vn.mean(), vn.std(ddof=1) if S > 1 else 0)} & {rawtxt} & {cell(*post)} & "
                f"{'--' if c == 'RKD' else f'{postf[0]-rawf[0]:+.4f}'} & {cell(w.mean(), w.std(ddof=1) if S > 1 else 0)} \\\\\n")

# ablation
full_n = np.array([R[s]['sampled']['MERIDIAN-KGR']['ndcg@10'] for s in seeds])
with open(f'{OUT}/tables/abl.tex', 'w') as f:
    f.write(f"Full model & {cell(full_n.mean(), full_n.std(ddof=1) if S>1 else 0)} & -- & -- \\\\\n\\midrule\n")
    for c in COMPS:
        wo = np.array([R[s]['ablation'][c]['wo_ndcg10'] for s in seeds])
        rs = np.array([R[s]['ablation'][c]['rawswap_ndcg10'] for s in seeds])
        rch = '--' if c == 'RKD' else f"{cell(rs.mean(), rs.std(ddof=1) if S>1 else 0)} & {100*((rs-full_n)/full_n).mean():+.2f}"
        f.write(f"{NAME[c]} & {cell(wo.mean(), wo.std(ddof=1) if S>1 else 0)} & {100*((wo-full_n)/full_n).mean():+.2f} & "
                + (rch if c != 'RKD' else '\\multicolumn{2}{c}{no post-processing}') + ' \\\\\n')

# significance on seed-averaged per-user NDCG@10 (sampled and full)
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj
def fmtp(p):
    if p < 1e-300: return '$<10^{-300}$'
    if p < 1e-3:
        e = int(np.floor(np.log10(p))); return f'${p/10**e:.2f}\\times10^{{{e}}}$'
    return f'{p:.3f}'
SIGC = ['EASE', 'LightGCN', 'ItemKNN (tuned)', 'ItemKNN', 'BPR-MF', 'BPR-MF x5 (raw bases, uniform)',
        'BPR-MF x5 (raw bases, calibrated)', 'MERIDIAN-KGR (uniform)', 'TPDC', 'Popularity']
sig = {}
for key, lab in (('s_ndcg10', 'sampled'), ('f_ndcg10', 'full')):
    ref = np.mean([P[s][f'MERIDIAN-KGR|{key}'] for s in seeds], 0)
    rows = []
    for c in SIGC:
        if f'{c}|{key}' not in P[seeds[0]]: continue
        x = np.mean([P[s][f'{c}|{key}'] for s in seeds], 0); d = ref - x
        t = ttest_rel(ref, x); pw = wilcoxon(ref, x).pvalue
        dz = d.mean() / d.std(ddof=1)
        rng = np.random.RandomState(1); bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)])
        per_seed = [float(np.mean(P[s][f'MERIDIAN-KGR|{key}'] - P[s][f'{c}|{key}'])) for s in seeds]
        rows.append(dict(vs=c, d=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                         t=float(t.statistic), pt=float(t.pvalue), pw=float(pw), dz=float(dz),
                         seeds_pos=int(sum(np.sign(v) == np.sign(d.mean()) for v in per_seed))))
    adj = holm(np.array([r['pt'] for r in rows]))
    for r, a in zip(rows, adj): r['pholm'] = float(a)
    sig[lab] = rows
    with open(f'{OUT}/tables/sig_{lab}.tex', 'w') as f:
        for r in rows:
            f.write(f"{NAME[r['vs']]} & ${r['d']:+.4f}$ & $[{r['lo']:+.4f}, {r['hi']:+.4f}]$ & {fmtp(r['pt'])} & {fmtp(r['pw'])} & {fmtp(r['pholm'])} & ${r['dz']:+.3f}$ & {r['seeds_pos']}/{S} \\\\\n")

# hyper-parameter choices
Ts = [R[s]['val_protocol']['T'] for s in seeds]; Traw = [R[s]['raw5_protocol']['T'] for s in seeds]
ks = [R[s]['itemknn_val']['k'] for s in seeds]; lams = [R[s]['ease_val']['lambda'] for s in seeds]
lg_ep = [R[s]['lightgcn_true']['epochs_run'] for s in seeds]

# ---------------------------------------------------------------- macros
mac = {}
def put(k, v): mac[k] = v
def m4(block, n, met='ndcg@10'): a, b = ms(block, n, met); return f'{a:.4f}', f'{b:.4f}'
for key, n in [('Mer', 'MERIDIAN-KGR'), ('MerEq', 'MERIDIAN-KGR (uniform)'), ('MerTest', 'MERIDIAN-KGR (test-calibrated, original)'),
               ('RawEq', 'BPR-MF x5 (raw bases, uniform)'), ('RawCal', 'BPR-MF x5 (raw bases, calibrated)'), ('Ease', 'EASE'),
               ('Knn', 'ItemKNN'), ('KnnT', 'ItemKNN (tuned)'), ('Bpr', 'BPR-MF'), ('Lgcn', 'LightGCN'),
               ('LgcnPH', 'LightGCN-PH (original code)'), ('Pop', 'Popularity'), ('Tpdc', 'TPDC'), ('Ce', 'CE')]:
    a, b = m4('sampled', n); put(f'S{key}', a); put(f'S{key}sd', b)
    a, b = m4('sampled', n, 'hr@10'); put(f'SH{key}', a)
    if n in R[seeds[0]]['full']:
        a, b = m4('full', n); put(f'F{key}', a); put(f'F{key}sd', b)
        a, b = m4('full', n, 'hr@10'); put(f'FH{key}', a)
for c in COMPS:
    nm = {'SME': 'Sme', 'RKD': 'Rkd', 'IAN': 'Rar', 'TPDC': 'Tpd', 'CE': 'Cex'}[c]
    put(f'C{nm}', m4('sampled', c)[0]); put(f'C{nm}raw', m4('sampled', f'{c}-raw')[0])
    wo = np.array([R[s]['ablation'][c]['wo_ndcg10'] for s in seeds]); rs = np.array([R[s]['ablation'][c]['rawswap_ndcg10'] for s in seeds])
    put(f'A{nm}wo', f'{100*((wo-full_n)/full_n).mean():+.2f}'); put(f'A{nm}rs', f'{100*((rs-full_n)/full_n).mean():+.2f}')
    put(f'A{nm}rsval', f'{rs.mean():.4f}')
put('NSeeds', str(S)); put('SeedList', ', '.join(map(str, seeds)))
put('Tlist', ', '.join(f'{t:g}' for t in Ts)); put('TrawList', ', '.join(f'{t:g}' for t in Traw))
put('KnnK', ', '.join(map(str, ks))); put('EaseLam', ', '.join(map(str, lams)))
put('LgcnEp', f'{min(lg_ep)}--{max(lg_ep)}' if min(lg_ep) != max(lg_ep) else str(lg_ep[0]))
def gain(a, b): return f'{100*(float(mac[a])-float(mac[b]))/float(mac[b]):+.2f}'
put('GainMerRaw', f"{float(mac['SMer'])-float(mac['SRawEq']):.4f}"); put('GainMerRawF', f"{float(mac['FMer'])-float(mac['FRawEq']):.4f}")
put('GainRawBpr', f"{float(mac['SRawEq'])-float(mac['SBpr']):.4f}")
put('GapEase', f"{float(mac['SEase'])-float(mac['SMer']):.4f}"); put('GapEaseF', f"{float(mac['FEase'])-float(mac['FMer']):.4f}")
put('RelEase', gain('SEase', 'SMer')); put('RelEaseF', gain('FEase', 'FMer'))
put('TestGap', f"{float(mac['SMerTest'])-float(mac['SMer']):+.4f}")
put('EqGap', f"{float(mac['SMer'])-float(mac['SMerEq']):+.4f}")
put('RelKnnF', gain('FMer', 'FKnn')); put('RelKnn', gain('SMer', 'SKnn')); put('RelLgcn', gain('SMer', 'SLgcn'))
put('RelBpr', gain('SMer', 'SBpr'))
put('RelLgcnF', gain('FLgcn', 'FMer')); put('GapLgcn', f"{float(mac['SLgcn'])-float(mac['SMer']):.4f}")
put('TpdcGain', f"{float(mac['CTpd'])-float(mac['CTpdraw']):+.4f}"); put('SmeGain', f"{float(mac['CSme'])-float(mac['CSmeraw']):+.4f}")
put('RarGain', f"{float(mac['CRar'])-float(mac['CRarraw']):+.4f}"); put('CeGain', f"{float(mac['CCex'])-float(mac['CCexraw']):+.4f}")
for lab in sig:
    for r in sig[lab]:
        k = {'EASE': 'Ease', 'LightGCN': 'Lgcn', 'ItemKNN (tuned)': 'KnnT', 'ItemKNN': 'Knn', 'BPR-MF': 'Bpr',
             'BPR-MF x5 (raw bases, uniform)': 'RawEq', 'BPR-MF x5 (raw bases, calibrated)': 'RawCal',
             'MERIDIAN-KGR (uniform)': 'MerEq', 'TPDC': 'Tpdc', 'Popularity': 'Pop'}[r['vs']]
        put(f"D{'S' if lab=='sampled' else 'F'}{k}", f"{r['dz']:+.3f}")
        put(f"P{'S' if lab=='sampled' else 'F'}{k}", fmtp(r['pholm']).replace('$', ''))
        put(f"N{'S' if lab=='sampled' else 'F'}{k}", f"{r['seeds_pos']}")
        put(f"W{'S' if lab=='sampled' else 'F'}{k}", fmtp(r['pw']).replace('$', ''))
with open(f'{OUT}/numbers.tex', 'w') as f:
    f.write('%% generated by build_outputs.py from the per-seed run files; do not edit by hand\n')
    for k, v in mac.items():
        assert k.isalpha(), k
        v = str(v); v = '\\ensuremath{-}' + v[1:] if v.startswith('-') else v   # typographic minus in text mode
        f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
import re as _re, glob as _glob
for _t in [x for x in _glob.glob(f'{OUT}/tables/*.tex') if 'sig_' not in x]:   # typographic minus for negative numbers written in text mode
    _s = open(_t).read(); open(_t, 'w').write(_re.sub(r'(?<![-\w$^{\[(,])-(?=\d)', r'\\ensuremath{-}', _s))
json.dump({'macros': mac, 'sig': sig, 'seeds': seeds}, open(f'{OUT}/claims.json', 'w'), indent=1)

# ---------------------------------------------------------------- figures
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3, 'grid.linewidth': 0.5})
COL = {'MERIDIAN-KGR': '#c0392b', 'EASE': '#1f6fb4', 'LightGCN': '#7b4fa3', 'ItemKNN (tuned)': '#2e8b57',
       'ItemKNN': '#7fb98f', 'BPR-MF': '#d4882b', 'BPR-MF x5 (raw bases, uniform)': '#e9a3a0', 'Popularity': '#999999'}
order = ['Popularity', 'BPR-MF', 'ItemKNN', 'ItemKNN (tuned)', 'LightGCN', 'BPR-MF x5 (raw bases, uniform)', 'MERIDIAN-KGR', 'EASE']
lab = {'BPR-MF x5 (raw bases, uniform)': 'Raw-base\nensemble', 'ItemKNN (tuned)': 'ItemKNN\n(tuned k)', 'ItemKNN': 'ItemKNN\n(k=100)',
       'MERIDIAN-KGR': 'MERIDIAN-\nKGR'}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, blk, ttl in ((axs[0], 'sampled', '(a) 1 + 99 sampled candidates'), (axs[1], 'full', '(b) Full catalogue')):
    m = [ms(blk, n, 'ndcg@10') for n in order]
    ax.bar(range(len(order)), [a for a, _ in m], yerr=[b for _, b in m], color=[COL.get(n, '#888') for n in order],
           edgecolor='black', linewidth=0.4, capsize=2)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([lab.get(n, n) for n in order], rotation=60, ha='right', fontsize=7)
    ax.set_ylabel('Test NDCG@10'); ax.set_title(ttl, fontsize=9)
    lo = min(a for a, _ in m[1:]); ax.set_ylim(lo * 0.85, max(a for a, _ in m) * 1.04)
    for i, (a, _) in enumerate(m): ax.text(i, a, f'{a:.4f}', ha='center', va='bottom', fontsize=5.5)
fig.tight_layout(); fig.savefig(f'{OUT}/figures/fig_main.pdf'); plt.close(fig)

# components: raw vs post-processed stand-alone NDCG@10
fig, ax = plt.subplots(figsize=(6.0, 2.8))
xs = np.arange(len(COMPS)); rawv = [ms('sampled', f'{c}-raw', 'ndcg@10') for c in COMPS]; postv = [ms('sampled', c, 'ndcg@10') for c in COMPS]
ax.bar(xs - 0.2, [a for a, _ in rawv], 0.4, yerr=[b for _, b in rawv], label='BPR base before post-processing', color='#bbbbbb', edgecolor='black', lw=0.4, capsize=2)
ax.bar(xs + 0.2, [a for a, _ in postv], 0.4, yerr=[b for _, b in postv], label='after post-processing', color='#c0392b', edgecolor='black', lw=0.4, capsize=2)
ax.set_xticks(xs); ax.set_xticklabels(['SME', 'BPR-MF$_2$', 'RAR', 'TPDC', 'CE']); ax.set_ylabel('Stand-alone test NDCG@10')
ax.set_ylim(0.28, 0.38); ax.legend(fontsize=7, loc='upper left', frameon=False)
fig.tight_layout(); fig.savefig(f'{OUT}/figures/fig_components.pdf'); plt.close(fig)

# ablation
fig, ax = plt.subplots(figsize=(6.0, 2.8))
wo = [100 * np.mean([(R[s]['ablation'][c]['wo_ndcg10'] - R[s]['sampled']['MERIDIAN-KGR']['ndcg@10']) / R[s]['sampled']['MERIDIAN-KGR']['ndcg@10'] for s in seeds]) for c in COMPS]
rs = [np.nan if c == 'RKD' else 100 * np.mean([(R[s]['ablation'][c]['rawswap_ndcg10'] - R[s]['sampled']['MERIDIAN-KGR']['ndcg@10']) / R[s]['sampled']['MERIDIAN-KGR']['ndcg@10'] for s in seeds]) for c in COMPS]
ax.bar(xs - 0.2, wo, 0.4, label='member removed', color='#555555', edgecolor='black', lw=0.4)
ax.bar(xs + 0.2, rs, 0.4, label='post-processing removed (raw base kept)', color='#e9a3a0', edgecolor='black', lw=0.4)
ax.axhline(0, color='black', lw=0.6); ax.set_xticks(xs); ax.set_xticklabels(['SME', 'BPR-MF$_2$', 'RAR', 'TPDC', 'CE'])
ax.set_ylabel('Change in test NDCG@10 (%)'); ax.legend(fontsize=7, frameon=False, loc='lower left')
fig.tight_layout(); fig.savefig(f'{OUT}/figures/fig_ablation.pdf'); plt.close(fig)

# HR@K curves (sampled)
fig, ax = plt.subplots(figsize=(4.2, 2.9))
for n in ['MERIDIAN-KGR', 'EASE', 'LightGCN', 'ItemKNN (tuned)', 'BPR-MF x5 (raw bases, uniform)', 'BPR-MF', 'Popularity']:
    ax.plot([1, 5, 10, 20], [ms('sampled', n, f'hr@{k}')[0] for k in (1, 5, 10, 20)], marker='o', ms=3, lw=1.2,
            color=COL.get(n, '#888'), label=lab.get(n, n).replace('\n', ' '))
ax.set_xticks([1, 5, 10, 20]); ax.set_xlabel('Cut-off $K$'); ax.set_ylabel('Test HR@$K$ (sampled)'); ax.legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(f'{OUT}/figures/fig_curves.pdf'); plt.close(fig)

# radar (discussion)
rad = ['hr@1', 'hr@5', 'hr@10', 'hr@20', 'ndcg@10', 'mrr@10']
fig = plt.figure(figsize=(4.6, 4.2)); ax = fig.add_subplot(111, polar=True)
ang = np.linspace(0, 2 * np.pi, len(rad), endpoint=False).tolist(); ang += ang[:1]
for n in ['EASE', 'MERIDIAN-KGR', 'BPR-MF x5 (raw bases, uniform)', 'LightGCN', 'ItemKNN (tuned)']:
    ref = [ms('sampled', 'EASE', m)[0] for m in rad]
    v = [ms('sampled', n, m)[0] / r for m, r in zip(rad, ref)]; v += v[:1]
    ax.plot(ang, v, lw=1.2, color=COL.get(n, '#888'), label=lab.get(n, n).replace('\n', ' ')); ax.fill(ang, v, alpha=0.06, color=COL.get(n, '#888'))
ax.set_xticks(ang[:-1]); ax.set_xticklabels(['HR@1', 'HR@5', 'HR@10', 'HR@20', 'NDCG@10', 'MRR@10'], fontsize=7)
ax.set_ylim(0.8, 1.02); ax.tick_params(axis='y', labelsize=6)
ax.legend(fontsize=6, loc='upper right', bbox_to_anchor=(1.32, 1.12), frameon=False)
fig.tight_layout(); fig.savefig(f'{OUT}/figures/fig_radar.pdf'); plt.close(fig)
print('seeds', seeds); print(json.dumps(mac, indent=0)[:4000])
