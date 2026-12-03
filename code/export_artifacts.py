"""Export the frozen artefacts behind every reported number: splits, sampled candidate sets, seed mappings,
per-user outputs and per-seed summaries. A self-check re-scores ItemKNN (k = 100) on the exported test
candidates and must reproduce the stored sampled NDCG@10 of every seed exactly.
Usage: python -I export_artifacts.py RUNS_DIR OUT_DIR
"""
import os, sys, json, pickle, shutil, glob
import numpy as np
import pandas as pd

RUNS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(f'{OUT}/splits', exist_ok=True); os.makedirs(f'{OUT}/candidates', exist_ok=True); os.makedirs(f'{OUT}/results', exist_ok=True)
data, kg, movies = pickle.load(open(f'{RUNS}/cache_data_kg.pkl', 'rb'))
inv_u = {v: k for k, v in data['user_map'].items()}; inv_i = {v: k for k, v in data['item_map'].items()}
for part in ('train', 'val', 'test'):
    df = data[f'{part}_df'][['user_idx', 'item_idx', 'timestamp', 'rating']].copy()
    df['user_idx'] = df['user_idx'].astype(int); df['item_idx'] = df['item_idx'].astype(int)
    df['userId'] = df['user_idx'].map(inv_u); df['movieId'] = df['item_idx'].map(inv_i)
    df.to_csv(f'{OUT}/splits/{part}.csv.gz', index=False, compression='gzip')
np.savez_compressed(f'{OUT}/splits/kg_triples.npz', triples=kg['triples'].astype(np.int64))
R = data['train_matrix'].tocsr(); nI = data['n_items']
val_item = {int(r.user_idx): int(r.item_idx) for r in data['val_df'].itertuples()}
test_item = {int(r.user_idx): int(r.item_idx) for r in data['test_df'].itertuples()}

def negatives(seed, positives, offset):            # identical to SharedEvaluator in run_audit.py
    rng = np.random.RandomState(seed + offset); allitems = np.arange(nI); users = sorted(positives); neg = []
    for u in users:
        excl = set(R[u].nonzero()[1]) | {val_item.get(u, -1), test_item.get(u, -1)}
        avail = np.setdiff1d(allitems, np.fromiter(excl, int))
        neg.append(rng.choice(avail, size=99, replace=False))
    return np.array(users), np.array(neg)

# ItemKNN (k = 100) for the self-check
Xn = R.T.toarray(); nn = np.sqrt((Xn ** 2).sum(1)); nn[nn == 0] = 1; Xn = Xn / nn[:, None]
SIM = Xn @ Xn.T; np.fill_diagonal(SIM, 0)
idx = np.argpartition(-SIM, 100, axis=1)[:, :100]; S = np.zeros_like(SIM)
rows = np.repeat(np.arange(nI), 100); S[rows, idx.ravel()] = SIM[rows, idx.ravel()]
seeds = sorted(int(os.path.basename(d)[4:]) for d in glob.glob(f'{RUNS}/seed*') if os.path.isdir(d))
mapping = {}
for s in seeds:
    vu, vn = negatives(s, val_item, 100); tu, tn = negatives(s, test_item, 0)
    np.savez_compressed(f'{OUT}/candidates/seed{s}.npz', val_users=vu, val_pos=np.array([val_item[u] for u in vu]), val_neg=vn,
                        test_users=tu, test_pos=np.array([test_item[u] for u in tu]), test_neg=tn)
    # self-check with the same tie procedure as the evaluator
    rng = np.random.RandomState(s + 0 + 7); nd = []
    for k, u in enumerate(tu):
        items = np.concatenate([[test_item[u]], tn[k]]); sc = S[items] @ R[u].toarray().ravel()
        gt = int((sc[1:] > sc[0]).sum()); eq = int((sc[1:] == sc[0]).sum()); r = 1 + gt + (rng.randint(0, eq + 1) if eq else 0)
        nd.append(1 / np.log2(r + 1) if r <= 10 else 0.0)
    ref = json.load(open(f'{RUNS}/seed{s}/results.json'))['sampled']['ItemKNN']['ndcg@10']
    assert abs(np.mean(nd) - ref) < 1e-12, (s, np.mean(nd), ref)
    mapping[s] = {'candidate_seed_test': s, 'candidate_seed_validation': s + 100, 'tie_seed_test': s + 7, 'tie_seed_validation': s + 107,
                  'member_seeds_original': {n: s + k for k, n in enumerate(['SME', 'BPR-MF2 (RKD)', 'RAR (IAN)', 'TPDC', 'CE'])},
                  'bpr_mf_baseline_seed_original': s + 10,
                  'member_seeds_non_overlapping': {n: 300000 + 100 * s + k for k, n in enumerate(['SME', 'BPR-MF2 (RKD)', 'RAR (IAN)', 'TPDC', 'CE'])},
                  'bpr_mf_baseline_seed_non_overlapping': 300000 + 100 * s + 10,
                  'identical_configuration_bpr_seeds': [200000 + 100 * s + j for j in range(5)]}
    for f in glob.glob(f'{RUNS}/seed{s}/*.json') + glob.glob(f'{RUNS}/seed{s}/*.npz'):
        os.makedirs(f'{OUT}/results/seed{s}', exist_ok=True); shutil.copy(f, f'{OUT}/results/seed{s}/')
    print('seed', s, 'self-check passed', round(np.mean(nd), 6))
json.dump(mapping, open(f'{OUT}/seed_mapping.json', 'w'), indent=1)
print('exported to', OUT)
