"""Audit harness for MERIDIAN-KGR.

Re-runs the unmodified component code of the original pipeline and adds:
  * a validation-only calibration of the ensemble (the original calibrates on the test set),
  * a seed-matched control ensemble of the five raw BPR-MF bases (no refinements),
  * refinement ablations (refined member -> its own raw base),
  * tuned ItemKNN and EASE baselines, a genuinely trained LightGCN (PyTorch),
  * sampled (1 + 99) and full-ranking test evaluation, per-user arrays saved for tests.
Usage: python -I knn_ext.py SEED DATA_DIR OUT_DIR  (updates results.json and per_user.npz in OUT_DIR)
"""
import sys, os, json, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix, lil_matrix
import meridian_orig as M

SEED, DATA_DIR, OUT = int(sys.argv[1]), sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
M.Config.SEED = SEED
M.Config.OUTPUT_DIR = OUT
M.set_seeds(SEED)
T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

# ---------------------------------------------------------------- data + KG (seed independent, cached)
cache = os.path.join(os.path.dirname(OUT), 'cache_data_kg.pkl')
if os.path.exists(cache):
    data, kg, movies = pickle.load(open(cache, 'rb'))
else:
    cwd = os.getcwd(); os.chdir(DATA_DIR)
    ratings, movies = M.load_movielens(); os.chdir(cwd)
    data = M.DataProcessor(ratings, movies).process()
    kg = M.KnowledgeGraph(data, movies).build()
    pickle.dump((data, kg, movies), open(cache, 'wb'))
M.set_seeds(SEED)
log('data', data['n_users'], data['n_items'], len(data['train_df']), 'KG', kg['n_entities'], len(kg['triples']))
features = M.FeatureEngineering(data, kg).build()
nU, nI = data['n_users'], data['n_items']
R = data['train_matrix'].tocsr()
val_item = {int(r.user_idx): int(r.item_idx) for r in data['val_df'].itertuples()}
test_item = {int(r.user_idx): int(r.item_idx) for r in data['test_df'].itertuples()}

# ---------------------------------------------------------------- evaluators
# Protocol of the current manuscript: negatives exclude every item the user interacted with
# (train, validation, test); all models share the candidate sets of a seed; ties broken at random.
class SharedEvaluator(M.Evaluator):
    def __init__(self, data, seed, positives, offset):
        self.data = data; self.train_matrix = data['train_matrix']
        self.n_users, self.n_items = data['n_users'], data['n_items']
        rng = np.random.RandomState(seed + offset)
        self.test_negatives = {}
        allitems = np.arange(self.n_items)
        for u in sorted(positives):
            excl = set(self.train_matrix[u].nonzero()[1]) | {val_item.get(u, -1), test_item.get(u, -1)}
            avail = np.setdiff1d(allitems, np.fromiter(excl, int))
            self.test_negatives[u] = {'pos_item': positives[u],
                                      'neg_items': rng.choice(avail, size=99, replace=False)}
        self.tie_seed = seed + offset + 7

    def compute_metrics(self, predict_fn):
        rng = np.random.RandomState(self.tie_seed)      # identical tie draws for every model
        per_user = {f'{m}@{k}': [] for k in M.Config.TOP_K_LIST for m in ['hr', 'ndcg', 'mrr']}
        per_user['user_ids'] = []
        for u, td in self.test_negatives.items():
            items = np.concatenate([[td['pos_item']], td['neg_items']])
            s = np.asarray(predict_fn(u, items), dtype=np.float64)
            gt = int((s[1:] > s[0]).sum()); eq = int((s[1:] == s[0]).sum())
            r = 1 + gt + (rng.randint(0, eq + 1) if eq else 0)
            per_user['user_ids'].append(u)
            for k in M.Config.TOP_K_LIST:
                per_user[f'hr@{k}'].append(1.0 if r <= k else 0.0)
                per_user[f'ndcg@{k}'].append(1.0 / np.log2(r + 1) if r <= k else 0.0)
                per_user[f'mrr@{k}'].append(1.0 / r if r <= k else 0.0)
        for key in per_user: per_user[key] = np.array(per_user[key])
        return {'per_user': per_user, 'mean': {k: float(np.mean(v)) for k, v in per_user.items() if k != 'user_ids'}}

test_eval = SharedEvaluator(data, SEED, test_item, 0)
val_eval = SharedEvaluator(data, SEED, val_item, 100)

def full_rank(score_fn, users=None, k_list=(10, 20)):
    """score_fn(user_batch) -> (b, nI) dense scores. Excludes train items and the validation item."""
    users = np.array(sorted(test_item)) if users is None else users
    out = {f'hr@{k}': [] for k in k_list}; out.update({f'ndcg@{k}': [] for k in k_list})
    for s in range(0, len(users), 512):
        ub = users[s:s+512]
        S = np.asarray(score_fn(ub), dtype=np.float64)
        S[R[ub].nonzero()] = -np.inf
        for r, u in enumerate(ub):
            S[r, val_item[u]] = -np.inf
        pos = np.array([test_item[u] for u in ub])
        ps = S[np.arange(len(ub)), pos]
        eq = (S == ps[:, None]).sum(1) - 1
        trng = np.random.RandomState(SEED + s)
        rank = (S > ps[:, None]).sum(1) + 1 + np.array([trng.randint(0, e + 1) if e > 0 else 0 for e in eq])
        for k in k_list:
            out[f'hr@{k}'].append((rank <= k).astype(float))
            out[f'ndcg@{k}'].append(np.where(rank <= k, 1 / np.log2(rank + 1), 0.0))
    return {k: np.concatenate(v) for k, v in out.items()}

def emb_full(U, I):
    return lambda ub: U[ub] @ I.T
def ens_full(members, w):
    return lambda ub: sum(w[n] * (members[n][0][ub] @ members[n][1].T) for n in members)
def ens_pred(members, w):
    return lambda u, i: sum(w[n] * (members[n][1][i] @ members[n][0][u]) for n in members)

def calibrate(members, ev, grid=(3.0, 5.0, 7.0, 10.0, 15.0)):
    """Exactly the original UCE rule (w ~ exp(T * ndcg)), but on the evaluator passed in."""
    names = list(members)
    s = np.array([ev.compute_metrics(lambda u, i, n=n: members[n][1][i] @ members[n][0][u])['mean']['ndcg@10'] for n in names])
    best = (-1, None, None)
    for T in grid:
        w = np.exp(T * s); w /= w.sum(); wd = dict(zip(names, w))
        sc = ev.compute_metrics(ens_pred(members, wd))['mean']['ndcg@10']
        if sc > best[0]: best = (sc, T, wd)
    return {'member_ndcg': dict(zip(names, s.tolist())), 'T': best[1], 'weights': best[2], 'ens_ndcg': best[0]}

RES = {'seed': SEED}; PER = {}
def record(name, sampled_res, full_res=None):
    m = sampled_res['mean']
    RES.setdefault('sampled', {})[name] = {k: float(m[k]) for k in ['hr@1', 'hr@5', 'hr@10', 'hr@20', 'ndcg@10', 'mrr@10', 'ndcg@20']}
    PER[f'{name}|s_ndcg10'] = sampled_res['per_user']['ndcg@10']
    PER[f'{name}|s_hr10'] = sampled_res['per_user']['hr@10']
    if full_res is not None:
        RES.setdefault('full', {})[name] = {k: float(v.mean()) for k, v in full_res.items()}
        PER[f'{name}|f_ndcg10'] = full_res['ndcg@10']
        PER[f'{name}|f_hr10'] = full_res['hr@10']

# ---------------------------------------------------------------- extended ItemKNN grid
# The first grid {50,100,200,400} selected its lower edge (k=50), so the grid is extended downwards.
# Everything above (data, candidate sets, tie draws, full ranking) is identical to run_audit.py.
Xn = R.T.toarray(); nn = np.sqrt((Xn ** 2).sum(1)); nn[nn == 0] = 1; Xn = Xn / nn[:, None]
SIM = Xn @ Xn.T; np.fill_diagonal(SIM, 0)
def knn_matrix(k):
    S = np.zeros_like(SIM); idx = np.argpartition(-SIM, k, axis=1)[:, :k]
    rows = np.repeat(np.arange(nI), k); S[rows, idx.ravel()] = SIM[rows, idx.ravel()]
    return csr_matrix(S)
def knn_pred(S):
    return lambda u, items: np.asarray(S[items] @ R[u].T.toarray()).ravel()
GRID = (5, 10, 20, 30, 50, 100, 200, 400)
knn_val = {k: val_eval.compute_metrics(knn_pred(knn_matrix(k)))['mean']['ndcg@10'] for k in GRID}
kbest = max(knn_val, key=knn_val.get)
log('knn grid', {k: round(v, 4) for k, v in knn_val.items()}, 'best', kbest)
old = json.load(open(f'{OUT}/results.json')); oldper = dict(np.load(f'{OUT}/per_user.npz'))
# reproducibility check: k=100 must reproduce the stored ItemKNN result exactly
chk = test_eval.compute_metrics(knn_pred(knn_matrix(100)))['mean']['ndcg@10']
assert abs(chk - old['sampled']['ItemKNN']['ndcg@10']) < 1e-12, (chk, old['sampled']['ItemKNN']['ndcg@10'])
assert abs(knn_val[50] - old['itemknn_val']['grid']['50']) < 1e-12
Sb = knn_matrix(kbest)
record('ItemKNN (tuned)', test_eval.compute_metrics(knn_pred(Sb)), full_rank(lambda ub: (R[ub] @ Sb.T).toarray()))
old['sampled']['ItemKNN (tuned)'] = RES['sampled']['ItemKNN (tuned)']
old['full']['ItemKNN (tuned)'] = RES['full']['ItemKNN (tuned)']
old['itemknn_val'] = {'grid': knn_val, 'k': kbest}
for key, v in PER.items(): oldper[key] = v
json.dump(old, open(f'{OUT}/results.json', 'w'), indent=1, default=float)
np.savez_compressed(f'{OUT}/per_user.npz', **oldper)
log('DONE', kbest, RES['sampled']['ItemKNN (tuned)']['ndcg@10'], RES['full']['ItemKNN (tuned)']['ndcg@10'])
