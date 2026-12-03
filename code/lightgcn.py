"""Audit harness for MERIDIAN-KGR.

Re-runs the unmodified component code of the original pipeline and adds:
  * a validation-only calibration of the ensemble (the original calibrates on the test set),
  * a seed-matched control ensemble of the five raw BPR-MF bases (no refinements),
  * refinement ablations (refined member -> its own raw base),
  * tuned ItemKNN and EASE baselines, a genuinely trained LightGCN (PyTorch),
  * sampled (1 + 99) and full-ranking test evaluation, per-user arrays saved for tests.
Usage: python -I lightgcn.py SEED DATA_DIR OUT_DIR   (TORCH_THREADS, LG_MAXEP optional)
"""
import sys, os, json, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix, lil_matrix
import meridian_orig as M

SEED, DATA_DIR, OUT = int(sys.argv[1]), sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
if os.path.exists(f'{OUT}/lgcn.lock'):
    print('locked, skipping'); sys.exit(0)
open(f'{OUT}/lgcn.lock', 'w').write('1')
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

# genuinely trained LightGCN (He et al. 2020), 3 layers, Adam, BPR, early stopping on validation
import torch
torch.manual_seed(SEED); torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
rows, cols = R.nonzero(); N = nU + nI
ar = np.concatenate([rows, cols + nU]); ac = np.concatenate([cols + nU, rows])
A = csr_matrix((np.ones(len(ar)), (ar, ac)), shape=(N, N)); deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
A = sparse.diags(deg ** -0.5) @ A @ sparse.diags(deg ** -0.5); A = A.tocoo()
At = torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data.astype(np.float32), (N, N)).coalesce()
E0 = torch.nn.Parameter(torch.randn(N, 64) * 0.1)
opt = torch.optim.Adam([E0], lr=5e-3)
def prop():
    e, acc = E0, E0
    for _ in range(3):
        e = torch.sparse.mm(At, e); acc = acc + e
    return acc / 4
rng = np.random.RandomState(SEED)
best, best_state, bad, lg_loss = -1, None, 0, []
for ep in range(1, int(os.environ.get('LG_MAXEP', '150')) + 1):
    perm = rng.permutation(len(rows)); tot = 0.0
    for s in range(0, len(perm), 16384):
        b = perm[s:s+16384]; u = rows[b]; p = cols[b]; n = rng.randint(0, nI, len(b))
        for _ in range(20):
            bad_ = np.asarray(R[u, n]).ravel() > 0
            if not bad_.any(): break
            n[bad_] = rng.randint(0, nI, bad_.sum())
        F = prop(); uu = F[torch.from_numpy(u)]; pp = F[torch.from_numpy(p + nU)]; ng = F[torch.from_numpy(n + nU)]
        l = -torch.nn.functional.logsigmoid((uu * pp).sum(1) - (uu * ng).sum(1)).mean()
        e0 = E0[torch.from_numpy(np.concatenate([u, p + nU, n + nU]))]
        l = l + 1e-4 * (e0 ** 2).sum() / len(b)
        opt.zero_grad(); l.backward(); opt.step(); tot += float(l) * len(b)
    lg_loss.append(tot / len(rows))
    if ep % 2 == 0:
        with torch.no_grad(): F = prop().numpy()
        v = val_eval.compute_metrics(lambda uu_, ii: F[ii + nU] @ F[uu_])['mean']['ndcg@10']
        log(f'LightGCN ep{ep} loss={lg_loss[-1]:.4f} val={v:.4f}')
        if v > best: best, best_state, bad = v, F.copy(), 0
        else:
            bad += 1
            if bad >= 3: break
F = best_state; RES['lightgcn_true'] = {'epochs_run': ep, 'best_val_ndcg': best}
record('LightGCN', test_eval.compute_metrics(lambda u, i: F[i + nU] @ F[u]), full_rank(lambda ub: F[ub] @ F[nU:].T))
pass

RES['user_ids'] = sorted(test_eval.test_negatives)
json.dump(RES, open(f'{OUT}/results_lgcn.json', 'w'), indent=1, default=float)
np.savez_compressed(f'{OUT}/per_user_lgcn.npz', **PER)
json.dump({'LightGCN': list(map(float, lg_loss))}, open(f'{OUT}/loss_lgcn.json', 'w'))
log('DONE')
