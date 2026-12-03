"""Audit harness for MERIDIAN-KGR.

Re-runs the unmodified component code of the original pipeline and adds:
  * a validation-only calibration of the ensemble (the original calibrates on the test set),
  * a seed-matched control ensemble of the five raw BPR-MF bases (no refinements),
  * refinement ablations (refined member -> its own raw base),
  * tuned ItemKNN and EASE baselines, a genuinely trained LightGCN (PyTorch),
  * sampled (1 + 99) and full-ranking test evaluation, per-user arrays saved for tests.
Usage: python -I revision_exps.py SEED DATA_DIR OUT_DIR MODE   (MODE = orig or indep)
"""
import sys, os, json, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix, lil_matrix
import meridian_orig as M

SEED, DATA_DIR, OUT, MODE = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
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


# =====================================================================================================
# Revision experiments (reviewer requests). Everything above is identical to run_audit.py, so data,
# candidate sets, tie draws and full-ranking masks are the ones behind the published numbers.
# =====================================================================================================
TIMES = {}
def timed(key):
    class _T:
        def __enter__(s): s.t = time.time()
        def __exit__(s, *a): TIMES[key] = TIMES.get(key, 0.0) + time.time() - s.t
    return _T()
Rd = R.toarray().astype(bool)                     # dense positive mask for O(1) membership checks

# ---------------------------------------------------------------- instrumented BPR epoch
# A line-by-line copy of BPRTrainer.train_epoch. With FILTER=False it consumes the random stream
# exactly as the original (only counters are added), so results reproduce bit for bit; with
# FILTER=True every sampled negative that is a training positive of the user is redrawn.
STATE = {'filter': False, 'tag': None}
COUNT = {}
def train_epoch(user_emb, item_emb, train_matrix, lr, reg, n_items, sample_size=60000, hard_neg_ratio=0.3):
    c = COUNT.setdefault(STATE['tag'], {'uni': 0, 'uni_pos': 0, 'cand': 0, 'cand_pos': 0, 'hard': 0, 'hard_pos': 0})
    rows, cols = train_matrix.nonzero()
    n_interactions = len(rows)
    sample_idx = np.random.choice(n_interactions, sample_size, replace=False) if n_interactions > sample_size else np.arange(n_interactions)
    np.random.shuffle(sample_idx)
    total_loss, n_samples, batch_size = 0.0, 0, M.Config.BATCH_SIZE
    for start in range(0, len(sample_idx), batch_size):
        batch_idx = sample_idx[start:start + batch_size]
        users, pos_items = rows[batch_idx], cols[batch_idx]
        n_hard = int(len(batch_idx) * hard_neg_ratio); n_random = len(batch_idx) - n_hard
        random_negs = np.random.randint(0, n_items, size=n_random)
        ru = users[n_hard:]
        if STATE['filter']:
            bad = Rd[ru, random_negs]
            while bad.any():
                random_negs[bad] = np.random.randint(0, n_items, size=int(bad.sum())); bad = Rd[ru, random_negs]
        c['uni'] += n_random; c['uni_pos'] += int(Rd[ru, random_negs].sum())
        if n_hard > 0:
            hard_users = users[:n_hard]
            candidate_items = np.random.randint(0, n_items, size=(n_hard, 10))
            if STATE['filter']:
                bad = Rd[hard_users[:, None], candidate_items]
                while bad.any():
                    candidate_items[bad] = np.random.randint(0, n_items, size=int(bad.sum())); bad = Rd[hard_users[:, None], candidate_items]
            c['cand'] += candidate_items.size; c['cand_pos'] += int(Rd[hard_users[:, None], candidate_items].sum())
            hard_negs = []
            for i, u in enumerate(hard_users):
                cand_scores = item_emb[candidate_items[i]] @ user_emb[u]
                hard_negs.append(candidate_items[i][np.argmax(cand_scores)])
            hard_negs = np.array(hard_negs)
            c['hard'] += n_hard; c['hard_pos'] += int(Rd[hard_users, hard_negs].sum())
            neg_items = np.concatenate([hard_negs, random_negs])
        else:
            neg_items = random_negs
        u_emb, pos_emb, neg_emb = user_emb[users], item_emb[pos_items], item_emb[neg_items]
        diff = np.sum(u_emb * pos_emb, axis=1) - np.sum(u_emb * neg_emb, axis=1)
        sigmoid = 1.0 / (1.0 + np.exp(np.clip(-diff, -50, 50)))
        total_loss += (-np.log(sigmoid + 1e-10)).sum(); n_samples += len(batch_idx)
        g = (sigmoid - 1)
        user_grad = g[:, None] * (pos_emb - neg_emb) + reg * u_emb
        pos_grad = g[:, None] * u_emb + reg * pos_emb
        neg_grad = -g[:, None] * u_emb + reg * neg_emb
        np.add.at(user_emb, users, -lr * user_grad)
        np.add.at(item_emb, pos_items, -lr * pos_grad)
        np.add.at(item_emb, neg_items, -lr * neg_grad)
    return total_loss / n_samples if n_samples > 0 else 0.0
M.BPRTrainer.train_epoch = staticmethod(train_epoch)

# ---------------------------------------------------------------- member training under a seed mapping
OFFSETS = {'SME': 0, 'RKD': 1, 'IAN': 2, 'TPDC': 3, 'CE': 4}
def member_base(mode):
    # orig: member k of run s uses seed s + k (the original mapping; neighbouring runs share seeds).
    # indep: non-overlapping blocks, member k of run s uses 300000 + 100*s + k.
    return SEED if mode == 'orig' else 300000 + 100 * SEED
def train_members(mode, filt, tag):
    STATE['filter'] = filt
    base = member_base(mode); keep = M.Config.SEED; M.Config.SEED = base
    comp, raw, objs = {}, {}, {}
    for name, cls, args in (('SME', M.SpectralMultiScaleEncoder, (kg['adjacency'], nU, nI)),
                            ('RKD', M.RelationalKnowledgeDistillation, (nU, nI, kg)),
                            ('IAN', M.InterestAlignmentNetwork, (nU, nI, data['user_histories'])),
                            ('TPDC', M.TemporalPreferenceDriftCorrection, (nU, nI, data['user_histories'])),
                            ('CE', M.CollaborativeEnhancement, (nU, nI, R))):
        STATE['tag'] = f'{tag}:{name}'
        with timed(f'train_{name}'):
            o = cls(*args); comp[name] = o.train(R)
        raw[name] = (o.user_emb.copy(), o.item_emb.copy()); objs[name] = o
    M.Config.SEED = keep; STATE['filter'] = False
    return comp, raw, objs
def train_bpr(seed, filt, tag, cfg='baseline'):
    """BPR-MF with the configuration of the original BPR-MF baseline (150 epochs, lr 0.1, x0.7 every 50)."""
    STATE['filter'] = filt; STATE['tag'] = tag
    np.random.seed(seed); sc = np.sqrt(2.0 / M.Config.EMBED_DIM)
    U = np.random.randn(nU, M.Config.EMBED_DIM) * sc; I = np.random.randn(nI, M.Config.EMBED_DIM) * sc
    lr = M.Config.BASELINE_LR
    with timed('train_BPR'):
        for ep in range(M.Config.BASELINE_EPOCHS):
            M.BPRTrainer.train_epoch(U, I, R, lr=lr, reg=M.Config.L2_REG, n_items=nI)
            if (ep + 1) % 50 == 0: lr *= 0.7
    STATE['filter'] = False
    return U, I

def evaluate(name, members_or_emb, w=None):
    """members_or_emb: (U, I) for a single model, or a dict of members with weights w."""
    with timed('evaluate'):
        if w is None:
            U, I = members_or_emb
            record(name, test_eval.compute_metrics(lambda u, i: I[i] @ U[u]), full_rank(emb_full(U, I)))
        else:
            record(name, test_eval.compute_metrics(ens_pred(members_or_emb, w)), full_rank(ens_full(members_or_emb, w)))

# ---------------------------------------------------------------- score-normalised ensembles
def zrow(x):
    sd = x.std(axis=-1, keepdims=True); sd[sd == 0] = 1
    return (x - x.mean(axis=-1, keepdims=True)) / sd
def zens_pred(members, w):
    return lambda u, i: sum(w[n] * zrow(members[n][1][i] @ members[n][0][u]) for n in members)
def zens_full(members, w):
    return lambda ub: sum(w[n] * zrow(members[n][0][ub] @ members[n][1].T) for n in members)
def zcalibrate(members, ev, grid=(3.0, 5.0, 7.0, 10.0, 15.0)):
    names = list(members)   # member NDCG is unchanged by a per-user affine map, so weights follow Eq. (8) as before
    s = np.array([ev.compute_metrics(lambda u, i, n=n: members[n][1][i] @ members[n][0][u])['mean']['ndcg@10'] for n in names])
    best = (-1, None, None)
    for T in grid:
        w = np.exp(T * s); w /= w.sum(); wd = dict(zip(names, w))
        sc = ev.compute_metrics(zens_pred(members, wd))['mean']['ndcg@10']
        if sc > best[0]: best = (sc, T, wd)
    return {'member_ndcg': dict(zip(names, s.tolist())), 'T': best[1], 'weights': best[2], 'ens_ndcg': best[0]}
def score_stats(U, I, ev):
    """Per-user mean and s.d. of the candidate scores on the validation candidates, and embedding norms."""
    mu, sd = [], []
    for u, td in ev.test_negatives.items():
        s = I[np.concatenate([[td['pos_item']], td['neg_items']])] @ U[u]; mu.append(s.mean()); sd.append(s.std())
    return {'score_mean': float(np.mean(mu)), 'score_sd_within_user': float(np.mean(sd)),
            'user_norm': float(np.linalg.norm(U, axis=1).mean()), 'item_norm': float(np.linalg.norm(I, axis=1).mean())}

# ---------------------------------------------------------------- TPDC exact form and recency controls
def tpdc_parts(obj):
    """Recompute the TPDC drift exactly as the original estimate_drift and two simpler recency controls."""
    E = obj.item_emb; dim = E.shape[1]
    drift, rec, recdiff = np.zeros((nU, dim)), np.zeros((nU, dim)), np.zeros((nU, dim))
    eligible = 0
    for u in range(nU):
        h = data['user_histories'].get(u, [])
        if len(h) < 15: continue
        h = sorted(h, key=lambda x: x['timestamp']); n = len(h); ps = n // 3
        if ps < 3: continue
        eligible += 1
        bounds = [(0, ps), (ps, 2 * ps), (2 * ps, n)]          # the last period takes the remainder
        cents = [E[[x['item_idx'] for x in h[a:b]]].mean(0) for a, b in bounds]
        wts = np.exp(np.linspace(0, 1, 2)); wts /= wts.sum()
        drift[u] = 0.25 * (wts[0] * (cents[1] - cents[0]) + wts[1] * (cents[2] - cents[1]))
        call = E[[x['item_idx'] for x in h]].mean(0)
        rec[u] = 0.25 * cents[2]                                   # shift towards the recent-period centroid
        recdiff[u] = 0.25 * (cents[2] - call)                      # recent centroid relative to the whole history
    return drift, rec, recdiff, eligible, [float(x) for x in wts]

def contrast_store(key, arr_s, arr_f):
    PER[f'{key}|s_ndcg10'] = arr_s; PER[f'{key}|f_ndcg10'] = arr_f

RES_ALL = {}
if MODE == 'orig':
    # ---------- 1. members with the original seed mapping, original sampling (counted), reproduction check
    comp, raw, objs = train_members('orig', False, 'orig')
    cal = calibrate(comp, val_eval); RES['val_protocol'] = cal
    evaluate('MERIDIAN-KGR', comp, cal['weights'])
    ref = json.load(open(f'{OUT}/results.json'))
    assert abs(RES['sampled']['MERIDIAN-KGR']['ndcg@10'] - ref['sampled']['MERIDIAN-KGR']['ndcg@10']) < 1e-12, 'reproduction failed'
    assert abs(RES['full']['MERIDIAN-KGR']['ndcg@10'] - ref['full']['MERIDIAN-KGR']['ndcg@10']) < 1e-12, 'reproduction failed (full)'
    log('reproduction check passed', RES['sampled']['MERIDIAN-KGR']['ndcg@10'])
    calr = calibrate(raw, val_eval); RES['raw5_protocol'] = calr
    uni = {n: 0.2 for n in raw}
    evaluate('Raw-base ensemble, equal weights', raw, uni)
    evaluate('Raw-base ensemble, calibrated', raw, calr['weights'])

    # ---------- 2. score scales before/after post-processing, and score-normalised controls
    RES['score_stats'] = {}
    for n in comp:
        RES['score_stats'][n] = {'processed': score_stats(*comp[n], val_eval), 'raw': score_stats(*raw[n], val_eval),
                                 'weight': float(cal['weights'][n])}
    zc = zcalibrate(comp, val_eval); RES['z_protocol'] = zc
    with timed('evaluate'):
        record('MERIDIAN-KGR, score-normalised', test_eval.compute_metrics(zens_pred(comp, zc['weights'])), full_rank(zens_full(comp, zc['weights'])))
        zr = zcalibrate(raw, val_eval); RES['zraw_protocol'] = zr
        record('Raw-base ensemble, score-normalised', test_eval.compute_metrics(zens_pred(raw, zr['weights'])), full_rank(zens_full(raw, zr['weights'])))
    log('score normalisation done')

    # ---------- 3. post-processing contrasts: retuned and fixed-weight raw swaps, both regimes
    RES['swap'] = {}
    for n in ('SME', 'IAN', 'TPDC', 'CE'):
        rep = dict(comp); rep[n] = raw[n]
        c2 = calibrate(rep, val_eval)
        evaluate(f'swap_retuned_{n}', rep, c2['weights'])
        evaluate(f'swap_fixed_{n}', rep, cal['weights'])
        RES['swap'][n] = {'retuned_T': c2['T'], 'retuned_weights': c2['weights']}
    log('swaps done')

    # ---------- 4. TPDC exact form and recency controls
    drift, rec, recdiff, elig, wts = tpdc_parts(objs['TPDC'])
    RES['tpdc'] = {'eligible_users': elig, 'transition_weights': wts,
                   'max_abs_diff_vs_original': float(np.abs((raw['TPDC'][0] + drift) - comp['TPDC'][0]).max())}
    for key, vec in (('TPDC, recent centroid', rec), ('TPDC, recent minus overall centroid', recdiff)):
        alt = (raw['TPDC'][0] + vec, raw['TPDC'][1])
        evaluate(key, alt)
        rep = dict(comp); rep['TPDC'] = alt
        c3 = calibrate(rep, val_eval)
        evaluate(f'ensemble with {key}', rep, c3['weights'])
    evaluate('TPDC', comp['TPDC']); evaluate('TPDC-raw', raw['TPDC'])
    log('tpdc controls done')

    # ---------- 5. ensemble of five identically configured BPR models (independent, non-overlapping seeds)
    same = {}
    for j in range(5):
        same[f'B{j}'] = train_bpr(200000 + 100 * SEED + j, False, f'same:{j}')
        evaluate(f'Identical-config BPR, model {j + 1}', same[f'B{j}'])
    evaluate('Identical-config BPR ensemble, equal weights', same, {k: 0.2 for k in same})
    log('identical-config ensemble done')

    # ---------- 6. filtered negatives: BPR-MF baseline, raw bases, raw-base ensembles, full model
    fcomp, fraw, _ = train_members('orig', True, 'filtered')
    U, I = train_bpr(SEED + 10, True, 'filtered:BPR-MF'); evaluate('BPR-MF, filtered negatives', (U, I))
    evaluate('Raw-base ensemble, equal weights, filtered negatives', fraw, {n: 0.2 for n in fraw})
    fr = calibrate(fraw, val_eval); evaluate('Raw-base ensemble, calibrated, filtered negatives', fraw, fr['weights'])
    fc = calibrate(fcomp, val_eval); evaluate('MERIDIAN-KGR, filtered negatives', fcomp, fc['weights'])
    RES['filtered_protocol'] = {'raw': fr, 'comp': fc}
    for n in fcomp:
        evaluate(f'{n}, filtered negatives', fcomp[n]); evaluate(f'{n}-raw, filtered negatives', fraw[n])
    log('filtered negatives done')
    # unfiltered BPR-MF baseline is re-trained here with the counters on, to report its sampling statistics
    U, I = train_bpr(SEED + 10, False, 'orig:BPR-MF'); evaluate('BPR-MF', (U, I))
    assert abs(RES['sampled']['BPR-MF']['ndcg@10'] - ref['sampled']['BPR-MF']['ndcg@10']) < 1e-12, 'BPR-MF reproduction failed'

else:
    # ---------- non-overlapping member seeds: main ensemble, raw-base controls, members, BPR-MF baseline
    comp, raw, objs = train_members('indep', False, 'indep')
    cal = calibrate(comp, val_eval); RES['val_protocol'] = cal
    evaluate('MERIDIAN-KGR', comp, cal['weights'])
    evaluate('Raw-base ensemble, equal weights', raw, {n: 0.2 for n in raw})
    calr = calibrate(raw, val_eval); RES['raw5_protocol'] = calr
    evaluate('Raw-base ensemble, calibrated', raw, calr['weights'])
    for n in comp:
        evaluate(n, comp[n]); evaluate(f'{n}-raw', raw[n])
    U, I = train_bpr(300000 + 100 * SEED + 10, False, 'indep:BPR-MF'); evaluate('BPR-MF', (U, I))

RES['neg_counts'] = COUNT; RES['times_s'] = TIMES; RES['mode'] = MODE
RES['member_seeds'] = {n: member_base(MODE) + k for n, k in OFFSETS.items()}
json.dump(RES, open(f'{OUT}/results_rev_{MODE}.json', 'w'), indent=1, default=float)
np.savez_compressed(f'{OUT}/per_user_rev_{MODE}.npz', **PER)
log('DONE', MODE)
