"""Measure the wall-clock time of each stage of the pipeline (single process, the hardware of the article).
Post-processing steps are timed on random embeddings of the right shape, since their cost does not depend
on the embedding values. Usage: python -I time_stages.py DATA_DIR RUNS_DIR OUT_JSON
"""
import sys, os, time, json, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import meridian_orig as M

DATA_DIR, RUNS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
T = {}
def tick(k, t0): T[k] = round(time.time() - t0, 2)
cwd = os.getcwd(); os.chdir(DATA_DIR)
t0 = time.time(); ratings, movies = M.load_movielens(); data = M.DataProcessor(ratings, movies).process(); tick('preprocess_split', t0)
os.chdir(cwd)
t0 = time.time(); kg = M.KnowledgeGraph(data, movies).build(); tick('kg_build', t0)
nU, nI, d = data['n_users'], data['n_items'], M.Config.EMBED_DIM; R = data['train_matrix'].tocsr()
rng = np.random.RandomState(0)
sme = M.SpectralMultiScaleEncoder(kg['adjacency'], nU, nI)
t0 = time.time(); sme.get_multi_scale_embeddings(); tick('sme_propagation', t0)
ian = M.InterestAlignmentNetwork(nU, nI, data['user_histories'])
t0 = time.time(); ian.compute_attention_user_emb(); tick('rar_refinement', t0)
tp = M.TemporalPreferenceDriftCorrection(nU, nI, data['user_histories'])
t0 = time.time(); tp.estimate_drift(); tick('tpdc_drift', t0)
t0 = time.time(); ce = M.CollaborativeEnhancement(nU, nI, R); tick('ce_similarity', t0)
t0 = time.time(); ce.enhance_embeddings(); tick('ce_smoothing', t0)
U, I = rng.randn(nU, d), rng.randn(nI, d)
cand = rng.randint(0, nI, size=(nU, 100))
t0 = time.time()
for u in range(nU): I[cand[u]] @ U[u]
tick('sampled_scoring_one_model', t0)
# ensemble selection: 5 member evaluations plus 5 temperatures, each a pass of the evaluator over all users
Us = [rng.randn(nU, d) for _ in range(5)]; Is = [rng.randn(nI, d) for _ in range(5)]
t0 = time.time()
for rep_ in range(10):
    for u in range(nU):
        items = cand[u]; sc = sum(Is[c][items] @ Us[c][u] for c in range(5))
        r = 1 + int((sc[1:] > sc[0]).sum())
tick('ensemble_selection', t0)
t0 = time.time()
for s in range(0, nU, 512): U[s:s+512] @ I.T
tick('full_scoring_one_model', t0)
t0 = time.time()
Xn = R.T.toarray(); nn = np.sqrt((Xn ** 2).sum(1)); nn[nn == 0] = 1; Xn = Xn / nn[:, None]; SIM = Xn @ Xn.T; tick('itemknn_similarity', t0)
t0 = time.time(); G = (R.T @ R).toarray(); P = np.linalg.inv(G + 1000 * np.eye(nI)); B = P / (-np.diag(P)); np.fill_diagonal(B, 0); tick('ease_fit', t0)
# LightGCN seconds per epoch (including the validation checks), from the final training logs of each seed
per_ep = []
for f in sorted(glob.glob(f'{RUNS}/lgcnB*.log') + glob.glob(f'{RUNS}/lgcnC*.log')):
    ms = re.findall(r'\[\s*([\d.]+)s\] LightGCN ep(\d+) ', open(f).read())
    if ms: per_ep.append(float(ms[-1][0]) / int(ms[-1][1]))
T['lightgcn_seconds_per_epoch'] = [round(min(per_ep), 1), round(max(per_ep), 1)] if per_ep else None
json.dump(T, open(OUT, 'w'), indent=1); print(T)
