"""Rebuild the frozen split, the knowledge-graph triples and the complete candidate sets from a local copy of
MovieLens-1M, and verify them against the SHA-256 checksums published in checksums.json.

The MovieLens-1M licence does not allow the ratings to be redistributed, so this repository publishes only the
sampled negative candidates and checksums of everything derived from the ratings. Running this script with your
own copy of MovieLens-1M recreates the exact split, graph and candidate sets used in the article.

Usage:
  python -I rebuild_artifacts.py DATA_DIR REPO_DIR            rebuild into REPO_DIR/rebuilt and verify
  python -I rebuild_artifacts.py DATA_DIR REPO_DIR --write    (maintainers) also write REPO_DIR/checksums.json
DATA_DIR must contain ml-1m/ratings.dat, ml-1m/movies.dat and ml-1m/users.dat.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meridian_orig as M  # noqa: E402  (the unchanged original implementation)

DATA_DIR, REPO = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
WRITE = "--write" in sys.argv[3:]
OUT = os.path.join(REPO, "rebuilt")
COLS = ["user_idx", "item_idx", "timestamp", "rating", "userId", "movieId"]


def sha_csv(df):
    return hashlib.sha256(df[COLS].to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.int64)).tobytes()).hexdigest()


cwd = os.getcwd()
os.chdir(DATA_DIR)
ratings, movies = M.load_movielens()
data = M.DataProcessor(ratings, movies).process()
os.chdir(cwd)
kg = M.KnowledgeGraph(data, movies).build()

inv_u = {v: k for k, v in data["user_map"].items()}
inv_i = {v: k for k, v in data["item_map"].items()}
os.makedirs(os.path.join(OUT, "splits"), exist_ok=True)
os.makedirs(os.path.join(OUT, "candidates"), exist_ok=True)
got = {}
for part in ("train", "val", "test"):
    df = data[f"{part}_df"][["user_idx", "item_idx", "timestamp", "rating"]].copy()
    df["user_idx"] = df["user_idx"].astype(int)
    df["item_idx"] = df["item_idx"].astype(int)
    df["userId"] = df["user_idx"].map(inv_u)
    df["movieId"] = df["item_idx"].map(inv_i)
    df[COLS].to_csv(os.path.join(OUT, "splits", f"{part}.csv.gz"), index=False, compression="gzip")
    got[f"splits/{part}"] = sha_csv(df)
triples = kg["triples"].astype(np.int64)
np.savez_compressed(os.path.join(OUT, "splits", "kg_triples.npz"), triples=triples)
got["splits/kg_triples"] = sha_arr(triples)

# Complete candidate sets: the released negatives plus each user's held-out item from the rebuilt split.
val_item = {int(r.user_idx): int(r.item_idx) for r in data["val_df"].itertuples()}
test_item = {int(r.user_idx): int(r.item_idx) for r in data["test_df"].itertuples()}
R = data["train_matrix"].tocsr()
for f in sorted(glob.glob(os.path.join(REPO, "candidates", "seed*.npz"))):
    c = np.load(f)
    name = os.path.basename(f)[:-4]
    for part, pos in (("val", val_item), ("test", test_item)):
        users, neg = c[f"{part}_users"], c[f"{part}_neg"]
        p = np.array([pos[int(u)] for u in users])
        for k, u in enumerate(users):  # negatives never contain a training, validation or test item of the user
            excl = set(R[int(u)].nonzero()[1]) | {val_item[int(u)], test_item[int(u)]}
            assert not excl.intersection(neg[k].tolist()), (name, part, int(u))
        got[f"candidates/{name}/{part}_pos"] = sha_arr(p)
        got[f"candidates/{name}/{part}_neg"] = sha_arr(neg)
    np.savez_compressed(os.path.join(OUT, "candidates", f"{name}.npz"),
                        val_users=c["val_users"], val_pos=np.array([val_item[int(u)] for u in c["val_users"]]), val_neg=c["val_neg"],
                        test_users=c["test_users"], test_pos=np.array([test_item[int(u)] for u in c["test_users"]]), test_neg=c["test_neg"])

path = os.path.join(REPO, "checksums.json")
if WRITE:
    json.dump(got, open(path, "w"), indent=1, sort_keys=True)
    print("wrote", path, len(got), "checksums")
else:
    ref = json.load(open(path))
    bad = sorted(k for k in ref if got.get(k) != ref[k])
    if bad:
        print("MISMATCH in", len(bad), "artefacts:", ", ".join(bad))
        print("A mismatch in the split usually means that a different pandas version ordered simultaneous ratings differently.")
        sys.exit(1)
    print("All", len(ref), "artefacts match the published checksums; rebuilt files are in", OUT)
