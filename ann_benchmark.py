"""This repo vs hnswlib and FAISS on AG News: same vectors, same M / ef_construction,
one thread, one query per call, recall@10 against exact top-10.

pip install hnswlib==0.8.0 faiss-cpu      # only this script needs them; the engine does not
python ann_benchmark.py                  # 120k docs (embeddings cached by real_benchmark.py)
python ann_benchmark.py 10000 50000 --reps 7

All engines run on one pinned core and are timed interleaved (each pass rotates the order);
each cell is the median over --reps passes of all 500 queries, so a busy machine slows them alike.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import statistics
import time
from importlib.metadata import version

import faiss
import hnswlib
import numba
import numpy as np

from hnsw import HNSWIndex
from real_benchmark import embeddings
from recall_benchmark import exact_topk
from search import FlatIndex, normalize

K, EFS, M, EFC = 10, (16, 32, 64, 128), 16, 100


def ours(data):
    idx = HNSWIndex(data.shape[1], M=M, ef_construction=EFC)
    idx.add(data)
    return lambda ef: lambda q: [i for i, _ in idx.search(q, K, ef)]


def hnswlib_(data):
    idx = hnswlib.Index(space="ip", dim=data.shape[1])
    idx.init_index(max_elements=len(data), M=M, ef_construction=EFC, random_seed=0)
    idx.set_num_threads(1)
    idx.add_items(data)

    def at(ef):
        idx.set_ef(max(ef, K))  # hnswlib requires ef >= k
        return lambda q: idx.knn_query(q, K)[0][0].tolist()
    return at


def faiss_(data):
    idx = faiss.IndexHNSWFlat(data.shape[1], M, faiss.METRIC_INNER_PRODUCT)  # layer 0 gets 2M, as here
    idx.hnsw.efConstruction = EFC
    idx.add(data)

    def at(ef):
        idx.hnsw.efSearch = ef
        return lambda q: idx.search(q[None], K)[1][0].tolist()
    return at


ENGINES = {"this repo (Numba)": ours,
           f"hnswlib {version('hnswlib')}": hnswlib_,
           f"FAISS {version('faiss-cpu')} HNSWFlat": faiss_}


def per_query_us(fn, queries):
    t = time.perf_counter()
    out = [fn(q) for q in queries]
    return out, 1e6 * (time.perf_counter() - t) / len(queries)


def run(docs, queries, reps):
    data, qs = normalize(docs), normalize(queries)
    truth = exact_topk(data.astype(np.float64), qs.astype(np.float64), K)
    names = list(ENGINES)
    built, build_s = {}, {}
    for name in names:
        t = time.perf_counter()
        built[name] = ENGINES[name](data)
        build_s[name] = time.perf_counter() - t
    flat, flat_ip = FlatIndex(data.shape[1]), faiss.IndexFlatIP(data.shape[1])
    flat.add(data)
    flat_ip.add(data)
    exact = {"NumPy FlatIndex (this repo)": lambda q: flat.search(q, K),
             "FAISS IndexFlatIP": lambda q: flat_ip.search(q[None], K)}
    ex_us = {n: statistics.median(per_query_us(f, qs)[1] for _ in range(reps)) for n, f in exact.items()}

    w = 24
    print(f"\n{len(data):,} AG News docs x {data.shape[1]} (all-MiniLM-L6-v2), {len(qs)} queries, "
          f"M={M} ef_construction={EFC}, 1 pinned core")
    print("exact search: " + " · ".join(f"{n} {us:.0f} µs" for n, us in ex_us.items()))
    print(f"{'':>6}" + "".join(f"{n:>{w}}" for n in names))
    print(f"{'build':>6}" + "".join(f"{f'{build_s[n]:.1f} s':>{w}}" for n in names))
    for ef in EFS:
        fns = {n: built[n](ef) for n in names}
        us, recall = {n: [] for n in names}, {}
        for r in range(reps):
            for n in names[r % len(names):] + names[: r % len(names)]:  # rotate who goes first
                found, t = per_query_us(fns[n], qs)
                us[n].append(t)
                recall[n] = sum(len(a & set(b)) for a, b in zip(truth, found)) / (K * len(qs))
        cells = (f"{recall[n]:.3f} · {statistics.median(us[n]):.0f} µs" for n in names)
        print(f"{'ef=' + str(ef):>6}" + "".join(f"{c:>{w}}" for c in cells), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sizes", nargs="*", type=int)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--core", type=int, default=None, help="pin to this CPU (default: the first allowed one)")
    a = p.parse_args()
    os.sched_setaffinity(0, {a.core if a.core is not None else min(os.sched_getaffinity(0))})
    faiss.omp_set_num_threads(1)
    numba.set_num_threads(1)  # our build is multi-threaded; this table is one core for everyone
    docs, queries = embeddings()
    for n in a.sizes or [len(docs)]:
        run(docs[:n], queries, a.reps)


if __name__ == "__main__":
    main()
