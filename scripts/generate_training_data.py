"""Create the 52,000 training problems (about 15 minutes on two cores, 240 MB)."""
import _path  # noqa: F401
import argparse
import multiprocessing as mp
import os
import pickle

import teacher

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--chunks", type=int, default=26, help="chunks of 2,000 problems, seeds 1000, 1001, ...")
    a.add_argument("--size", type=int, default=2000)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--out", default="cache/data.pkl")
    k = a.parse_args()
    os.makedirs(os.path.dirname(k.out), exist_ok=True)
    with mp.Pool(k.workers) as p:
        out = p.map(teacher.work, [(1000 + i, k.size) for i in range(k.chunks)], chunksize=1)
    data = sum((o[0] for o in out), [])
    pickle.dump(data, open(k.out, "wb"))
    print(len(data), "problems kept of", sum(o[1] for o in out), "generated;", sum(len(d["P"]) for d in data), "trajectories")
