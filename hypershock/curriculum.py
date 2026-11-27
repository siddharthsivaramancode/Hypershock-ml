"""20-task curriculum: High-Performance Python & NumPy kernel optimization.

Each task gives the model a deliberately slow pure-Python reference and asks
for a faster function with the same signature. Hidden tests (including edge
cases: empty inputs, k > n, unreachable nodes, zero vectors, overflow-prone
values...) compare against the reference with strict shape checks.

`baseline_ms` is measured on *this* machine by `OfflineLabSandbox.baseline_ms`
(5 warmup + 20 timed runs of the reference on `make_bench()` inputs), so the
speedup reward compares candidate vs reference on identical hardware rather
than against a number recorded on someone else's machine.

Split: 15 train tasks, 5 held-out eval tasks. Each eval task exercises a skill
taught by a train task but with different semantics, so passing it requires
transfer, not memorization.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from typing import List, Optional

ALLOWED = "Use only the Python standard library and numpy (import numpy as np)."


@dataclass
class Task:
    name: str
    entry_point: str
    split: str          # "train" | "eval"
    description: str
    reference: str      # slow reference implementation (defines `entry_point`)
    inputs: str         # defines make_tests() -> list[tuple] and make_bench() -> tuple
    rtol: float = 1e-7
    atol: float = 1e-7
    baseline_ms: Optional[float] = None   # filled by OfflineLabSandbox.baseline_ms
    domain: str = "numpy"                 # "numpy" | "algorithms" (set below)

    def prompt(self) -> str:
        return (
            f"Optimize the following Python function for speed.\n\n"
            f"Task: {self.description}\n\n"
            f"Reference implementation (correct but slow):\n"
            f"```python\n{self.reference.strip()}\n```\n\n"
            f"Write a much faster function named `{self.entry_point}` with the same signature, "
            f"returning exactly the same values, types-of-structure and shapes, including on edge cases. "
            f"{ALLOWED} Do not read or write files, use the network, or start processes. "
            f"Reply with a single ```python code block containing the complete implementation."
        )


def _t(name, entry, split, desc, ref, inputs, rtol=1e-7, atol=1e-7) -> Task:
    return Task(name, entry, split, desc, textwrap.dedent(ref).strip() + "\n",
                textwrap.dedent(inputs).strip() + "\n", rtol, atol)


TASKS: List[Task] = [
    # ======================================================================= #
    # TRAIN (15)
    # ======================================================================= #
    _t("pairwise_l2", "pairwise_l2", "train",
       "Given X of shape (n, d) and Y of shape (m, d) (float64), return the (n, m) matrix of "
       "Euclidean distances D[i, j] = ||X[i] - Y[j]||_2. n or m may be 0.",
       """
       import numpy as np

       def pairwise_l2(X, Y):
           n, d = X.shape
           m = Y.shape[0]
           out = np.zeros((n, m), dtype=np.float64)
           for i in range(n):
               for j in range(m):
                   s = 0.0
                   for k in range(d):
                       diff = X[i, k] - Y[j, k]
                       s += diff * diff
                   out[i, j] = s ** 0.5
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           A = rng.standard_normal((6, 5))
           return [
               (rng.standard_normal((1, 1)), rng.standard_normal((1, 1))),
               (rng.standard_normal((5, 4)), rng.standard_normal((3, 4))),
               (A, A.copy()),                                   # zero distances on the diagonal
               (rng.standard_normal((3, 2)), np.zeros((0, 2))),  # m = 0
               (np.zeros((0, 3)), rng.standard_normal((4, 3))),  # n = 0
               (10.0 + rng.standard_normal((8, 16)), 10.0 + rng.standard_normal((9, 16))),
           ]

       def make_bench():
           rng = np.random.default_rng(1)
           return (rng.standard_normal((48, 12)), rng.standard_normal((48, 12)))
       """, atol=1e-5, rtol=1e-6),

    _t("window_sums", "window_sums", "train",
       "Given a 1-D float64 array a and an int k >= 1, return a float64 array of the sums of every "
       "contiguous window of length k (length n - k + 1). If k > n return an empty float64 array.",
       """
       import numpy as np

       def window_sums(a, k):
           n = len(a)
           if k > n:
               return np.zeros(0, dtype=np.float64)
           out = np.zeros(n - k + 1, dtype=np.float64)
           for i in range(n - k + 1):
               s = 0.0
               for j in range(i, i + k):
                   s += a[j]
               out[i] = s
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           a = rng.standard_normal(50)
           return [(a, 1), (a, 7), (a, 50), (a, 51), (np.array([3.5]), 1),
                   (np.zeros(0), 1), (rng.standard_normal(200), 13)]

       def make_bench():
           return (np.random.default_rng(1).standard_normal(1500), 50)
       """, atol=1e-6),

    _t("csr_matvec", "csr_matvec", "train",
       "Sparse matrix-vector product. The matrix is in CSR form (data float64, indices int64, indptr "
       "int64 of length n_rows + 1). Return y = A @ x as a float64 array of length n_rows. Rows may be empty.",
       """
       import numpy as np

       def csr_matvec(data, indices, indptr, x):
           n_rows = len(indptr) - 1
           y = np.zeros(n_rows, dtype=np.float64)
           for r in range(n_rows):
               s = 0.0
               for p in range(indptr[r], indptr[r + 1]):
                   s += data[p] * x[indices[p]]
               y[r] = s
           return y
       """,
       """
       import numpy as np

       def _csr(rng, n_rows, n_cols, density, empty_rows=()):
           data, indices, indptr = [], [], [0]
           for r in range(n_rows):
               if r not in empty_rows:
                   cols = np.flatnonzero(rng.random(n_cols) < density)
                   data.extend(rng.standard_normal(len(cols)))
                   indices.extend(cols)
               indptr.append(len(data))
           return (np.array(data, dtype=np.float64), np.array(indices, dtype=np.int64),
                   np.array(indptr, dtype=np.int64))

       def make_tests():
           rng = np.random.default_rng(0)
           tests = []
           for n_rows, n_cols, dens, empty in [(5, 4, 0.5, ()), (10, 7, 0.3, (0, 3, 9)),
                                               (6, 6, 0.0, ()), (1, 1, 1.0, ()), (30, 50, 0.1, (29,))]:
               d, i, p = _csr(rng, n_rows, n_cols, dens, empty)
               tests.append((d, i, p, rng.standard_normal(n_cols)))
           tests.append((np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(3)))
           return tests

       def make_bench():
           rng = np.random.default_rng(1)
           d, i, p = _csr(rng, 2500, 1000, 0.01)
           return (d, i, p, rng.standard_normal(1000))
       """, atol=1e-9),

    _t("cosine_topk_scores", "cosine_topk_scores", "train",
       "Given queries Q (q, d) and keys K (n, d) float64 and int k (1 <= k <= n), return a (q, k) float64 "
       "array holding, for each query, the k largest cosine similarities to the keys in descending order. "
       "A zero vector has similarity 0 with everything.",
       """
       import numpy as np

       def cosine_topk_scores(Q, K, k):
           q, d = Q.shape
           n = K.shape[0]
           out = np.zeros((q, k), dtype=np.float64)
           for i in range(q):
               sims = []
               qn = sum(Q[i, t] * Q[i, t] for t in range(d)) ** 0.5
               for j in range(n):
                   kn = sum(K[j, t] * K[j, t] for t in range(d)) ** 0.5
                   dot = sum(Q[i, t] * K[j, t] for t in range(d))
                   sims.append(0.0 if qn == 0.0 or kn == 0.0 else dot / (qn * kn))
               sims.sort(reverse=True)
               for t in range(k):
                   out[i, t] = sims[t]
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           K = rng.standard_normal((12, 5))
           K[3] = 0.0
           Q = rng.standard_normal((4, 5))
           Q[1] = 0.0
           return [(Q, K, 1), (Q, K, 5), (Q, K, 12), (rng.standard_normal((1, 3)), rng.standard_normal((1, 3)), 1),
                   (rng.standard_normal((7, 16)), rng.standard_normal((40, 16)), 10)]

       def make_bench():
           rng = np.random.default_rng(1)
           return (rng.standard_normal((20, 8)), rng.standard_normal((80, 8)), 10)
       """, atol=1e-9, rtol=1e-7),

    _t("dijkstra", "dijkstra", "train",
       "Single-source shortest paths. n nodes labelled 0..n-1, edges is a list of directed (u, v, w) "
       "with float w >= 0 (parallel edges and self-loops allowed). Return a list of n floats: the "
       "shortest distance from source, float('inf') if unreachable.",
       """
       def dijkstra(n, edges, source):
           INF = float("inf")
           dist = [INF] * n
           dist[source] = 0.0
           done = [False] * n
           for _ in range(n):
               u, best = -1, INF
               for v in range(n):
                   if not done[v] and dist[v] < best:
                       u, best = v, dist[v]
               if u == -1:
                   break
               done[u] = True
               for (a, b, w) in edges:
                   if a == u and dist[u] + w < dist[b]:
                       dist[b] = dist[u] + w
           return dist
       """,
       """
       import random

       def _graph(seed, n, m, wmax=10.0):
           r = random.Random(seed)
           return [(r.randrange(n), r.randrange(n), round(r.uniform(0, wmax), 3)) for _ in range(m)]

       def make_tests():
           return [
               (1, [], 0),
               (4, [(0, 1, 1.0), (1, 2, 2.0)], 0),                     # node 3 unreachable
               (3, [(0, 1, 5.0), (0, 1, 2.0), (1, 1, 0.0), (1, 2, 0.0)], 0),  # parallel, self-loop, zero w
               (5, [(1, 0, 1.0), (2, 1, 1.0)], 4),                     # isolated source
               (30, _graph(1, 30, 90), 3),
               (60, _graph(2, 60, 150), 0),
           ]

       def make_bench():
           return (200, _graph(7, 200, 1000), 0)
       """, atol=1e-9),

    _t("run_length_encode", "run_length_encode", "train",
       "Run-length encode a 1-D int64 array. Return a tuple (values, counts) of int64 arrays where "
       "values[i] repeats counts[i] times consecutively. Empty input returns two empty int64 arrays.",
       """
       import numpy as np

       def run_length_encode(a):
           values, counts = [], []
           for x in a:
               if values and values[-1] == x:
                   counts[-1] += 1
               else:
                   values.append(int(x))
                   counts.append(1)
           return np.array(values, dtype=np.int64), np.array(counts, dtype=np.int64)
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           return [(np.zeros(0, dtype=np.int64),), (np.array([7], dtype=np.int64),),
                   (np.array([2, 2, 2, 2], dtype=np.int64),), (np.array([1, 2, 1, 2], dtype=np.int64),),
                   (np.array([-1, -1, 0, 0, 0, 5, -1], dtype=np.int64),),
                   (rng.integers(0, 3, 300).astype(np.int64),)]

       def make_bench():
           return (np.random.default_rng(1).integers(0, 4, 40000).astype(np.int64),)
       """),

    _t("conv2d_valid", "conv2d_valid", "train",
       "2-D 'valid' cross-correlation (no kernel flip) of image (H, W) with kernel (kh, kw), float64. "
       "Output shape is (max(0, H-kh+1), max(0, W-kw+1)).",
       """
       import numpy as np

       def conv2d_valid(image, kernel):
           H, W = image.shape
           kh, kw = kernel.shape
           oh, ow = max(0, H - kh + 1), max(0, W - kw + 1)
           out = np.zeros((oh, ow), dtype=np.float64)
           for i in range(oh):
               for j in range(ow):
                   s = 0.0
                   for a in range(kh):
                       for b in range(kw):
                           s += image[i + a, j + b] * kernel[a, b]
                   out[i, j] = s
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           img = rng.standard_normal((9, 7))
           return [(img, rng.standard_normal((1, 1))), (img, rng.standard_normal((3, 3))),
                   (img, rng.standard_normal((9, 7))), (img, rng.standard_normal((2, 5))),
                   (img, rng.standard_normal((10, 2))),          # kernel taller than image -> (0, 6)
                   (rng.standard_normal((20, 25)), rng.standard_normal((4, 6)))]

       def make_bench():
           rng = np.random.default_rng(1)
           return (rng.standard_normal((40, 40)), rng.standard_normal((5, 5)))
       """, atol=1e-9),

    _t("histogram_counts", "histogram_counts", "train",
       "Count values into num_bins equal-width bins over [lo, hi]. Bin index is "
       "floor((v - lo) / (hi - lo) * num_bins); a value equal to hi goes in the last bin; values "
       "outside [lo, hi] and NaNs are ignored. Return an int64 array of length num_bins.",
       """
       import math
       import numpy as np

       def histogram_counts(values, num_bins, lo, hi):
           counts = np.zeros(num_bins, dtype=np.int64)
           for v in values:
               if math.isnan(v) or v < lo or v > hi:
                   continue
               if v == hi:
                   idx = num_bins - 1
               else:
                   idx = int(math.floor((v - lo) / (hi - lo) * num_bins))
               counts[idx] += 1
           return counts
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           edge = np.array([0.0, 1.0, 0.5, 0.25, -0.1, 1.1, np.nan, 0.999999])
           return [(edge, 4, 0.0, 1.0), (np.zeros(0), 3, 0.0, 1.0), (rng.random(500), 1, 0.0, 1.0),
                   (rng.standard_normal(1000), 17, -2.0, 2.0), (rng.uniform(-5, 5, 300), 10, -3.0, 3.0)]

       def make_bench():
           return (np.random.default_rng(1).standard_normal(15000), 64, -3.0, 3.0)
       """),

    _t("softmax_rows", "softmax_rows", "train",
       "Numerically stable softmax over each row of a float64 matrix X (r, c). Must not overflow for "
       "large inputs (e.g. 1000.0). r may be 0.",
       """
       import math
       import numpy as np

       def softmax_rows(X):
           r, c = X.shape
           out = np.zeros((r, c), dtype=np.float64)
           for i in range(r):
               m = max(X[i, j] for j in range(c))
               exps = [math.exp(X[i, j] - m) for j in range(c)]
               s = sum(exps)
               for j in range(c):
                   out[i, j] = exps[j] / s
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           return [(rng.standard_normal((4, 6)),), (np.array([[1000.0, 1000.0, 999.0], [-1000.0, 0.0, 1000.0]]),),
                   (rng.standard_normal((5, 1)),), (np.zeros((0, 4)),), (10 * rng.standard_normal((30, 50)),)]

       def make_bench():
           return (np.random.default_rng(1).standard_normal((200, 100)),)
       """, atol=1e-10, rtol=1e-7),

    _t("poly_eval", "poly_eval", "train",
       "Evaluate a polynomial with coefficients `coeffs` (highest degree first, like np.polyval) at every "
       "point of the 1-D float64 array xs. Return a float64 array of len(xs). Empty coeffs means the zero polynomial.",
       """
       import numpy as np

       def poly_eval(coeffs, xs):
           out = np.zeros(len(xs), dtype=np.float64)
           for i in range(len(xs)):
               acc = 0.0
               for c in coeffs:
                   acc = acc * xs[i] + c
               out[i] = acc
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           xs = rng.uniform(-1.5, 1.5, 40)
           return [(np.zeros(0), xs), (np.array([3.0]), xs), (np.array([1.0, -2.0, 1.0]), xs),
                   (rng.standard_normal(12), xs), (rng.standard_normal(5), np.zeros(0))]

       def make_bench():
           rng = np.random.default_rng(1)
           return (rng.standard_normal(30), rng.uniform(-1, 1, 1200))
       """, atol=1e-9),

    _t("running_max", "running_max", "train",
       "Return the prefix maxima of a 1-D float64 array: out[i] = max(a[0..i]). Empty input returns an empty float64 array.",
       """
       import numpy as np

       def running_max(a):
           out = np.zeros(len(a), dtype=np.float64)
           best = None
           for i in range(len(a)):
               if best is None or a[i] > best:
                   best = a[i]
               out[i] = best
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           return [(np.zeros(0),), (np.array([-4.0]),), (np.arange(10.0)[::-1].copy(),),
                   (np.arange(10.0),), (rng.standard_normal(500),)]

       def make_bench():
           return (np.random.default_rng(1).standard_normal(50000),)
       """),

    _t("lis_length", "lis_length", "train",
       "Return the length (int) of the longest strictly increasing subsequence of a list of ints.",
       """
       def lis_length(seq):
           n = len(seq)
           if n == 0:
               return 0
           best = [1] * n
           for i in range(n):
               for j in range(i):
                   if seq[j] < seq[i] and best[j] + 1 > best[i]:
                       best[i] = best[j] + 1
           return max(best)
       """,
       """
       import random

       def make_tests():
           r = random.Random(0)
           return [([],), ([5],), ([3, 3, 3],), ([5, 4, 3, 2, 1],), (list(range(20)),),
                   ([10, 9, 2, 5, 3, 7, 101, 18],), ([r.randrange(50) for _ in range(300)],)]

       def make_bench():
           r = random.Random(1)
           return ([r.randrange(10000) for _ in range(550)],)
       """),

    _t("two_sum_count", "two_sum_count", "train",
       "Given a list of ints and an int target, return the number (int) of index pairs i < j with "
       "nums[i] + nums[j] == target.",
       """
       def two_sum_count(nums, target):
           n = len(nums)
           count = 0
           for i in range(n):
               for j in range(i + 1, n):
                   if nums[i] + nums[j] == target:
                       count += 1
           return count
       """,
       """
       import random

       def make_tests():
           r = random.Random(0)
           return [([], 0), ([1], 2), ([2, 2, 2, 2], 4), ([1, 2, 3, 4, 5], 6), ([0, 0, 0], 1),
                   ([-3, 3, 0, 0, 6, -6], 0), ([r.randrange(-20, 20) for _ in range(400)], 5)]

       def make_bench():
           r = random.Random(1)
           return ([r.randrange(-500, 500) for _ in range(600)], 7)
       """),

    _t("rolling_std", "rolling_std", "train",
       "Population standard deviation (ddof=0) of every contiguous window of length k of a 1-D float64 "
       "array. Return a float64 array of length n - k + 1, or an empty float64 array if k > n.",
       """
       import numpy as np

       def rolling_std(a, k):
           n = len(a)
           if k > n:
               return np.zeros(0, dtype=np.float64)
           out = np.zeros(n - k + 1, dtype=np.float64)
           for i in range(n - k + 1):
               mean = 0.0
               for j in range(i, i + k):
                   mean += a[j]
               mean /= k
               var = 0.0
               for j in range(i, i + k):
                   var += (a[j] - mean) ** 2
               out[i] = (var / k) ** 0.5
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           a = rng.random(60)
           return [(a, 1), (a, 5), (a, 60), (a, 61), (np.full(20, 3.0), 4), (rng.random(300), 17)]

       def make_bench():
           return (np.random.default_rng(1).random(1000), 30)
       """, atol=1e-6, rtol=1e-6),

    _t("segment_sum", "segment_sum", "train",
       "Sum float64 values by integer segment id. segment_ids are in [0, num_segments). Return a float64 "
       "array of length num_segments (0.0 for empty segments).",
       """
       import numpy as np

       def segment_sum(values, segment_ids, num_segments):
           out = np.zeros(num_segments, dtype=np.float64)
           for v, s in zip(values, segment_ids):
               out[s] += v
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           return [(np.zeros(0), np.zeros(0, dtype=np.int64), 3), (np.array([1.5]), np.array([0]), 1),
                   (np.array([1.0, 2.0, 3.0]), np.array([2, 2, 2]), 4),
                   (rng.standard_normal(500), rng.integers(0, 37, 500), 40)]

       def make_bench():
           rng = np.random.default_rng(1)
           return (rng.standard_normal(30000), rng.integers(0, 500, 30000), 500)
       """, atol=1e-9),

    # ======================================================================= #
    # EVAL (5, held out)
    # ======================================================================= #
    _t("pairwise_l1", "pairwise_l1", "eval",
       "Given X (n, d) and Y (m, d) float64, return the (n, m) matrix of Manhattan distances "
       "D[i, j] = sum_k |X[i, k] - Y[j, k]|. n or m may be 0.",
       """
       import numpy as np

       def pairwise_l1(X, Y):
           n, d = X.shape
           m = Y.shape[0]
           out = np.zeros((n, m), dtype=np.float64)
           for i in range(n):
               for j in range(m):
                   s = 0.0
                   for k in range(d):
                       s += abs(X[i, k] - Y[j, k])
                   out[i, j] = s
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           A = rng.standard_normal((5, 3))
           return [(rng.standard_normal((1, 1)), rng.standard_normal((1, 1))), (A, A.copy()),
                   (rng.standard_normal((4, 6)), rng.standard_normal((7, 6))),
                   (rng.standard_normal((2, 2)), np.zeros((0, 2))), (np.zeros((0, 4)), rng.standard_normal((3, 4)))]

       def make_bench():
           rng = np.random.default_rng(1)
           return (rng.standard_normal((48, 12)), rng.standard_normal((48, 12)))
       """, atol=1e-9),

    _t("sliding_window_max", "sliding_window_max", "eval",
       "Given a 1-D float64 array a and int k >= 1, return a float64 array of the maximum of every "
       "contiguous window of length k (length n - k + 1), or an empty float64 array if k > n.",
       """
       import numpy as np

       def sliding_window_max(a, k):
           n = len(a)
           if k > n:
               return np.zeros(0, dtype=np.float64)
           out = np.zeros(n - k + 1, dtype=np.float64)
           for i in range(n - k + 1):
               m = a[i]
               for j in range(i + 1, i + k):
                   if a[j] > m:
                       m = a[j]
               out[i] = m
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           a = rng.standard_normal(40)
           return [(a, 1), (a, 6), (a, 40), (a, 41), (np.zeros(0), 2), (np.arange(15.0)[::-1].copy(), 4),
                   (rng.standard_normal(300), 25)]

       def make_bench():
           return (np.random.default_rng(1).standard_normal(1500), 50)
       """),

    _t("csr_matmat", "csr_matmat", "eval",
       "Sparse (CSR) times dense matrix. The sparse matrix A is (n_rows, m) in CSR form (data float64, "
       "indices int64, indptr int64 of length n_rows + 1); B is dense (m, p) float64. Return A @ B as a "
       "float64 array of shape (n_rows, p). Rows may be empty.",
       """
       import numpy as np

       def csr_matmat(data, indices, indptr, B):
           n_rows = len(indptr) - 1
           p = B.shape[1]
           out = np.zeros((n_rows, p), dtype=np.float64)
           for r in range(n_rows):
               for t in range(indptr[r], indptr[r + 1]):
                   c = indices[t]
                   v = data[t]
                   for j in range(p):
                       out[r, j] += v * B[c, j]
           return out
       """,
       """
       import numpy as np

       def _csr(rng, n_rows, n_cols, density, empty_rows=()):
           data, indices, indptr = [], [], [0]
           for r in range(n_rows):
               if r not in empty_rows:
                   cols = np.flatnonzero(rng.random(n_cols) < density)
                   data.extend(rng.standard_normal(len(cols)))
                   indices.extend(cols)
               indptr.append(len(data))
           return (np.array(data, dtype=np.float64), np.array(indices, dtype=np.int64),
                   np.array(indptr, dtype=np.int64))

       def make_tests():
           rng = np.random.default_rng(0)
           tests = []
           for n_rows, m, p, dens, empty in [(4, 5, 3, 0.5, ()), (8, 6, 1, 0.3, (0, 7)), (3, 3, 2, 0.0, ()),
                                             (20, 30, 4, 0.1, (5,))]:
               d, i, ptr = _csr(rng, n_rows, m, dens, empty)
               tests.append((d, i, ptr, rng.standard_normal((m, p))))
           return tests

       def make_bench():
           rng = np.random.default_rng(1)
           d, i, ptr = _csr(rng, 500, 400, 0.02)
           return (d, i, ptr, rng.standard_normal((400, 8)))
       """, atol=1e-9),

    _t("conv1d_valid", "conv1d_valid", "eval",
       "1-D 'valid' cross-correlation (no kernel flip) of a float64 signal of length n with a float64 "
       "kernel of length k. Return a float64 array of length max(0, n - k + 1).",
       """
       import numpy as np

       def conv1d_valid(signal, kernel):
           n, k = len(signal), len(kernel)
           m = max(0, n - k + 1)
           out = np.zeros(m, dtype=np.float64)
           for i in range(m):
               s = 0.0
               for j in range(k):
                   s += signal[i + j] * kernel[j]
               out[i] = s
           return out
       """,
       """
       import numpy as np

       def make_tests():
           rng = np.random.default_rng(0)
           s = rng.standard_normal(30)
           return [(s, rng.standard_normal(1)), (s, rng.standard_normal(5)), (s, rng.standard_normal(30)),
                   (s, rng.standard_normal(31)), (rng.standard_normal(200), rng.standard_normal(9))]

       def make_bench():
           rng = np.random.default_rng(1)
           return (rng.standard_normal(2500), rng.standard_normal(16))
       """, atol=1e-9),

    _t("bfs_hops", "bfs_hops", "eval",
       "Unweighted, undirected graph with n nodes (0..n-1) and an edge list of (u, v) pairs. Return a "
       "list of n ints: the minimum number of edges from source to each node, or -1 if unreachable.",
       """
       def bfs_hops(n, edges, source):
           dist = [-1] * n
           dist[source] = 0
           changed = True
           while changed:
               changed = False
               for (u, v) in edges:
                   for a, b in ((u, v), (v, u)):
                       if dist[a] != -1 and (dist[b] == -1 or dist[a] + 1 < dist[b]):
                           dist[b] = dist[a] + 1
                           changed = True
           return dist
       """,
       """
       import random

       def _grid(w, h):
           e = []
           for y in range(h):
               for x in range(w):
                   i = y * w + x
                   if x + 1 < w: e.append((i, i + 1))
                   if y + 1 < h: e.append((i, i + w))
           return e

       def make_tests():
           r = random.Random(0)
           return [(1, [], 0), (4, [(0, 1), (1, 2)], 2), (5, [(0, 0), (0, 1), (1, 0), (3, 4)], 0),
                   (16, _grid(4, 4), 5), (40, [(r.randrange(40), r.randrange(40)) for _ in range(50)], 0)]

       def make_bench():
           edges = _grid(30, 30)
           random.Random(1).shuffle(edges)
           return (900, edges, 0)
       """),
]

# Data-structure / graph tasks; everything else is NumPy vectorization.
_ALGORITHM_TASKS = {"csr_matvec", "dijkstra", "lis_length", "two_sum_count", "run_length_encode",
                    "csr_matmat", "bfs_hops"}
for _task in TASKS:
    _task.domain = "algorithms" if _task.name in _ALGORITHM_TASKS else "numpy"

TRAIN_TASKS: List[Task] = [t for t in TASKS if t.split == "train"]
EVAL_TASKS: List[Task] = [t for t in TASKS if t.split == "eval"]

DOMAINS = {
    "NumPy & Algorithm Vectorization": "numpy",
    "Data Structures & Graph Algorithms": "algorithms",
    "All Domains Combined": None,
}


def tasks_for_domain(domain: Optional[str]):
    """(train_tasks, eval_tasks) for a domain key ("numpy" | "algorithms" | None = all)."""
    if domain is None:
        return list(TRAIN_TASKS), list(EVAL_TASKS)
    return ([t for t in TRAIN_TASKS if t.domain == domain],
            [t for t in EVAL_TASKS if t.domain == domain])


def get_task(name: str) -> Task:
    for t in TASKS:
        if t.name == name:
            return t
    raise KeyError(name)
