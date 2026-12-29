# Are the best trees for n = 1, 2, ... nested?  Best tree from the recursion of recursion.py by going back through the maxima.
import math, sys
import numpy as np
from recursion import err

def best(n, mu):                                             # two letters: words of the best tree with n vertices, and the error
    e = err(n, mu, 44) * (1 - 1e-11); G = np.zeros(n); A = np.zeros(n, int)
    for m in range(n - 1):
        v = mu[0] * G[:m + 1] + mu[1] * G[m::-1]; A[m] = int(np.argmax(v)); G[m + 1] = 1 / (2 - 2 * e - v[A[m]])
    W = [""]; st = [("2", n - 1)]
    while st:
        w, m = st.pop()
        if m: W.append(w); i = A[m - 1]; st += [(w + "1", i), (w + "2", m - 1 - i)]
    return set(W), e

def top(W, mu):                                              # largest eigenvalue of Q on W, as a check
    ix = {w: i for i, w in enumerate(sorted(W))}; M = np.zeros((len(W),) * 2); M[0, 0] = math.sqrt(mu[0])
    for w, i in ix.items():
        if w: p = ix[w[:-1]]; M[i, p] = M[p, i] = math.sqrt(mu[int(w[-1]) - 1]) / 2
    return np.linalg.eigvalsh(M)[-1]

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    for mu in ([.6, .4], [.7, .3], [.9, .1], [.55, .45]):
        prev = {""}; bad = []; dev = 0
        for n in range(2, N + 1):
            W, e = best(n, mu); assert len(W) == n; dev = max(dev, abs(top(W, mu) - 1 + e))
            if not prev <= W: bad.append((n, sorted(prev - W), sorted(W - prev)))
            prev = W
        print("mu %s, n <= %d: eigenvalue check %.1e; the best tree does not contain the one before for %d values of n" % (mu, N, dev, len(bad)), bad[:4], flush=True)
