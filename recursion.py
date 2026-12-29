# F*(n) from the recursion in the number of vertices.
# G(N) = largest root entry of the inverse of 2(1-e) - 2Q over the trees with at most N words (root without loop):
#   G(0) = 0,  1/G(N) = 2 - 2e - max over N_1 + N_2 + ... = N-1 of sum mu_j G(N_j).
# 1 - F*(n) is the largest e with 2 - 2e - 2 sqrt(mu_1) >= max over N_2 + N_3 + ... = n-1 of sum_(j>=2) mu_j G(N_j) and G finite below n.
import math, sys
import numpy as np

def ok(e, n, mu):                                            # is e < 1 - F*(n)?
    k = len(mu); G = np.zeros(n); A = [np.zeros(n) for _ in range(k)]          # A[j][m]: best sum over the letters 0..j with m words
    for m in range(n - 1):                                   # G[m+1] from the allocations of m words
        A[0][m] = mu[0] * G[m]
        for j in range(1, k): A[j][m] = np.max(A[j - 1][:m + 1] + mu[j] * G[m::-1])
        d = 2 - 2 * e - A[k - 1][m]
        if d <= 0: return False
        G[m + 1] = 1 / d
    B = mu[1] * G
    for j in range(2, k):
        if j < k - 1: B = np.array([np.max(B[:m + 1] + mu[j] * G[m::-1]) for m in range(n)])
        else: return 2 - 2 * e - 2 * math.sqrt(mu[0]) - np.max(B[:n] + mu[j] * G[n - 1::-1]) > 0
    return 2 - 2 * e - 2 * math.sqrt(mu[0]) - B[n - 1] > 0

def bisect(f, lo, hi, bits):
    for _ in range(bits):
        mid = (lo + hi) / 2
        if f(mid): lo = mid
        else: hi = mid
    return lo

def walk_ok(e, L, mu):                                       # is e < Lam(L)?  g on the points x = sum k_j c_j <= L, from the far end back
    c = [-math.log(m) for m in mu]; k = len(mu); pts = [(0,) * k]; seen = {pts[0]}
    for p in pts:
        for j in range(k):
            q = p[:j] + (p[j] + 1,) + p[j + 1:]
            if q not in seen and sum(a * b for a, b in zip(q, c)) <= L + 1e-12: seen.add(q); pts.append(q)
    g = {}
    for p in sorted(pts, key=lambda p: -sum(p)):
        d = 2 - 2 * e - sum(mu[j] * g.get(p[:j] + (p[j] + 1,) + p[j + 1:], 0.0) for j in range(k))
        if d <= 0: return False
        g[p] = 1 / d
    return True

def err(n, mu, bits=34): return bisect(lambda e: ok(e, n, mu), 0.0, 1 - math.sqrt(mu[0]), bits)
def lam(L, mu, bits=40): return bisect(lambda e: walk_ok(e, L, mu), 0.0, 1.0, bits)

def concave(e, n, mu):                                       # smallest value of 2 G(N) - G(N-1) - G(N+1), 1 <= N <= n-2, relative to G(N+1) - G(N)
    k = len(mu); G = np.zeros(n); A = [np.zeros(n) for _ in range(k)]
    for m in range(n - 1):
        A[0][m] = mu[0] * G[m]
        for j in range(1, k): A[j][m] = np.max(A[j - 1][:m + 1] + mu[j] * G[m::-1])
        G[m + 1] = 1 / (2 - 2 * e - A[k - 1][m])
    d = np.diff(G); q = (d[:-1] - d[1:]) / d[1:]; i = int(np.argmin(q)); return float(q[i]), i + 1

if __name__ == "__main__":
    print("small cases: mu .5 .3 .2, n 8: F* %.6f (all trees: 0.9010); mu .5 .5, n 2, 11: error %.4f %.4f (0.1464, 0.062)" % (1 - err(8, [.5, .3, .2]), err(2, [.5, .5]), err(11, [.5, .5])))
    top = int(sys.argv[1]) if len(sys.argv) > 1 else 10; series = {}
    for mu in ([.5, .5], [.7, .3], [.9, .1], [.5, .3, .2]):
        S = -sum(m * math.log(m) for m in mu)
        for b in range(1, (top if len(mu) == 2 else top - 2) + 1):
            n = 2 ** b; x = err(n, mu); L = math.log(n); l = lam(L, mu) if b <= 12 else float("nan")
            y = math.pi * S / math.sqrt(2 * x); series.setdefault(tuple(mu), []).append((b, y - L))      # pi^2 S^2 / (2 y^2) is the error
            print("mu %s n %6d  error %.6f  Lam(ln n) %.6f  ratio %.4f  leading order %.6f  shift %.3f" % (mu, n, x, l, x / l, (math.pi * S / L) ** 2 / 2, y - L), flush=True)
        print("mu %s concavity of G at n 1024: least relative second difference %.2e at N = %d" % ((mu,) + concave(0.999 * err(1024, mu), 1024, mu)), flush=True)
    if top >= 12:
        from figs import Plot
        P = Plot(1, top, 0, 9)
        for mu, st in (((.5, .5), "thick"), ((.7, .3), "thick,dashed"), ((.9, .1), "thick,dotted"), ((.5, .3, .2), "thick,dash dot")): P.line(series[mu], st)
        P.ticks([(b, b) for b in range(2, top + 1, 2)], [(y, y) for y in range(0, 10, 2)], "shared ebits $\\log_2n$", "$b(n)$"); P.save("shift")
