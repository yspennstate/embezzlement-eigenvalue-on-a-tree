# Check of case (b) on the logarithmic scale, where ranks are real numbers.
# A state is given by the density m(t) of its weight over the level t = -ln p, so there are e^t m(t) dt entries near level t.
# The target has weight w_c on e^c w_c equal entries e^-c, c = 1, 2, ..., with tail T(c) = min(1, kappa/c^2).
# The product then has m_q(t) = sum_c w_c m(t-c). Both lists are sorted and the overlap of the first n entries is integrated,
# with n the number of entries of the state.
import math, sys
import numpy as np

def bessel(nu, x):
    x = np.asarray(x, float); t = (x / 2) ** nu / math.gamma(nu + 1); s = t.copy()
    for k in range(1, 60):
        t = -t * (x / 2) ** 2 / (k * (k + nu)); s += t
    return s

def zero(nu):
    b = 2.0 + nu
    while bessel(nu, b) > 0: b += 0.05
    a = b - 0.05
    for _ in range(60):
        m = (a + b) / 2
        if bessel(nu, m) > 0: a = m
        else: b = m
    return a

def tail_sum(m, d):                       # A(t) = int e^-s m(t-s) ds, so that ln N(t) = t + ln A(t)
    g = d * (math.exp(-d) * np.concatenate(([0.0], m[:-1])) + m) / 2; B = max(1, round(20 / d)); A = np.empty_like(m); x = 0.0
    up = np.exp(np.arange(1, B + 1) * d)
    for i in range(0, len(m), B):
        k = min(B, len(m) - i); A[i:i + k] = (x + np.cumsum(g[i:i + k] * up[:k])) / up[:k]; x = A[i + k - 1]
    return A

def error(L0, nu, j, a, b, w, d):         # 1 - F and ln n; L0 is the length of the interval of levels, not ln n
    K = round(L0 / d); t = np.arange(K + 1) * d; y = (L0 - t + b) / (L0 + a + b)
    m = y * bessel(nu, j * y) ** 2; m[m < 0] = 0
    trap = np.full(K + 1, d); trap[0] = trap[-1] = d / 2
    m /= (m * trap).sum()
    q = np.zeros(K + 1 + round(40 / d))
    for c, wc in w:
        s = round(c / d)
        if s >= len(q): break
        k = min(K + 1, len(q) - s); q[s:s + k] += wc * m[:k]
    tq = np.arange(len(q)) * d
    lp = t + np.log(tail_sum(m, d) + 1e-300); ok = q > 0
    first = int(np.argmax(ok)); Aq = tail_sum(q, d)
    lq = tq + np.log(Aq + 1e-300)
    lev = np.interp(lq, lp, t)            # level of the state at the same rank
    g = np.where((lq <= lp[-1]) & ok, q * np.exp((tq - lev) / 2), 0.0)
    # the last cell is cut at rank n
    i = int(np.searchsorted(lq, lp[-1])); F = d * (g[:i].sum() - g[i - 1] / 2) - d * g[first] / 2
    f = (lp[-1] - lq[i - 1]) / (lq[i] - lq[i - 1]); F += f * d * g[i - 1]
    return 1 - F, lp[-1]

def best(L, nu, w, d, hmin=0.4):          # smallest L^2 (1-F) over the free ends a, b, at ln n = L up to the step d
    j = zero(nu); a, b, h = 4.0, 4.0, 4.0; shift = [0.0]
    def val(a, b):
        for _ in range(6):
            e, l = error(L + shift[0], nu, j, a, b, w, d)
            if abs(L - l) < 0.75 * d: break
            shift[0] += L - l
        return e * l * l, l
    f, l = val(a, b)
    while h > hmin:
        moved = False
        for da, db in ((h, 0), (-h, 0), (0, h), (0, -h)):
            A, B = a + da, b + db
            if A < 0.1 or B < 0.1: continue
            g, m = val(A, B)
            if g < f * (1 - 1e-5): f, a, b, l, moved = g, A, B, m, True
        if not moved: h /= 2
    return f, a, b, l

if __name__ == "__main__":
    kappa = float(sys.argv[1]); Ls = [int(x) for x in sys.argv[2].split(",")]; d = float(sys.argv[3])
    T = lambda c: min(1.0, kappa / c ** 2)
    w = [(c, T(c) - T(c + 1)) for c in range(1, 4000) if T(c) > T(c + 1)]
    S = sum(T(c) for c in range(1, 200000)) + kappa / 200000
    nu = math.sqrt(0.25 + kappa / S ** 2)
    print("kappa", kappa, "S %.4f nu %.4f j_nu^2 %.4f pi^2 %.4f step" % (S, nu, zero(nu) ** 2, math.pi ** 2), d, flush=True)
    for L in Ls:
        for name, m in (("sine", 0.5), ("nu", nu), ("larger", 2 * nu - 0.5)):
            f, a, b, l = best(L, m, w, d)
            print("L", L, name, "order %.3f" % m, "2 L^2 (1-F)/S^2 = %.4f" % (2 * f / S ** 2), "a %.1f b %.1f ln n %.2f" % (a, b, l), flush=True)
