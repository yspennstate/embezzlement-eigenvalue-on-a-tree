"""Data for two figures: the number of words of size at most L against the bound used in the proof (count_check.py), the best trees for n up to 40 with the question whether they are nested (nested.py), and the squared Schmidt coefficients of the best state for n = 10, 20 and 40. Writes more_checks.json. numpy is needed."""
import json
import math

import numpy as np

import count_check
import nested

out = {}

Ls = [0.5 * i for i in range(17)]
targets = [[0.5, 0.5], [0.9, 0.1], [0.7, 0.2, 0.1], [0.9, 0.05, 0.05], [0.4, 0.3, 0.2, 0.1]]
out["count"] = {"L": Ls, "targets": targets,
                "ratio": [[count_check.count(mu, L) / (2 * (1 + 1 / -math.log(mu[0])) * math.exp(L)) for L in Ls] for mu in targets]}
print("count: largest ratio %.4f" % max(max(r) for r in out["count"]["ratio"]), flush=True)

mu = [0.6, 0.4]
rows = {}
for n in range(2, 41):
    W, e = nested.best(n, mu)
    rows[n] = sorted(W, key=lambda w: (len(w), w))
allw = sorted(set().union(*[set(r) for r in rows.values()]), key=lambda w: (len(w), w))
where = {w: i for i, w in enumerate(allw)}
out["nested"] = {"mu": mu, "words": allw, "rows": {str(n): [where[w] for w in rows[n]] for n in rows}}
print("nested: %d words in the best trees for n <= 40" % len(allw), flush=True)

state = {}                                                   # largest eigenvector of the best tree: the squared Schmidt coefficients a(w)^2 of the best state
for n in (10, 20, 40):
    W = rows[n]; ix = {w: i for i, w in enumerate(sorted(W))}
    M = np.zeros((len(W),) * 2); M[0, 0] = math.sqrt(mu[0])
    for w, i in ix.items():
        if w:
            p = ix[w[:-1]]; M[i, p] = M[p, i] = math.sqrt(mu[int(w[-1]) - 1]) / 2
    ev, V = np.linalg.eigh(M)
    state[str(n)] = {"F": float(ev[-1]), "p": [float(x) for x in np.sort(V[:, -1] ** 2)[::-1]]}
    print("state: n %d  F*(n) %.10f  largest squared coefficient %.4f  smallest %.2e" % (n, ev[-1], state[str(n)]["p"][0], state[str(n)]["p"][-1]), flush=True)
out["state"] = {"mu": mu, "n": state}

json.dump(out, open("more_checks.json", "w", encoding="utf-8"))
print("exit 0")
