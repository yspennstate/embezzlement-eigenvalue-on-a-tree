# How much of the shift b(n) comes from the root?  Slowly varying g with g(0) = l0 g'(0), l0 = S (1 + sqrt mu_1) / (1 - sqrt mu_1),
# has the phase arctan(k l0) at x = 0, k = sqrt(2 (1 - F*)) / S, so the root adds arctan(k l0) / k to ln n.  Reads recursion.log.
import ast, math, re
rows = {}
for l in open("recursion.log", encoding="utf-8"):
    m = re.match(r"mu (\[.*?\]) n +(\d+)  error ([\d.]+)", l)
    if m: rows.setdefault(m[1], []).append((int(m[2]), float(m[3])))
for k0, v in rows.items():
    mu = ast.literal_eval(k0); S = -sum(x * math.log(x) for x in mu); l0 = S * (1 + math.sqrt(mu[0])) / (1 - math.sqrt(mu[0]))
    print(k0, "l0 = %.3f; n: shift, part of the root, rest:" % l0)
    for n, e in v:
        k = math.sqrt(2 * e) / S; b = math.pi / k - math.log(n); r = math.atan(k * l0) / k; print("  %6d  %.3f  %.3f  %.3f" % (n, b, r, b - r))
