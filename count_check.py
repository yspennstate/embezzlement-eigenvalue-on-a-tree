# count of the words of size at most L against 2 (1 + 1/c_1) e^L, for random targets and for targets with one large and many small letters
import math, random

def count(mu, L):                                            # number of words with C(w) <= L; states are the numbers of each letter, so equal sizes merge
    c = [-math.log(m) for m in mu]; level = {tuple([0] * len(mu)): 1}; total = 0
    while level:
        total += sum(level.values()); new = {}
        for k, a in level.items():
            for j in range(len(mu)):
                q = k[:j] + (k[j] + 1,) + k[j + 1:]
                if sum(x * y for x, y in zip(q, c)) <= L: new[q] = new.get(q, 0) + a
        level = new
    return total

def main():
    random.seed(5); worst = 0.0
    for trial in range(60):
        k = random.choice([2, 3, 4]); w = [random.expovariate(1) ** random.choice([1, 3]) + 1e-3 for _ in range(k)]; mu = sorted((x / sum(w) for x in w), reverse=True)
        if mu[0] > 0.97: continue
        for L in [0.0, 0.7, 2.0, 4.0, 6.0]:
            r = count(mu, L) / (2 * (1 + 1 / -math.log(mu[0])) * math.exp(L)); worst = max(worst, r)
    print("worst ratio count / bound: %.4f" % worst)
    print("exit 0" if worst <= 1 else "exit 1")


if __name__ == "__main__":
    main()
