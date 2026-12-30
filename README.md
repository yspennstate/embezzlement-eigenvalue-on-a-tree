# Embezzlement of entanglement as an eigenvalue problem on a tree

PDF: [main.pdf](main.pdf)

Yitzchak Shmalo

A shared entangled state can be used to create a second entangled state while it is itself returned almost unchanged. For every target we give an exact formula for the smallest error with a shared state of Schmidt rank n. It is an eigenvalue problem on trees with n vertices. For large n the tree becomes a random walk that is killed at ln n, and the error is asymptotic to the lowest eigenvalue of this walk. For a target of finite rank with entropy S the error is pi^2 S^2/(2(ln n + O(1))^2), in agreement with a theorem of Y. Wang. For infinite rank and finite S we compare it with the ground state energy E of a Schrodinger operator on (0, ln n), whose potential is the weight of the small Schmidt coefficients. The error is at least E/2 to leading order, with equality for light tails, and it can be much larger for heavier ones. In a critical case pi^2 is replaced by j_nu^2, where j_nu is a zero of a Bessel function.

## Prior work

Yian Wang, Shared entanglement in quantum networks, Zenodo, 21 December 2026, https://doi.org/10.5281/zenodo.25471464 (Theorems 120 and 122), has the eigenvalue form for maximally entangled targets and the error for targets of finite rank.

## Files

- `main.tex`, `main.pdf`: the paper; `figs/` holds the figures.
- `tree_check.py`: the best overlap for rank n found by iteration from random starts, against the largest eigenvalue of the best tree with n vertices, and `tree_check.log`, its output, which `figs.py` reads for two figures.
- `recursion.py`, `nested.py`: the best overlap from a recursion in the number of vertices, and whether the best trees are nested.
- `bounds_check.py`, `walk_check.py`: random tests of the inequalities behind the theorems; every printed worst ratio has to be at most one.
- `count_check.py`: the number of words of size at most L against the bound used in the proof.
- `more_checks.py`, `more_checks.json`: the data for three figures, the number of words against that bound for five targets, the best trees of `nested.py` for n up to 40, and the squared Schmidt coefficients of the best state for n = 10, 20 and 40.
- `bessel_check.py`, `jumps_check.py`, `shift_check.py`, `squeezed_check.py`: the critical case, targets with one large letter, the shift from the root, and squeezed light.
- `figs.py`, `walk_figs.py`: the data and TikZ code for the figures.
- `recursion.log`, `jumps_check.log`, `bessel_check_continuous.log`, `squeezed_check.log`: the output of `recursion.py`, of `jumps_check.py`, of `bessel_check.py 1.0 40,160,640,2560 0.05` followed by the same with step 0.025, and of `squeezed_check.py`; `figs.py` and `shift_check.py` read them.

## Running

Python 3 (NumPy for the scripts that say so at their top). `python more_checks.py` writes `more_checks.json`; then `python figs.py` and `python walk_figs.py` redraw the figures. Random seeds are fixed in the scripts. `bessel_check.py` takes the constant kappa, a comma-separated list of values of ln n and a step, for example `python bessel_check.py 1.0 40,160,640,2560 0.05`. `shift_check.py` reads `recursion.log`, the output of `python recursion.py`.

`python recursion.py 14` goes to n = 2^14, as in the paper; without the argument it stops at 2^10. The `.log` files are the saved output that the figure programs read.
