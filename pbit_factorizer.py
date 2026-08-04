"""
pbit_factorizer.py
===================

Simulated entangled square p-bit network for probabilistic factorization
of a semiprime N = p*q.

Model
-----
- p-bits: stochastic binary units. P(s=1) = sigmoid(2*h/T)  (Camsari-style p-bit).
- Lattice: L x L grid, L = ceil(log2(N)). Each *logical* p-bit is backed by
  `redundancy` physical p-bits (default 3) -> majority vote = error correction.
- Entanglement / connectivity (configurable via `connectivity=`):
    'von4'     - 4 nearest neighbors (up/down/left/right), weight 1.0
    'hex6'     - 6 neighbors, offset-hex lattice scheme, weight 1.0
    'moore8'   - 8 neighbors (default, includes diagonals), weight 1/manhattan_dist
    'full'     - every other site in the lattice, weight ~ 1/manhattan_dist (dense)
  On top of any local topology, `remote_k` adds that many random long-range
  ("non-local") links per site with their own (weaker) weight `remote_weight`,
  i.e. a Watts-Strogatz-style small-world layer representing p-bits entangled
  with distant, non-adjacent p-bits rather than only nearest neighbors.
- Objective / evolution target: the lattice, flattened and majority-decoded,
  is split into two candidate factors a, b (first two blocks of bits).
  The HTML demo (pbit_factorization.html) includes a QUBO encoding mode
  that formulates the multiplication circuit as a constraint satisfaction
  problem with partial product, adder, and product constraints, replacing
  the scalar |N-XY| objective with a structured QUBO energy landscape.
  The Python reference uses a mean-field feedback term proportional to
  d/ds [(a*b - N)^2], so the network anneals toward configurations that
  reduce the multiplication-mismatch energy. Same spirit as QUBO/Ising
  factoring demos, simplified to keep the lattice exactly log2(N) x log2(N).
- Temperature: geometric cooling schedule T0 -> T_min. Stall-triggered
  reheating is layered on top: if the best-known energy hasn't improved for
  `stall_patience` checks, T is temporarily boosted (`reheat_factor`) for
  `reheat_duration` steps to kick the network out of a local trap, then
  cooling resumes on the base schedule.
- Error correction: two layers
    1. Intra-cell majority vote over `redundancy` physical copies of each
       logical p-bit (corrects single-bit thermal flips).
    2. Checkpoint/rollback: best-energy lattice state is cached; if the
       energy drifts too far above the best-known state, the lattice is
       rolled back.
- Every `check_every` steps we decode candidate factors and test
  gcd(candidate, N) and direct divisibility -- the actual "did we factor N"
  check, independent of whether the lattice fully converged.

This is a heuristic/metaheuristic demo, not a hardware p-bit simulation and
not asymptotically better than trial division -- it's an exploration of the
requested architecture.
"""

import numpy as np
from math import gcd, ceil, log2
from dataclasses import dataclass


@dataclass
class AnnealResult:
    factors: tuple | None
    steps_taken: int
    final_temperature: float
    best_energy: float
    corrections_applied: int
    reheats_applied: int
    history: list | None = None   # list of (step, energy, best_energy, T) if track_history=True


class PBitFactorizer:
    CONNECTIVITY_MODES = ("none", "von4", "hex6", "moore8", "full")

    def __init__(self, N: int, redundancy: int = 3, seed: int | None = None,
                 connectivity: str = "moore8", remote_k: int = 0,
                 remote_weight: float = 0.3, ec_enabled: bool = True):
        if N < 4:
            raise ValueError("N must be a semiprime >= 4")
        if connectivity not in self.CONNECTIVITY_MODES:
            raise ValueError(f"connectivity must be one of {self.CONNECTIVITY_MODES}")

        self.N = N
        self.L = max(4, ceil(log2(N)))            # square lattice side, per spec
        self.n_factor_bits = ceil(self.L / 2) + 1  # bits allotted to each candidate factor
        self.redundancy = redundancy
        self.connectivity = connectivity
        self.remote_k = remote_k
        self.remote_weight = remote_weight
        self.ec_enabled = ec_enabled   # toggles checkpoint/rollback + stall-reheat (layer 2 EC)
        self.rng = np.random.default_rng(seed)

        # physical lattice: L x L logical sites, each with `redundancy` physical p-bits
        self.lattice = self.rng.integers(0, 2, size=(self.L, self.L, redundancy)).astype(np.int8)

        self.neighbors = self._build_neighbor_list()  # entanglement topology + weights
        self.best_state = self.lattice.copy()
        self.best_energy = np.inf
        self.corrections_applied = 0
        self.reheats_applied = 0

    # ---------- entanglement topology ----------
    def _local_offsets(self, i, j):
        if self.connectivity == "none":
            return []   # no lattice entanglement at all -- isolates the mean-field feedback alone
        if self.connectivity == "von4":
            return [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if self.connectivity == "moore8":
            return [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)]
        if self.connectivity == "hex6":
            # offset-hex scheme (odd-row offset), 6 neighbors per site
            if i % 2 == 0:
                return [(-1, -1), (-1, 0), (1, -1), (1, 0), (0, -1), (0, 1)]
            else:
                return [(-1, 0), (-1, 1), (1, 0), (1, 1), (0, -1), (0, 1)]
        raise ValueError(f"unhandled local connectivity {self.connectivity}")

    def _build_neighbor_list(self):
        L = self.L
        nbrs = {}
        all_sites = [(x, y) for x in range(L) for y in range(L)]

        for i in range(L):
            for j in range(L):
                lst = []
                if self.connectivity == "full":
                    for (ni, nj) in all_sites:
                        if (ni, nj) == (i, j):
                            continue
                        d = abs(ni - i) + abs(nj - j)
                        lst.append((ni, nj, 1.0 / d))
                else:
                    for di, dj in self._local_offsets(i, j):
                        ni, nj = i + di, j + dj
                        if 0 <= ni < L and 0 <= nj < L:
                            w = 1.0 / (abs(di) + abs(dj))
                            lst.append((ni, nj, w))

                # remote / small-world links: random distant sites, weaker weight
                if self.remote_k > 0:
                    local_set = {(ni, nj) for ni, nj, _ in lst} | {(i, j)}
                    candidates = [s for s in all_sites if s not in local_set]
                    if candidates:
                        k = min(self.remote_k, len(candidates))
                        idxs = self.rng.choice(len(candidates), size=k, replace=False)
                        for idx in idxs:
                            ni, nj = candidates[idx]
                            lst.append((ni, nj, self.remote_weight))

                nbrs[(i, j)] = lst
        return nbrs

    # ---------- decode / error correction layer 1 ----------
    def _majority(self, physical_bits: np.ndarray) -> int:
        return int(physical_bits.sum() * 2 >= self.redundancy)

    def logical_grid(self) -> np.ndarray:
        L = self.L
        return np.array([[self._majority(self.lattice[i, j]) for j in range(L)] for i in range(L)])

    def decode(self):
        grid = self.logical_grid()
        flat = grid.flatten()
        a_bits = flat[: self.n_factor_bits]
        b_bits = flat[self.n_factor_bits: 2 * self.n_factor_bits]
        a = int("".join(map(str, a_bits)), 2) or 1
        b = int("".join(map(str, b_bits)), 2) or 1
        return a, b, grid

    def energy(self) -> float:
        a, b, _ = self.decode()
        return float((a * b - self.N) ** 2)

    # ---------- p-bit dynamics ----------
    def _local_field(self, i: int, j: int, grid: np.ndarray, mismatch_sign: float) -> float:
        h = 0.0
        for ni, nj, w in self.neighbors[(i, j)]:
            h += w * (2 * grid[ni, nj] - 1)   # entanglement pull toward neighbor consensus
        h += mismatch_sign                     # mean-field feedback from multiplication-mismatch energy
        return h

    def _step(self, T: float):
        grid = self.logical_grid()
        a, b, _ = self.decode()
        mismatch = a * b - self.N
        mismatch_sign = -np.sign(mismatch) * min(abs(mismatch) / max(self.N, 1), 1.0) * 2.0

        i = self.rng.integers(0, self.L)
        j = self.rng.integers(0, self.L)
        k = self.rng.integers(0, self.redundancy)

        h = self._local_field(i, j, grid, mismatch_sign)
        exponent = np.clip(-2.0 * h / max(T, 1e-6), -60.0, 60.0)  # avoid exp() overflow at low T / high h
        p1 = 1.0 / (1.0 + np.exp(exponent))
        self.lattice[i, j, k] = 1 if self.rng.random() < p1 else 0

    # ---------- error correction layer 2: checkpoint/rollback ----------
    def _checkpoint_correct(self, slack: float = 1.5):
        e = self.energy()
        improved = e < self.best_energy
        if improved:
            self.best_energy = e
            self.best_state = self.lattice.copy()
        elif self.best_energy < np.inf and e > self.best_energy * slack:
            self.lattice = self.best_state.copy()
            self.corrections_applied += 1
        return improved

    # ---------- main evolution loop ----------
    def anneal(self, steps=20000, T0=6.0, T_min=0.05, check_every=25, ec_every=40,
               stall_patience=8, reheat_factor=2.5, reheat_duration=150,
               track_history=False) -> AnnealResult:
        reheat_until = -1
        stall_counter = 0
        history = [] if track_history else None

        for step in range(1, steps + 1):
            base_T = T0 * (T_min / T0) ** (step / steps)   # geometric cooling ("temperature" evolution)
            if step <= reheat_until:
                T = max(base_T, T0 * 0.6)   # temporarily hotter to escape a stuck local minimum
            else:
                T = base_T

            self._step(T)

            if step % ec_every == 0:
                if self.ec_enabled:
                    improved = self._checkpoint_correct()
                    if improved:
                        stall_counter = 0
                    else:
                        stall_counter += 1
                        if stall_counter >= stall_patience and step > reheat_until:
                            reheat_until = step + reheat_duration
                            self.reheats_applied += 1
                            stall_counter = 0
                else:
                    # EC disabled: still track best-known energy for reporting, but never
                    # roll back a corrupted/worse state and never reheat on stall.
                    e = self.energy()
                    if e < self.best_energy:
                        self.best_energy = e

            if step % check_every == 0:
                a, b, _ = self.decode()
                cur_e = float((a * b - self.N) ** 2)
                if track_history:
                    history.append((step, cur_e, self.best_energy, T))
                for cand in {gcd(a, self.N), gcd(b, self.N), a, b}:
                    if 1 < cand < self.N and self.N % cand == 0:
                        return AnnealResult((cand, self.N // cand), step, T,
                                             self.best_energy, self.corrections_applied,
                                             self.reheats_applied, history)

        if self.ec_enabled:
            self._checkpoint_correct()
        else:
            self.best_energy = min(self.best_energy, self.energy())
        a, b, _ = self.decode()
        g = gcd(a, self.N)
        factors = (g, self.N // g) if 1 < g < self.N else None
        return AnnealResult(factors, steps, T_min, self.best_energy,
                             self.corrections_applied, self.reheats_applied, history)


# =====================================================================
# Classical baselines -- essential comparison points the p-bit network
# needs to beat (or at least be compared against) to mean anything.
# "Steps" here = elementary trial/candidate checks, the natural analogue
# of a p-bit "step" for a fair apples-to-apples count.
# =====================================================================

def trial_division_baseline(N: int):
    """Return (factors, steps) where steps = number of odd divisor checks tried."""
    if N % 2 == 0:
        return (2, N // 2), 1
    d = 3
    steps = 0
    limit = int(N ** 0.5) + 1
    while d <= limit:
        steps += 1
        if N % d == 0:
            return (d, N // d), steps
        d += 2
    return None, steps


def fermat_baseline(N: int):
    """Fermat's factorization: N = a^2 - b^2 = (a-b)(a+b). steps = number of a's tried."""
    import math
    a = math.isqrt(N)
    if a * a < N:
        a += 1
    steps = 0
    while True:
        steps += 1
        b2 = a * a - N
        b = math.isqrt(b2)
        if b * b == b2:
            p, q = a - b, a + b
            if p > 1:
                return (p, q), steps
        a += 1
        if steps > 10 * (int(N ** 0.5) + 10):   # safety cutoff for pathological N
            return None, steps


if __name__ == "__main__":
    import time

    tests = [15, 91, 143, 899, 3127]
    for mode in ("von4", "hex6", "moore8", "full"):
        print(f"--- connectivity={mode} ---")
        for N in tests:
            pf = PBitFactorizer(N, redundancy=3, seed=42, connectivity=mode, remote_k=2)
            t0 = time.time()
            result = pf.anneal(steps=30000)
            dt = time.time() - t0
            print(f"N={N:5d}  L={pf.L:2d}  factors={result.factors}  "
                  f"steps={result.steps_taken:5d}  T_final={result.final_temperature:.3f}  "
                  f"best_E={result.best_energy:.1f}  EC_rollbacks={result.corrections_applied}  "
                  f"reheats={result.reheats_applied}  time={dt:.2f}s")
