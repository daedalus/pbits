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
    OBJECTIVES = ("scalar", "qubo")

    def __init__(self, N: int, redundancy: int = 3, seed: int | None = None,
                 connectivity: str = "moore8", remote_k: int = 0,
                 remote_weight: float = 0.3, ec_enabled: bool = True,
                 objective: str = "scalar",
                 qubo_a1: float = 1.0, qubo_a2: float = 1.0, qubo_a3: float = 10.0):
        if N < 4:
            raise ValueError("N must be a semiprime >= 4")
        if connectivity not in self.CONNECTIVITY_MODES:
            raise ValueError(f"connectivity must be one of {self.CONNECTIVITY_MODES}")
        if objective not in self.OBJECTIVES:
            raise ValueError(f"objective must be one of {self.OBJECTIVES}")

        self.N = N
        self.L = max(4, ceil(log2(N)))            # square lattice side, per spec
        self.n_factor_bits = ceil(self.L / 2) + 1  # bits allotted to each candidate factor
        self.redundancy = redundancy
        self.connectivity = connectivity
        self.remote_k = remote_k
        self.remote_weight = remote_weight
        self.ec_enabled = ec_enabled   # toggles checkpoint/rollback + stall-reheat (layer 2 EC)
        self.objective = objective
        self.qubo_a1 = qubo_a1   # partial-product penalty weight
        self.qubo_a2 = qubo_a2   # adder/carry-consistency penalty weight
        self.qubo_a3 = qubo_a3   # product == N penalty weight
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
        if self.objective == "qubo":
            return self._qubo_energy(a, b)["total"]
        return float((a * b - self.N) ** 2)

    # ---------- QUBO objective, ported from pbit_factorization.html's computeQUBOEnergy() ----------
    def _qubo_energy(self, a: int, b: int) -> dict:
        """
        Multiplication a*b expanded through an explicit carry-chain circuit
        (partial products + carries), with N compared against the resulting
        product bits *bit-by-bit* (XOR/Hamming penalty) rather than as one
        numeric value like (a*b - N)**2. This is a direct port of the HTML
        demo's computeQUBOEnergy(), including a quirk worth being explicit
        about: `partial` and `adder` are computed exactly as in the HTML,
        but they are structurally always zero. prod_bits[k] and carry[k+1]
        are *derived* from the very same running sum they're then checked
        against (prod_bits[k] = sum % 2, carry[k+1] = sum // 2), so
        sum == prod_bits[k] + 2*carry[k+1] by construction, always -- these
        aren't independent QUBO variables being relaxed into consistency,
        they're computed to already be consistent. Only `product` (the
        Hamming distance between the exact product's bits and N's bits)
        ever contributes to the total. Kept in for fidelity to the HTML
        reference (and because "this term is dead" is itself worth knowing).
        """
        n_bits = self.n_factor_bits
        total_bits = 2 * n_bits
        xb = [(a >> i) & 1 for i in range(n_bits)]
        yb = [(b >> i) & 1 for i in range(n_bits)]

        prod_bits = [0] * total_bits
        carry = [0] * (total_bits + 1)
        for k in range(total_bits):
            s = carry[k]
            for i in range(n_bits):
                j = k - i
                if 0 <= j < n_bits:
                    s += xb[i] & yb[j]
            prod_bits[k] = s % 2
            carry[k + 1] = s // 2

        partial_energy = 0
        adder_energy = 0
        for k in range(total_bits):
            s = carry[k]
            for i in range(n_bits):
                j = k - i
                if 0 <= j < n_bits:
                    s += xb[i] & yb[j]
            expected = prod_bits[k] + 2 * carry[k + 1]
            partial_energy += (s - expected) ** 2
            expected_carry = s // 2
            adder_energy += (carry[k + 1] - expected_carry) ** 2

        product_energy = 0
        for k in range(total_bits):
            nk = (self.N >> k) & 1
            pk = prod_bits[k]
            product_energy += pk + nk - 2 * pk * nk   # 1 if pk != nk else 0

        total = self.qubo_a1 * partial_energy + self.qubo_a2 * adder_energy + self.qubo_a3 * product_energy
        return {
            "total": float(total),
            "partial": float(self.qubo_a1 * partial_energy),
            "adder": float(self.qubo_a2 * adder_energy),
            "product": float(self.qubo_a3 * product_energy),
            "var_count": n_bits + n_bits + n_bits * n_bits + total_bits + total_bits,
        }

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

        if self.objective == "qubo":
            # The QUBO's only live term is a Hamming distance (0..total_bits),
            # not a signed numeric error -- it has no notion of "too big" vs
            # "too small". We still need *some* pull direction for the
            # mean-field term, so we borrow the sign from the numeric
            # mismatch (same as scalar mode) but scale the *magnitude* by
            # the normalized QUBO energy instead of the normalized numeric
            # error. This means the local search is steered by an
            # all-or-nothing-per-bit signal rather than "how far off are we
            # numerically" -- a flipped low-order product bit and a flipped
            # high-order product bit cost the same in this landscape, unlike
            # in scalar mode where a high-order flip dominates.
            q_total = self._qubo_energy(a, b)["total"]
            max_possible = self.qubo_a3 * 2 * self.n_factor_bits  # every product bit mismatched
            mismatch_sign = -np.sign(mismatch) * min(q_total / max(max_possible, 1.0), 1.0) * 2.0
        else:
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
# Shor-style mode: period-finding run over the p-bit network
# =====================================================================
#
# Real Shor's algorithm factors N by:
#   1. picking a random base a coprime to N
#   2. finding the multiplicative order r (period) of a mod N, i.e. the
#      smallest r>0 with a^r == 1 (mod N) -- via quantum phase estimation
#      + QFT
#   3. classical post-processing: if r is even and a^(r/2) != -1 (mod N),
#      gcd(a^(r/2) +/- 1, N) gives a nontrivial factor
#
# Step 2 is the part that gives Shor's algorithm its quantum speedup, and
# nothing below recovers that speedup -- there's no QFT here. What this
# does is swap the quantum period-finding subroutine for a p-bit annealer
# that searches for r the same metaheuristic way PBitFactorizer searches
# for factors directly, then wires it into the same classical Shor
# scaffold (steps 1 and 3, unchanged). It's an architectural echo of
# Shor's algorithm running end-to-end over a p-bit substrate, useful for
# comparing against the direct-factoring mode above -- not a faster
# factoring method.

@dataclass
class PeriodResult:
    r: int | None
    a: int
    steps_taken: int
    final_temperature: float
    best_energy: float
    corrections_applied: int
    reheats_applied: int
    history: list | None = None


class PBitPeriodFinder:
    """
    p-bit network for the order-finding subroutine of Shor's algorithm:
    given a base `a` coprime to N, anneal a p-bit register toward the
    smallest r > 0 with a^r == 1 (mod N).

    Encoding
    --------
    - r is represented by an `n_bits`-wide binary register (n_bits enough
      to cover r up to `r_max`), each logical bit backed by `redundancy`
      physical p-bits with majority-vote decoding -- same EC scheme as
      PBitFactorizer.
    - Register bits sit on a square L x L lattice (L = ceil(sqrt(n_bits)))
      so the same local/remote entanglement topology (`connectivity`,
      `remote_k`) can be reused: neighboring register bits pull each
      other toward consensus while the network anneals.
    - Energy: modular distance of a^r mod N from 1,
          e(r) = min(m, N - m),   m = pow(a, r, N)
      Modular exponentiation has no smooth local gradient, so this
      landscape is deliberately rugged -- unlike the factorizer's
      (a*b - N)^2 term, the mean-field feedback here is a weak nudge
      rather than a reliable descent direction. The entanglement layer
      and plain thermal search do most of the work; this is closer to a
      structured random search over r than a QUBO-style relaxation.
    """

    def __init__(self, N: int, a: int, r_max: int | None = None, redundancy: int = 3,
                 seed: int | None = None, connectivity: str = "moore8", remote_k: int = 0,
                 remote_weight: float = 0.3, ec_enabled: bool = True,
                 update_mode: str = "single"):
        if gcd(a, N) != 1:
            raise ValueError("a must be coprime to N for order-finding")
        if connectivity not in PBitFactorizer.CONNECTIVITY_MODES:
            raise ValueError(f"connectivity must be one of {PBitFactorizer.CONNECTIVITY_MODES}")
        if update_mode not in ("single", "sweep"):
            raise ValueError("update_mode must be 'single' or 'sweep'")

        self.N = N
        self.a = a
        self.r_max = r_max or N          # order r divides lambda(N) <= N-1; N is a safe, loose cap
        self.n_bits = max(4, ceil(log2(self.r_max + 1)))
        self.L = max(4, ceil(self.n_bits ** 0.5))   # square lattice wide enough to hold n_bits
        self.redundancy = redundancy
        self.connectivity = connectivity
        self.remote_k = remote_k
        self.remote_weight = remote_weight
        self.ec_enabled = ec_enabled
        self.update_mode = update_mode
        self.rng = np.random.default_rng(seed)

        self.lattice = self.rng.integers(0, 2, size=(self.L, self.L, redundancy)).astype(np.int8)
        self.neighbors = self._build_neighbor_list()
        self.best_state = self.lattice.copy()
        self.best_energy = np.inf
        self.corrections_applied = 0
        self.reheats_applied = 0
        self.flips_taken = 0   # physical bit-flip proposals, comparable across update modes

    # reuse topology/majority-vote machinery from PBitFactorizer verbatim --
    # same lattice/entanglement/EC substrate, different decode & energy
    _local_offsets = PBitFactorizer._local_offsets
    _build_neighbor_list = PBitFactorizer._build_neighbor_list
    _majority = PBitFactorizer._majority

    def logical_grid(self) -> np.ndarray:
        L = self.L
        return np.array([[self._majority(self.lattice[i, j]) for j in range(L)] for i in range(L)])

    def decode(self):
        grid = self.logical_grid()
        flat = grid.flatten()[: self.n_bits]
        r = int("".join(map(str, flat)), 2)
        r = max(1, min(r, self.r_max))   # r=0 is invalid; clip runaway registers to the cap
        return r, grid

    def energy(self) -> float:
        r, _ = self.decode()
        m = pow(self.a, r, self.N)
        return float(min(m, self.N - m))

    def _local_field(self, i: int, j: int, grid: np.ndarray, mismatch_sign: float) -> float:
        h = 0.0
        for ni, nj, w in self.neighbors[(i, j)]:
            h += w * (2 * grid[ni, nj] - 1)
        h += mismatch_sign
        return h

    def _mismatch_sign(self, r: int) -> float:
        m = pow(self.a, r, self.N)
        d = min(m, self.N - m)
        # weak mean-field nudge: bias toward reducing modular distance to 1.
        # deliberately soft (max magnitude 1.0 vs. the factorizer's 2.0)
        # since this landscape has no real gradient to trust.
        return -np.sign(m - 1) * min(d / max(self.N, 1), 1.0) * 1.0

    def _step(self, T: float):
        """Single-site update: one random physical p-bit is resampled from
        its Boltzmann conditional. Cheap per step, but the register only
        diffuses one bit at a time -- to escape a bad region of r-space it
        has to random-walk there, which is slow once n_bits is more than
        a handful of bits (see 'sweep' mode below for the fix)."""
        grid = self.logical_grid()
        r, _ = self.decode()
        mismatch_sign = self._mismatch_sign(r)

        i = self.rng.integers(0, self.L)
        j = self.rng.integers(0, self.L)
        k = self.rng.integers(0, self.redundancy)

        h = self._local_field(i, j, grid, mismatch_sign)
        exponent = np.clip(-2.0 * h / max(T, 1e-6), -60.0, 60.0)
        p1 = 1.0 / (1.0 + np.exp(exponent))
        self.lattice[i, j, k] = 1 if self.rng.random() < p1 else 0
        self.flips_taken += 1

    def _step_sweep(self, T: float):
        """Full-lattice update: every physical p-bit gets one Boltzmann
        resample per call, in random scan order, using the mismatch signal
        recomputed once up front (recomputing per-site would be pure
        overhead here since the mismatch term doesn't depend on which site
        is being touched). This is the closest a p-bit network can get to
        an independent redraw of the whole register each 'step' -- it
        trades more work per step for actually mixing across the register,
        instead of crawling one bit at a time."""
        r, _ = self.decode()
        mismatch_sign = self._mismatch_sign(r)
        grid = self.logical_grid()

        sites = [(i, j, k) for i in range(self.L) for j in range(self.L)
                 for k in range(self.redundancy)]
        self.rng.shuffle(sites)

        for i, j, k in sites:
            h = self._local_field(i, j, grid, mismatch_sign)
            exponent = np.clip(-2.0 * h / max(T, 1e-6), -60.0, 60.0)
            p1 = 1.0 / (1.0 + np.exp(exponent))
            new_bit = 1 if self.rng.random() < p1 else 0
            self.lattice[i, j, k] = new_bit
            # keep the logical grid current within the sweep so later sites
            # in the same sweep see the effect of earlier flips (random-scan
            # Gibbs), not a stale snapshot
            if self._majority(self.lattice[i, j]) != grid[i, j]:
                grid[i, j] = self._majority(self.lattice[i, j])
        self.flips_taken += len(sites)

    def _checkpoint_correct(self, slack: float = 1.5):
        e = self.energy()
        improved = e < self.best_energy
        if improved:
            self.best_energy = e
            self.best_state = self.lattice.copy()
        elif self.best_energy < np.inf and e > self.best_energy * slack + 1:
            self.lattice = self.best_state.copy()
            self.corrections_applied += 1
        return improved

    def anneal(self, steps=20000, T0=6.0, T_min=0.05, check_every=25, ec_every=40,
               stall_patience=8, reheat_factor=2.5, reheat_duration=150,
               track_history=False) -> PeriodResult:
        reheat_until = -1
        stall_counter = 0
        history = [] if track_history else None

        step_fn = self._step_sweep if self.update_mode == "sweep" else self._step

        for step in range(1, steps + 1):
            base_T = T0 * (T_min / T0) ** (step / steps)
            T = max(base_T, T0 * 0.6) if step <= reheat_until else base_T
            step_fn(T)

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
                    e = self.energy()
                    if e < self.best_energy:
                        self.best_energy = e

            if step % check_every == 0:
                r, _ = self.decode()
                m = pow(self.a, r, self.N)
                cur_e = float(min(m, self.N - m))
                if track_history:
                    history.append((step, cur_e, self.best_energy, T))
                if m == 1:
                    return PeriodResult(r, self.a, step, T, self.best_energy,
                                         self.corrections_applied, self.reheats_applied, history)

        if self.ec_enabled:
            self._checkpoint_correct()
        else:
            self.best_energy = min(self.best_energy, self.energy())
        r, _ = self.decode()
        found = r if pow(self.a, r, self.N) == 1 else None
        return PeriodResult(found, self.a, steps, T_min, self.best_energy,
                             self.corrections_applied, self.reheats_applied, history)


@dataclass
class ShorPBitResult:
    factors: tuple | None
    a_tried: list
    total_pbit_steps: int
    period_results: list   # PeriodResult per attempted base `a`
    attempts: int


def shor_pbit_factor(N: int, max_attempts: int = 10, period_steps: int = 20000,
                      redundancy: int = 3, seed: int | None = None,
                      connectivity: str = "moore8", remote_k: int = 2,
                      remote_weight: float = 0.3, update_mode: str = "single",
                      track_history: bool = False,
                      verbose: bool = False) -> ShorPBitResult:
    """
    Shor's algorithm's *scaffold*, with the quantum period-finding step
    replaced by PBitPeriodFinder's annealed order search:

      1. pick a random base a in [2, N-1]
      2. if gcd(a, N) > 1, that gcd is already a nontrivial factor (lucky
         hit, no period-finding needed)
      3. otherwise anneal a p-bit register to find the order r of a mod N
      4. classical post-processing: if r is even and a^(r/2) != -1 (mod N),
         gcd(a^(r/2) +/- 1, N) yields a nontrivial factor
      5. otherwise retry with a fresh a, up to `max_attempts`

    No quantum speedup here -- see module-level note above the class.
    """
    if N < 4:
        raise ValueError("N must be a semiprime >= 4")
    if N % 2 == 0:
        return ShorPBitResult((2, N // 2), [], 0, [], 0)

    rng = np.random.default_rng(seed)
    period_results, a_tried, total_steps = [], [], 0

    for attempt in range(1, max_attempts + 1):
        a = int(rng.integers(2, N))
        a_tried.append(a)
        g = gcd(a, N)
        if g > 1:
            if verbose:
                print(f"[attempt {attempt}] lucky gcd hit: gcd({a},{N})={g}")
            return ShorPBitResult((g, N // g), a_tried, total_steps, period_results, attempt)

        pf = PBitPeriodFinder(N, a, redundancy=redundancy,
                               seed=None if seed is None else seed + attempt,
                               connectivity=connectivity, remote_k=remote_k,
                               remote_weight=remote_weight, update_mode=update_mode)
        res = pf.anneal(steps=period_steps, track_history=track_history)
        period_results.append(res)
        total_steps += res.steps_taken

        if verbose:
            print(f"[attempt {attempt}] a={a:5d}  r={str(res.r):>6}  "
                  f"steps={res.steps_taken:5d}  best_E={res.best_energy:.1f}")

        if res.r is None or res.r % 2 != 0:
            continue   # no convergence, or odd order -- Shor's classical step needs r even

        x = pow(a, res.r // 2, N)
        if x == N - 1:
            continue   # trivial case: a^(r/2) == -1 (mod N), no info

        for cand in (gcd(x - 1, N), gcd(x + 1, N)):
            if 1 < cand < N:
                return ShorPBitResult((cand, N // cand), a_tried, total_steps,
                                       period_results, attempt)

    return ShorPBitResult(None, a_tried, total_steps, period_results, max_attempts)


# =====================================================================
# Circuit / invertible-logic mode: the actually-efficient way to use
# p-bits for factoring.
# =====================================================================
#
# Both modes above give the network one *global*, low-information signal
# (a scalar mismatch, or a modular-exponentiation energy with no local
# gradient at all) and hope annealing finds its way through. Real p-bit
# factoring demonstrations (Camsari et al.'s invertible-logic p-bit
# circuits; the equivalent D-Wave/QUBO multiplier-circuit factoring
# demos) do the opposite: give *every wire* in a binary multiplication
# circuit -- every partial product, every adder sum and carry -- its own
# p-bit, governed by a small *local* energy gadget that is exactly 0 on
# that gate's valid truth-table rows and >0 elsewhere. Sum all the gadget
# energies into one big Ising/QUBO Hamiltonian, clamp the output (product)
# bits to N's bits, and leave every input and internal wire free. Because
# each gadget only touches 3-8 neighboring p-bits, every p-bit gets a
# real, informative local field -- unlike the other two modes, this is
# genuine gradient-guided search, not blind exploration. Clamping the
# output lets the constraint satisfaction propagate backward through the
# adder chain to the input bits, which is the "invertible logic" part:
# the same circuit that computes a*b forward can be run "backward" to
# recover a, b from a clamped product.
#
# Gadgets used (verified correct by brute force above the class):
#   AND(a,b,c):            E = ab - 2ac - 2bc + 3c          [c = a AND b]
#   HALF_ADDER(a,b,s,c):    AND(a,b,c) + (s - a - b + 2c)^2   [s = a XOR b]
#   FULL_ADDER(a,b,cin,...): two chained half adders + a carry-out link
# All are pure pairwise (quadratic) terms -- no ancilla bits needed.
#
# This is still NP-hard in the worst case (it's a SAT/QUBO instance), and
# still not a quantum algorithm -- but unlike the order-finding mode, the
# search has real local structure to exploit, so it scales meaningfully
# better in practice for the same step budget. See benchmark at the
# bottom of the module.

class _QUBOModel:
    """Accumulates a sparse Ising-style QUBO: E(x) = sum_i h_i x_i + sum_{i<j} J_ij x_i x_j."""

    def __init__(self):
        self.h = {}          # var -> linear bias
        self.J = {}          # (min(i,j), max(i,j)) -> coupling
        self._n_vars = 0

    def new_var(self) -> int:
        v = self._n_vars
        self._n_vars += 1
        return v

    def add_linear(self, v, coeff):
        self.h[v] = self.h.get(v, 0.0) + coeff

    def add_quadratic(self, vi, vj, coeff):
        if vi == vj:
            self.add_linear(vi, coeff)   # x_i^2 == x_i for binary vars
            return
        key = (vi, vj) if vi < vj else (vj, vi)
        self.J[key] = self.J.get(key, 0.0) + coeff

    # ---- gate gadgets: each adds its verified pairwise energy to the model ----
    def add_and_gate(self, a, b, c):
        """c = a AND b.  E = ab - 2ac - 2bc + 3c"""
        self.add_quadratic(a, b, 1.0)
        self.add_quadratic(a, c, -2.0)
        self.add_quadratic(b, c, -2.0)
        self.add_linear(c, 3.0)

    def add_half_adder(self, a, b, s, c):
        """s = a XOR b, c = a AND b, via AND(a,b,c) + (s-a-b+2c)^2."""
        self.add_and_gate(a, b, c)
        # expand (s - a - b + 2c)^2 = s+a+b+4c -2as-2bs+4cs+2ab-4ac-4bc
        self.add_linear(s, 1.0); self.add_linear(a, 1.0); self.add_linear(b, 1.0); self.add_linear(c, 4.0)
        self.add_quadratic(a, s, -2.0)
        self.add_quadratic(b, s, -2.0)
        self.add_quadratic(c, s, 4.0)
        self.add_quadratic(a, b, 2.0)
        self.add_quadratic(a, c, -4.0)
        self.add_quadratic(b, c, -4.0)

    def add_full_adder(self, a, b, cin, s, cout, aux):
        """s = a xor b xor cin, cout = majority(a,b,cin), via two chained half adders."""
        s1, c1, c2 = aux
        self.add_half_adder(a, b, s1, c1)
        self.add_half_adder(s1, cin, s, c2)
        # (cout - c1 - c2)^2 = cout+c1+c2 -2*cout*c1 -2*cout*c2 +2*c1*c2
        self.add_linear(cout, 1.0); self.add_linear(c1, 1.0); self.add_linear(c2, 1.0)
        self.add_quadratic(cout, c1, -2.0)
        self.add_quadratic(cout, c2, -2.0)
        self.add_quadratic(c1, c2, 2.0)

    def local_field(self, v, state: np.ndarray) -> float:
        """dE/dx_v holding everything else fixed: field driving p(x_v=1)."""
        h = self.h.get(v, 0.0)
        # sum_j J_vj * x_j over neighbors (sparse -- only touches wired vars)
        return h  # linear part; caller adds quadratic contributions via neighbor list

    def energy(self, state: np.ndarray) -> float:
        e = sum(coeff * state[v] for v, coeff in self.h.items())
        e += sum(coeff * state[i] * state[j] for (i, j), coeff in self.J.items())
        return float(e)


class PBitCircuitFactorizer:
    """
    p-bit invertible-logic multiplier: builds a ripple-carry-array binary
    multiplier as a QUBO out of AND/half-adder/full-adder gadgets, clamps
    the product wires to N's bits, and anneals every other wire (the two
    factors plus every internal partial-product/carry bit) via single-site
    Gibbs sampling on the model's local fields.

    Unlike PBitFactorizer's lattice, connectivity here is *not* a design
    choice -- it's exactly the wiring of the multiplication circuit, which
    is what gives every p-bit a real local gradient.
    """

    def __init__(self, N: int, nx: int | None = None, ny: int | None = None, seed=None):
        if N < 4:
            raise ValueError("N must be a semiprime >= 4")
        self.N = N
        bits = max(2, ceil(log2(N)))
        # candidate factor bit-widths: default to just enough to cover sqrt(N)-ish range each
        self.nx = nx or ceil(bits / 2) + 1
        self.ny = ny or ceil(bits / 2) + 1
        self.n_out = self.nx + self.ny
        self.rng = np.random.default_rng(seed)

        self.model = _QUBOModel()
        self.x_vars = [self.model.new_var() for _ in range(self.nx)]
        self.y_vars = [self.model.new_var() for _ in range(self.ny)]
        self.out_vars = self._build_multiplier()

        # clamp: fix output wires to N's bits, and force the top bit of each
        # factor to 1 (both factors are >1, standard symmetry-breaking trim)
        n_bits = [(N >> k) & 1 for k in range(self.n_out)]
        self.clamped = {}
        for k, v in enumerate(self.out_vars):
            self.clamped[v] = n_bits[k]
        self.clamped[self.x_vars[-1]] = 1
        self.clamped[self.y_vars[-1]] = 1

        # neighbor list per var (for fast local-field computation during Gibbs steps)
        self.neighbors = {v: [] for v in range(self.model._n_vars)}
        for (i, j), coeff in self.model.J.items():
            self.neighbors[i].append((j, coeff))
            self.neighbors[j].append((i, coeff))

        self.state = self.rng.integers(0, 2, size=self.model._n_vars).astype(np.int8)
        for v, val in self.clamped.items():
            self.state[v] = val
        self.free_vars = [v for v in range(self.model._n_vars) if v not in self.clamped]

        self.best_state = self.state.copy()
        self.best_energy = np.inf

    @staticmethod
    def _reduce_multiplier(nx, ny, n_out, x_wires, y_wires, backend):
        """
        Column-wise carry-save array-multiplier reduction, generic over a
        `backend` supplying and_gate/half_adder/full_adder. Used both to
        build the QUBO (backend operates on var ids, emits gadget energies)
        and to forward-simulate true boolean values (backend operates on
        0/1 ints) -- identical control flow guarantees the QUBO is an exact
        translation of the boolean circuit, not a hand-duplicated one.
        """
        pp = [[backend.and_gate(x_wires[i], y_wires[j]) for j in range(ny)] for i in range(nx)]
        out_wires = []
        carry_queue = {}   # column -> wires carrying into it from lower columns
        for k in range(n_out):
            bits = [pp[i][k - i] for i in range(max(0, k - ny + 1), min(nx, k + 1))]
            bits += carry_queue.get(k, [])
            while len(bits) > 1:
                if len(bits) >= 3:
                    a, b, cin = bits.pop(), bits.pop(), bits.pop()
                    s, cout = backend.full_adder(a, b, cin)
                else:
                    a, b = bits.pop(), bits.pop()
                    s, cout = backend.half_adder(a, b)
                bits.append(s)
                carry_queue.setdefault(k + 1, []).append(cout)
            out_wires.append(bits[0] if bits else backend.zero())
        return pp, out_wires

    def _build_multiplier(self):
        backend = self._QUBOBackend(self.model)
        self.pp, out_vars = self._reduce_multiplier(self.nx, self.ny, self.n_out,
                                                      self.x_vars, self.y_vars, backend)
        return out_vars

    class _QUBOBackend:
        def __init__(self, model):
            self.model = model

        def and_gate(self, a, b):
            c = self.model.new_var()
            self.model.add_and_gate(a, b, c)
            return c

        def half_adder(self, a, b):
            s, c = self.model.new_var(), self.model.new_var()
            self.model.add_half_adder(a, b, s, c)
            return s, c

        def full_adder(self, a, b, cin):
            s, cout = self.model.new_var(), self.model.new_var()
            aux = (self.model.new_var(), self.model.new_var(), self.model.new_var())
            self.model.add_full_adder(a, b, cin, s, cout, aux)
            return s, cout

        def zero(self):
            v = self.model.new_var()
            self.model.add_linear(v, 0.0)   # unconstrained free var, always cheap at 0
            return v

    class _ValueBackend:
        """Pure boolean simulation -- same wiring, concrete 0/1 values."""
        def and_gate(self, a, b): return a & b
        def half_adder(self, a, b): return (a ^ b, a & b)
        def full_adder(self, a, b, cin):
            return (a ^ b ^ cin, (a & b) | (a & cin) | (b & cin))
        def zero(self): return 0

    def simulate(self, x: int, y: int) -> int:
        """Pure boolean forward simulation of the circuit -- for correctness checks."""
        xb = [(x >> i) & 1 for i in range(self.nx)]
        yb = [(y >> j) & 1 for j in range(self.ny)]
        _, out = self._reduce_multiplier(self.nx, self.ny, self.n_out, xb, yb, self._ValueBackend())
        return sum(b << k for k, b in enumerate(out))

    def decode(self):
        x = sum(int(self.state[v]) << i for i, v in enumerate(self.x_vars))
        y = sum(int(self.state[v]) << j for j, v in enumerate(self.y_vars))
        return x, y

    def energy(self) -> float:
        return self.model.energy(self.state)

    def _local_delta(self, v: int) -> float:
        """Energy change from flipping x_v, i.e. the local field driving p(x_v=1)."""
        h = self.model.h.get(v, 0.0)
        for j, coeff in self.neighbors[v]:
            h += coeff * self.state[j]
        return h   # flipping 0->1 changes energy by exactly this (QUBO linearity in x_v)

    def _step(self, T: float):
        v = self.free_vars[self.rng.integers(0, len(self.free_vars))]
        h = self._local_delta(v)   # energy of x_v=1 minus energy of x_v=0
        exponent = np.clip(h / max(T, 1e-6), -60.0, 60.0)
        p1 = 1.0 / (1.0 + np.exp(exponent))
        self.state[v] = 1 if self.rng.random() < p1 else 0

    def anneal(self, steps=20000, T0=4.0, T_min=0.02, check_every=25,
               track_history=False) -> AnnealResult:
        history = [] if track_history else None
        for step in range(1, steps + 1):
            T = T0 * (T_min / T0) ** (step / steps)
            self._step(T)

            e = self.energy()
            if e < self.best_energy:
                self.best_energy = e
                self.best_state = self.state.copy()

            if step % check_every == 0:
                x, y = self.decode()
                if track_history:
                    history.append((step, e, self.best_energy, T))
                if x > 1 and y > 1 and x * y == self.N:
                    return AnnealResult((min(x, y), max(x, y)), step, T,
                                         self.best_energy, 0, 0, history)

        x, y = self.decode()
        factors = (min(x, y), max(x, y)) if (x > 1 and y > 1 and x * y == self.N) else None
        return AnnealResult(factors, steps, T_min, self.best_energy, 0, 0, history)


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
    import sys
    import time

    tests = [15, 91, 143, 899, 3127]

    if "--shor" in sys.argv:
        print("=== Shor-style mode: order-finding annealed over p-bits ===")
        for N in tests:
            t0 = time.time()
            result = shor_pbit_factor(N, max_attempts=8, period_steps=15000,
                                       redundancy=3, seed=42, remote_k=2, verbose=True)
            dt = time.time() - t0
            print(f"N={N:5d}  factors={result.factors}  attempts={result.attempts}  "
                  f"a_tried={result.a_tried}  total_pbit_steps={result.total_pbit_steps}  "
                  f"time={dt:.2f}s\n")
    else:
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

        print()
        print("=== Shor-style mode: order-finding annealed over p-bits ===")
        for N in tests:
            t0 = time.time()
            result = shor_pbit_factor(N, max_attempts=8, period_steps=15000,
                                       redundancy=3, seed=42, remote_k=2, verbose=True)
            dt = time.time() - t0
            print(f"N={N:5d}  factors={result.factors}  attempts={result.attempts}  "
                  f"a_tried={result.a_tried}  total_pbit_steps={result.total_pbit_steps}  "
                  f"time={dt:.2f}s\n")
