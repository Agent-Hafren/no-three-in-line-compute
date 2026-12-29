# Notebook solver v8 exact incremental (A.Rabbit), sent 2026-12-28 17:03 MST.
# Verbatim except njit fallback fix.
import math
import time
import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        def decorator(func):
            return func
        return decorator

@njit(fastmath=True)
def _gcd(a: int, b: int) -> int:
    while b != 0:
        a, b = b, a % b
    return a

@njit
def stamp_full_line_rays_jit(x: int, y: int, pts_x: np.ndarray, pts_y: np.ndarray,
                             count: int, n: int, pair_ray_board: np.ndarray, delta: int):
    for i in range(count):
        qx = pts_x[i]
        qy = pts_y[i]
        if qx == x and qy == y:
            continue
        dx = qx - x
        dy = qy - y
        adx = -dx if dx < 0 else dx
        ady = -dy if dy < 0 else dy
        g = _gcd(adx, ady)
        sx = dx // g
        sy = dy // g
        pair_ray_board[x, y] += delta
        cx = x + sx
        cy = y + sy
        while 0 <= cx < n and 0 <= cy < n:
            pair_ray_board[cx, cy] += delta
            cx += sx
            cy += sy
        cx = x - sx
        cy = y - sy
        while 0 <= cx < n and 0 <= cy < n:
            pair_ray_board[cx, cy] += delta
            cx -= sx
            cy -= sy

@njit
def exact_total_triples_jit(pts_x: np.ndarray, pts_y: np.ndarray, k: int,
                            pair_ray_board: np.ndarray) -> int:
    total_triple_endpoints = 0
    km1 = k - 1
    for i in range(k):
        pt_t = pair_ray_board[pts_x[i], pts_y[i]] - km1
        total_triple_endpoints += pt_t
    return total_triple_endpoints // 3

@njit
def select_best_cell_full_board_jit(
    n: int, pair_ray_board: np.ndarray, occupied: np.ndarray,
    tabu_until: np.ndarray, iter_num: int,
    cur_triples: int, old_loss: int, best_triples: int,
    old_x: int, old_y: int, seed_int: int, use_cold_sa: bool = False, temp: float = 0.22
) -> tuple[int, int, int]:
    best_nx = -1
    best_ny = -1
    best_delta = 1_000_000_000
    tie_count = 0
    sa_nx = -1
    sa_ny = -1
    sa_tie = 0
    rng = seed_int & 0x7FFFFFFF
    for x in range(n):
        for y in range(n):
            if occupied[x, y] != 0:
                continue
            if x == old_x and y == old_y:
                continue
            new_gain = pair_ray_board[x, y]
            delta = new_gain - old_loss
            if tabu_until[x, y] > iter_num and (cur_triples + delta >= best_triples):
                continue
            if delta < best_delta:
                best_delta = delta
                best_nx = x
                best_ny = y
                tie_count = 1
            elif delta == best_delta:
                tie_count += 1
                rng = (rng * 1103515245 + 12345) & 0x7FFFFFFF
                if (rng % tie_count) == 0:
                    best_nx = x
                    best_ny = y
            if use_cold_sa and delta == 1:
                sa_tie += 1
                rng = (rng * 1103515245 + 12345) & 0x7FFFFFFF
                if (rng % sa_tie) == 0:
                    sa_nx = x
                    sa_ny = y
    if best_nx >= 0 and best_delta <= 0:
        return best_nx, best_ny, best_delta
    if use_cold_sa and sa_nx >= 0 and temp > 1e-5:
        rng = (rng * 1103515245 + 12345) & 0x7FFFFFFF
        if rng / 2147483647.0 < math.exp(-1.0 / temp):
            return sa_nx, sa_ny, 1
    return best_nx, best_ny, best_delta

class ExactIncrementalTripleSolver:
    def __init__(self, n: int, target_k: int, seed: float = 0.314159265):
        self.n = n
        self.k = target_k
        self.z = seed
        self.r = 3.76
        self.pts_x = np.zeros(target_k, dtype=np.int64)
        self.pts_y = np.zeros(target_k, dtype=np.int64)
        self.pair_ray_board = np.zeros((n, n), dtype=np.int32)
        self.occupied = np.zeros((n, n), dtype=np.int8)
        self.tabu_until = np.zeros((n, n), dtype=np.int32)
        self.iter_num = 0

    def step_chaos(self) -> float:
        self.z = self.r * self.z * (1.0 - self.z)
        if self.z <= 1e-9 or self.z >= 1.0 - 1e-9:
            self.z = 0.418273645
        return self.z

    def _add_point_at_slot(self, slot: int, x: int, y: int, active_count: int):
        stamp_full_line_rays_jit(x, y, self.pts_x, self.pts_y, active_count, self.n, self.pair_ray_board, 1)
        self.pts_x[slot] = x
        self.pts_y[slot] = y
        self.occupied[x, y] = 1

    def _remove_point_at_slot(self, slot: int) -> tuple[int, int]:
        rx = int(self.pts_x[slot])
        ry = int(self.pts_y[slot])
        last = self.k - 1
        self.pts_x[slot] = self.pts_x[last]
        self.pts_y[slot] = self.pts_y[last]
        self.occupied[rx, ry] = 0
        stamp_full_line_rays_jit(rx, ry, self.pts_x, self.pts_y, last, self.n, self.pair_ray_board, -1)
        return rx, ry

    def initialize_state(self, base_1_indexed=None):
        self.pair_ray_board.fill(0)
        self.occupied.fill(0)
        self.tabu_until.fill(0)
        filled = 0
        if base_1_indexed:
            for x1, y1 in base_1_indexed[:self.k]:
                x, y = x1 - 1, y1 - 1
                if 0 <= x < self.n and 0 <= y < self.n and self.occupied[x, y] == 0:
                    self._add_point_at_slot(filled, x, y, filled)
                    filled += 1
        while filled < self.k:
            best_x, best_y = -1, -1
            best_val = 1_000_000_000
            ties = 0
            for x in range(self.n):
                for y in range(self.n):
                    if self.occupied[x, y] != 0:
                        continue
                    v = int(self.pair_ray_board[x, y])
                    if v < best_val:
                        best_val = v
                        best_x, best_y = x, y
                        ties = 1
                    elif v == best_val:
                        ties += 1
                        if int(self.step_chaos() * ties) == 0:
                            best_x, best_y = x, y
            self._add_point_at_slot(filled, best_x, best_y, filled)
            filled += 1

    def solve(self, time_budget_sec: float = 45.0,
              base_1_indexed=None, arm: str = 'greedy_tabu') -> tuple[int, list[list[int]]]:
        deadline = time.monotonic() + time_budget_sec
        self.initialize_state(base_1_indexed)
        cur_triples = exact_total_triples_jit(self.pts_x, self.pts_y, self.k, self.pair_ray_board)
        best_triples = cur_triples
        best_x = self.pts_x.copy()
        best_y = self.pts_y.copy()
        tabu_tenure = max(14, self.k // 3)
        stagnant = 0
        use_cold_sa = (arm == 'cold_sa')
        stagnant_limit = 6000 if use_cold_sa else 3500
        temp = 0.22
        while time.monotonic() < deadline and best_triples > 0:
            self.iter_num += 1
            km1 = self.k - 1
            pt_losses = self.pair_ray_board[self.pts_x, self.pts_y] - km1
            conflicting = np.where(pt_losses > 0)[0]
            if len(conflicting) == 0:
                break
            if self.step_chaos() < 0.80:
                pick_idx = int(conflicting[int(self.step_chaos() * len(conflicting))])
                for _ in range(3):
                    cand = int(conflicting[int(self.step_chaos() * len(conflicting))])
                    if pt_losses[cand] > pt_losses[pick_idx]:
                        pick_idx = cand
            else:
                pick_idx = int(self.step_chaos() * self.k)
            old_loss = int(pt_losses[pick_idx])
            old_x, old_y = self._remove_point_at_slot(pick_idx)
            seed_int = int(self.step_chaos() * 2_000_000_000)
            best_nx, best_ny, best_delta = select_best_cell_full_board_jit(
                self.n, self.pair_ray_board, self.occupied,
                self.tabu_until, self.iter_num,
                cur_triples, old_loss, best_triples,
                old_x, old_y, seed_int, use_cold_sa, temp
            )
            if best_nx >= 0:
                self._add_point_at_slot(self.k - 1, best_nx, best_ny, self.k - 1)
                self.tabu_until[old_x, old_y] = self.iter_num + tabu_tenure
                cur_triples = exact_total_triples_jit(self.pts_x, self.pts_y, self.k, self.pair_ray_board)
                if cur_triples < best_triples:
                    best_triples = cur_triples
                    best_x[:] = self.pts_x
                    best_y[:] = self.pts_y
                    stagnant = 0
                    self.r = max(3.62, self.r - 0.02)
                else:
                    stagnant += 1
                    self.r = min(3.99, self.r + 0.004)
            else:
                self._add_point_at_slot(self.k - 1, old_x, old_y, self.k - 1)
                stagnant += 1
            if use_cold_sa:
                temp = max(0.04, temp * 0.9994)
            if stagnant >= stagnant_limit:
                self.pair_ray_board.fill(0)
                self.occupied.fill(0)
                for i in range(self.k):
                    self._add_point_at_slot(i, int(best_x[i]), int(best_y[i]), i)
                for _ in range(2):
                    r_slot = int(self.step_chaos() * self.k)
                    rx, ry = self._remove_point_at_slot(r_slot)
                    for _ in range(30):
                        nx = int(self.step_chaos() * self.n)
                        ny = int(self.step_chaos() * self.n)
                        if self.occupied[nx, ny] == 0:
                            self._add_point_at_slot(self.k - 1, nx, ny, self.k - 1)
                            break
                    else:
                        self._add_point_at_slot(self.k - 1, rx, ry, self.k - 1)
                cur_triples = exact_total_triples_jit(self.pts_x, self.pts_y, self.k, self.pair_ray_board)
                if use_cold_sa:
                    temp = 0.22
                stagnant = 0
        res = sorted([[int(best_x[i]) + 1, int(best_y[i]) + 1] for i in range(self.k)])
        return best_triples, res
