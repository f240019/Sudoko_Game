from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Set, Tuple

Var = Tuple[int, int]
Dom = Dict[Var, Set[int]]
DIGS = set(range(1, 10))
REQ_BOARDS = ("easy.txt", "medium.txt", "hard.txt", "veryhard.txt")


@dataclass
class Stats:
    bt_calls: int = 0
    bt_fail: int = 0


class SudokuCSP:
    """Classic CSP model for Sudoku."""

    def __init__(self, grid: List[List[int]]) -> None:
        self.vars: List[Var] = [(r, c) for r in range(9) for c in range(9)]
        self.nbrs: Dict[Var, Set[Var]] = self._build_nbrs()
        self.dom: Dom = self._build_dom(grid)

    def _build_nbrs(self) -> Dict[Var, Set[Var]]:
        nbrs: Dict[Var, Set[Var]] = {}
        for r, c in self.vars:
            s: Set[Var] = set()

            for k in range(9):
                if k != c:
                    s.add((r, k))
                if k != r:
                    s.add((k, c))

            br = (r // 3) * 3
            bc = (c // 3) * 3
            for rr in range(br, br + 3):
                for cc in range(bc, bc + 3):
                    if (rr, cc) != (r, c):
                        s.add((rr, cc))

            nbrs[(r, c)] = s
        return nbrs

    def _build_dom(self, grid: List[List[int]]) -> Dom:
        if len(grid) != 9 or any(len(row) != 9 for row in grid):
            raise ValueError("Board must be 9x9.")

        dom: Dom = {}
        for r, c in self.vars:
            v = grid[r][c]
            if v == 0:
                used: Set[int] = set()
                used.update(grid[r][k] for k in range(9) if grid[r][k] != 0)
                used.update(grid[k][c] for k in range(9) if grid[k][c] != 0)

                br = (r // 3) * 3
                bc = (c // 3) * 3
                for rr in range(br, br + 3):
                    for cc in range(bc, bc + 3):
                        if grid[rr][cc] != 0:
                            used.add(grid[rr][cc])

                dom[(r, c)] = DIGS - used
                if not dom[(r, c)]:
                    raise ValueError(f"No legal value at row {r + 1}, col {c + 1}.")
            elif v in DIGS:
                dom[(r, c)] = {v}
            else:
                raise ValueError(f"Invalid value {v} at row {r + 1}, col {c + 1}.")

        # Validate that givens do not violate Sudoku constraints.
        for v in self.vars:
            if len(dom[v]) != 1:
                continue
            d = next(iter(dom[v]))
            for n in self.nbrs[v]:
                if len(dom[n]) == 1 and next(iter(dom[n])) == d:
                    raise ValueError("Invalid board: conflicting givens.")

        return dom

    def solve(self) -> Tuple[Optional[List[List[int]]], Stats]:
        st = Stats()
        dom = {v: set(vals) for v, vals in self.dom.items()}

        if not self.ac3(dom):
            return None, st

        ans = self._bt(dom, st)
        if ans is None:
            return None, st
        return self._dom_to_grid(ans), st

    def ac3(self, dom: Dom, q: Optional[Deque[Tuple[Var, Var]]] = None) -> bool:
        if q is None:
            q = deque((xi, xj) for xi in self.vars for xj in self.nbrs[xi])

        while q:
            xi, xj = q.popleft()
            if self._revise(dom, xi, xj):
                if not dom[xi]:
                    return False
                for xk in self.nbrs[xi]:
                    if xk != xj:
                        q.append((xk, xi))

        return True

    @staticmethod
    def _revise(dom: Dom, xi: Var, xj: Var) -> bool:
        # For Xi != Xj, a value in Xi is unsupported only when Xj is singleton with same value.
        if len(dom[xj]) != 1:
            return False

        bad = next(iter(dom[xj]))
        if bad not in dom[xi]:
            return False

        dom[xi] = {v for v in dom[xi] if v != bad}
        return True

    def _bt(self, dom: Dom, st: Stats) -> Optional[Dom]:
        st.bt_calls += 1

        if all(len(dom[v]) == 1 for v in self.vars):
            return dom

        x = self._pick_var(dom)

        for d in sorted(dom[x]):
            nd = {v: set(vals) for v, vals in dom.items()}
            nd[x] = {d}

            if self._fc_ac3(nd, x, d):
                out = self._bt(nd, st)
                if out is not None:
                    return out

        st.bt_fail += 1
        return None

    def _pick_var(self, dom: Dom) -> Var:
        # MRV heuristic with row/col tie-break.
        free = [v for v in self.vars if len(dom[v]) > 1]
        return min(free, key=lambda v: (len(dom[v]), v[0], v[1]))

    def _fc_ac3(self, dom: Dom, x: Var, d: int) -> bool:
        q: Deque[Tuple[Var, Var]] = deque()

        # Forward checking: remove assigned value from immediate neighbors.
        for n in self.nbrs[x]:
            if d in dom[n]:
                dom[n].remove(d)
                if not dom[n]:
                    return False
                # Domain of n changed, so every arc m -> n must be reconsidered.
                for m in self.nbrs[n]:
                    q.append((m, n))

        # AC-3: keep propagating reductions until arc-consistent.
        return self.ac3(dom, q)

    def _dom_to_grid(self, dom: Dom) -> List[List[int]]:
        out = [[0] * 9 for _ in range(9)]
        for r, c in self.vars:
            vals = dom[(r, c)]
            if len(vals) != 1:
                raise ValueError("Internal error: incomplete assignment.")
            out[r][c] = next(iter(vals))
        return out


def read_board(path: Path) -> List[List[int]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return parse_board_lines(lines, path.name)


def parse_board_lines(lines: List[str], src_name: str) -> List[List[int]]:
    if len(lines) != 9:
        raise ValueError(f"{src_name}: board must contain exactly 9 lines.")

    grid: List[List[int]] = []
    for i, ln in enumerate(lines, start=1):
        if len(ln) != 9 or not ln.isdigit():
            raise ValueError(f"{src_name}: line {i} must contain exactly 9 digits.")
        grid.append([int(ch) for ch in ln])

    return grid


def read_board_manual() -> List[List[int]]:
    print("Enter 9 lines (9 digits each, use 0 for empty):")
    lines: List[str] = []
    for i in range(1, 10):
        lines.append(input(f"line {i}: ").strip())
    return parse_board_lines(lines, "manual input")


def grid_to_text(grid: List[List[int]]) -> str:
    return "\n".join("".join(str(v) for v in row) for row in grid)


def is_valid_solution(grid: List[List[int]]) -> bool:
    need = set(range(1, 10))

    for r in range(9):
        if set(grid[r]) != need:
            return False

    for c in range(9):
        if {grid[r][c] for r in range(9)} != need:
            return False

    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            block = {
                grid[r][c]
                for r in range(br, br + 3)
                for c in range(bc, bc + 3)
            }
            if block != need:
                return False

    return True


def stat_note(st: Stats) -> str:
    if st.bt_fail == 0:
        return "no backtrack fail"
    if st.bt_fail <= 20:
        return "few wrong tries"
    if st.bt_fail <= 200:
        return "medium search load"
    return "high search load"


def solve_grid(grid: List[List[int]], out_file: Path, name: str) -> Dict[str, object]:
    solver = SudokuCSP(grid)
    sol, st = solver.solve()

    if sol is None:
        raise RuntimeError(f"No solution found for {name}.")

    if not is_valid_solution(sol):
        raise RuntimeError(f"Invalid solution generated for {name}.")

    out_file.write_text(grid_to_text(sol) + "\n", encoding="utf-8")

    return {
        "name": name,
        "bt_calls": st.bt_calls,
        "bt_fail": st.bt_fail,
        "note": stat_note(st),
        "solution_file": out_file.name,
    }


def solve_one(board_file: Path, out_dir: Path) -> Dict[str, object]:
    grid = read_board(board_file)
    sol_file = out_dir / f"{board_file.stem}_solution.txt"
    return solve_grid(grid, sol_file, board_file.name)


def solve_custom(base_dir: Path) -> None:
    out_dir = base_dir / "results"
    out_dir.mkdir(exist_ok=True)

    print("Choose input type:")
    print("1) board file path")
    print("2) manual 9 lines")
    mode = input("type [1/2]: ").strip() or "1"

    if mode == "1":
        raw_path = input("board file path: ").strip()
        if not raw_path:
            raise ValueError("board file path is required")
        board_path = Path(raw_path)
        if not board_path.is_absolute():
            board_path = base_dir / board_path
        grid = read_board(board_path)
        default_name = board_path.stem
    elif mode == "2":
        grid = read_board_manual()
        default_name = "custom"
    else:
        raise ValueError("invalid input type")

    out_name = input(f"output file name [{default_name}_solution.txt]: ").strip()
    if not out_name:
        out_name = f"{default_name}_solution.txt"
    if not out_name.endswith(".txt"):
        out_name = out_name + ".txt"

    row = solve_grid(grid, out_dir / out_name, default_name)
    print("Solved board:")
    print(
        f"- {row['name']}: calls={row['bt_calls']}, failures={row['bt_fail']}, "
        f"note={row['note']}, solution={row['solution_file']}"
    )


def run_all(base_dir: Path) -> None:
    board_dir = base_dir / "boards"
    out_dir = base_dir / "results"
    out_dir.mkdir(exist_ok=True)

    rows: List[Dict[str, object]] = []
    for name in REQ_BOARDS:
        bf = board_dir / name
        if not bf.exists():
            raise FileNotFoundError(f"Missing board file: {bf}")
        rows.append(solve_one(bf, out_dir))

    print("Solved boards:")
    for row in rows:
        print(
            f"- {row['name']}: calls={row['bt_calls']}, failures={row['bt_fail']}, "
            f"note={row['note']}, solution={row['solution_file']}"
        )


def main() -> None:
    base_dir = Path(__file__).resolve().parent

    print("Choose run mode:")
    print("1) solve all 4 preset boards")
    print("2) solve one board (file or manual input)")
    mode = input("mode [1/2]: ").strip() or "1"

    if mode == "1":
        run_all(base_dir)
    elif mode == "2":
        solve_custom(base_dir)
    else:
        raise ValueError("invalid mode")


if __name__ == "__main__":
    main()
