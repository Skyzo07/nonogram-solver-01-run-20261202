# Nonogram Solver — make.fun `nonogram-solver-01-run-20261202`

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/skyzo07/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/skyzo07/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Entry for make.fun **nonogram-solver-01-run-20261202** ("Build the best
nonogram solver, 2 December 2026", $150 pot, 50 paid places). One program,
`main.ts` (Node 22, no dependencies), answers a whole set of 10 nonogram
puzzles in a single run: it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row) for
every instance, always in the stated format.

## Method

The solver is built around one exact primitive — a counting line DP over
every placement consistent with a clue (prefix sums make it O(k·L)) — and
uses it in three layers:

1. **Exact propagation.** The DP's placement counts decide forced cells;
   dirty-line fixed-point propagation plus failed-literal probing (a cell
   whose trial value contradicts is fixed to the other value, and cells
   forced the same way in both trials are adopted).
2. **Exact search (small and medium puzzles).** Iterative depth-first
   search (explicit stack, so deep trees cannot overflow) branching on the
   most constrained line's most balanced cell, guided by the DP's exact
   marginals, most-likely value first. This solves the 15–25 and 20–30
   tiers instantly and the 40–50 tier in seconds.
3. **Belief + annealing (large puzzles).** Belief propagation through the
   same DP (row/column messages, damped) gives a start grid; simulated
   annealing re-places whole lines sampled from a Boltzmann distribution
   over crossing-line costs, accepted by Metropolis on the exact
   total-energy change (min-flips deltas, no cost-table work on the accept
   path). Before spending a large exact-search budget on a big puzzle, a
   cheap probe measures tractability: if probing resolves more than 10% of
   the unknowns, the puzzle is easy enough for exact search and gets a
   200,000-work DFS budget (this catches the tractable big puzzles — one
   in the generated test sets solves this way); otherwise the search is
   skipped and the belief/annealing pipeline answers best-effort.

Every limit is counted in line-DP calls or search steps — never the clock —
so two runs on one set write identical bytes. The program solves puzzles
smallest first so the quick wins land before the big puzzles spend the
budget, and every instance is always answered in format (an unsolved
puzzle gets the best grid found).

## Measured

On the kit's practice set (local, Node 24), scored with the kit's own
checker (`program/scorer/score.ts`): **score 600,000, passed 1, answered
10/10** — i001–i006 each earn 1,000 (every clue satisfied); i007–i010
earn 0 but are answered in the stated format. Practice-set wall time
**24.1 s** (server runs ~30% slower, so ~31 s there, well inside the
60 s limit; outputs are written smallest-first, so a timeout would only
cost unwritten big puzzles). Two extra generated sets (kit generator,
different seeds): setA **6/10** in 24.9 s, setB **7/10** in 25.5 s (its
i009, a 65×65, solves through the probe-gated exact search in 114,461
DP calls). The entry is deterministic — two runs on the practice set
produce byte-identical outputs. The remaining 60–70 puzzles are not
solved by this version; their best-effort grids finish at energy
≈ 220–260 (belief propagation start, annealed). The exact search solves
the 15–25, 20–30 and 40–50 tiers reliably (i005 the slowest at 78,753
DP calls).

## Files

- `main.ts` — the solver (written fresh in the building session; the
  counting DP, propagation, probing, search, belief propagation and
  annealing were each verified against brute force on small lines before
  being assembled here)
