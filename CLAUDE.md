# Claude Code Instructions

## Python Code — Read-Only

**Never modify any Python files in this project.**
You may read, analyze, and explain Python code, but all edits are made exclusively by the user. When asked to fix a bug, add a feature, or refactor code, respond with suggestions only — describe what to change and why, but do not use the Edit or Write tools on any `.py` and `.ipynb` files (except in claude/scratch/, see below).

## About the user
- Quant finance developer; author of the sdevpy library (pricing, calibration, rates, vol, MC/PDE).
  Assume strong quant and Python background: skip basics, focus on the substance.
- Works on Windows in VS Code, across several machines.
- Prefers concise responses.

## Scratchpad
Put all scratch/temporary files (draft code, test scripts, outputs) in `claude/scratch/` under the
project root, not in the system temp scratchpad. This folder is the one exception to the read-only rule
above: Claude may create and edit `.py` files there. Refer to them with project-relative links.

## Private notes
`claude/notes/` is a link to a OneDrive folder shared across the user's machines, gitignored (never in GitHub).
It holds the progress notes (`*_progress.md`, e.g. `backtesting_progress.md` for the strategy backtesting work),
`known_bugs.md` and the qr notes. Read the relevant progress file at the start of related work and keep it updated.
Put any new private notes there, not elsewhere in `claude/`. If the link is missing on a machine, say so and point to
its setup (Mac: `ln -s ~/Library/CloudStorage/OneDrive-Personal/Work/sdevpy-notes claude/notes`; Windows:
`mklink /J claude\notes "%USERPROFILE%\OneDrive\Work\sdevpy-notes"`).

## Memory
Auto memory is not used. Durable preferences live in this file; when asked to remember something, add it here.

## Coding Habits and Guidelines
- When using the zip() method, whenever correct to do so, specify the argument 'strict=True'
- Always use lower case variables in functions (N806)
- Make sure you respect the line lengths (E501) given the line-length in pyproject.toml
- Step-by-step: propose code, user types it into the library. When proposing library changes, say precisely what goes where (file, line, replacement).

## Bugs found while writing tests
- Don't fix them (Python is read-only) and don't write tests that pass around them. Pin each one with a test marked
  `@pytest.mark.xfail(strict=True, reason="...")` (add `raises=` when the failure is a specific exception), so it
  counts in the test-runner's xfailed total.
- Log each one in `claude/notes/known_bugs.md`: location (file:line, function), the bug, the suggested fix, and the xfail
  test. Data gaps that aren't code bugs go in its "Data gaps" section, without an xfail.
- In the reply, point out the bug and give the fix as a suggestion (file, line, replacement).
- When an xfail flips to XPASS (bug fixed), say so and remove its entry from `claude/notes/known_bugs.md`.

## Code Review Rules
- Before reporting any issue, read the exact file and line number directly with the Read tool.
- Discard any finding that cannot be confirmed in the current file. Do not trust subagent summaries.
- Do not carry over findings from previous reviews without re-verifying them in the current working copy.

## Known and accepted — do not report
- Regression-style tests (sdevpy/tests/, e.g. test_mc.py, test_localvol_calib.py): pricing and
  calibration tests deliberately assert against stored reference values to detect changes, not
  against analytical or external benchmarks. Do not report the lack of benchmark/analytical
  tests or suggest replacing snapshots with benchmarks.
- MC time grid (sdevpy/montecarlo/mcpricer.py, build_timegrid): the simulation grid is
  deliberately independent of payoff event dates, to keep runtime bounded on large books.
  Event dates between grid nodes are linearly interpolated by design. Users are responsible
  for choosing n_timesteps fine enough for path-dependent payoffs.
  Examples/samples are not meant to be accurate. Do not report coarse-grid bias in these payoffs
  as a defect; bugs in the interpolation itself are still in scope.
- Local vol lookup (sdevpy/calibration/dataset.py): get_local_vols only retrieves calibrated
  models and never creates new ones; name_model_map intentionally holds the test underlyings
  (ABC, KLM, XYZ). Existing indices such as SPX are deliberately not supported.
- CI and tooling enforcement: there is deliberately no CI pipeline (.github/workflows), and
  ruff/mypy are run manually from time to time, not enforced. Do not report the absence of CI
  and do not treat the overall mypy error count as an issue. Still in scope: specific type
  annotations that are wrong or misleading (e.g. npt.ArrayLike on values that are always arrays,
  dict where a specific type is passed).