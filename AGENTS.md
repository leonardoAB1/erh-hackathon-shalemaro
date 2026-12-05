# erh-hackathon-shalemaro

This is the **single rulebook** for everyone working in this repo, human or AI agent, whatever
tool they use. Edit rules here, in one place.

- Agent tools are expected to read this file natively. Keep your tool up to date
- If a tool can't, configure it locally to load `AGENTS.md` (a setting or a gitignored local
  file). Do not add per-tool rule files to the repo

Team shalemaro at the Intel Physical AI Challenge, European Robotics House, Zurich, 4 to 6
December 2026: an SO-101 arm tells perfect from defective Lego blocks with Anomalib and sorts
them, deployed on an Intel Core Ultra laptop with OpenVINO. Full brief, judging and schedule in
`documentation/challenge.md`; the loop, cameras and KPIs in `documentation/architecture.md`.

- **Deadline:** demos and judging on Sunday 6 December. A working closed loop beats a better
  model that is not integrated. Order of work: make it work, then detection, then speed
- **GitHub:** https://github.com/leonardoAB1/erh-hackathon-shalemaro
- **Team repo:** several people push here. Never rewrite shared history.
- **Public repo:** code and docs are public; recordings and images are not (see Data handling).

## Judging

Every change should move at least one of these, 25 points each:

- **Task success:** accuracy, cycle time, robustness to shifted objects and clutter
- **Intel tech integration:** NPU/iGPU offload, OpenVINO, Robotics AI Suite
- **System efficiency:** latency per inference step, thermal headroom, power on Core Ultra
- **Creativity and presentation:** ideas beyond the baseline, product presentation

## Stack

- **Language:** Python 3.12 (pinned in the pixi manifest)
- **Package manager:** pixi only (`pixi install`, `pixi run`, `pixi add`) - never pip, conda or
  plain uv. Run it from `code/`; the manifest is the `[tool.pixi.*]` section of
  `code/pyproject.toml`. Prefer conda-forge (`pixi add <pkg>`); use PyPI (`pixi add --pypi <pkg>`)
  only when a package is not on conda-forge. Commit `code/pixi.lock` with every dependency change
- **Challenge software:** Intel Physical AI Studio (`erh2026` branch: recording, ACT, SmolVLA
  and Pi0.5 training, export), Anomalib (defect detection), OpenVINO (inference on CPU, GPU,
  NPU). `scripts/setup_station.sh` installs them the way the organisers' guide does, with uv
  outside this repo's pixi environment: Studio in `~/physical-ai-studio`, Anomalib in
  `~/anomalib-env`. Change that setup only in the script, and record any version you rely on in
  the PR
- **Tasks:** `pixi run test`, `pixi run lint`, `pixi run fmt`, `pixi run fmt-check`
- **Lint and format:** ruff
- **Tests:** pytest
- **Build backend:** hatchling (`code/pyproject.toml`)

## Standards

- **Models: OpenVINO IR.** Train with any framework, but every model the demo runs is exported
  to OpenVINO IR (`model.xml`, `model.bin`) with a model card next to it that names the device
  it runs on and its measured latency. See `code/models/README.md`
- **Defect signal:** the detector hands the policy layer a structured result per block: label
  (good or bad), score and mask or box. No policy reads raw detector output
- **Measurements:** every latency or power number names the device (CPU, GPU, NPU), precision
  and input size. Numbers go in `documentation/architecture.md` or the PR, not in chat only
- **Diagrams: Mermaid, one source.** A diagram shown in more than one file lives in
  `documentation/diagrams/<name>.mmd` and is placed with `<!-- diagram: <name> -->` /
  `<!-- /diagram -->` markers. Edit the `.mmd` and copy it into each marked block. Keep blocks
  to 3 words or fewer so they read well on GitHub

## Layout

```
code/              # all code
  shalemaro/       # importable package
    perception/    # cameras and crops
    detect/        # Anomalib training, export, inference
    policy/        # ACT policies: pick, sort good, sort bad
    bench/         # latency and power per device
    orchestrator.py  # closed loop, chooses the policy
  models/          # one folder per shipped model: IR, model.json, train script
  tests/           # pytest suite only - must run offline, without robot or cameras
documentation/     # brief, architecture, diagrams
assets/            # pitch slides, curated images, demo video
data/              # recordings and datasets, gitignored
worktrees/         # git worktrees, gitignored
```

- Reusable logic goes in `code/shalemaro/`, not in one-off scripts
- Notebooks are fine for exploration; anything the demo relies on moves into the package
- Tests use synthetic images and fake devices. Never commit recordings as fixtures

## Robot and hardware safety

- An agent never moves the arm, starts a policy or runs teleoperation unless a person is at the
  station and asked for that run in the current session
- Every motion entry point has a way to stop it (Ctrl+C stops the arm and releases torque)
- Keep hands out of the follower arm's reach while a policy runs

## Data handling

- All recorded data lives on the station in `~/shalemaro-data` (episodes and videos, depth,
  monitoring and system logs) and is backed up to the public Hugging Face dataset
  `shalemaro-erh/shalemaro-data` every 10 minutes, so never put secrets in it. Layout, backup and restore:
  `documentation/setup.md`, "Data and backup". None of it is ever committed
- On a laptop, local recordings and exports go in the gitignored `data/` folder
- Exception: a few curated images and the final demo video may go under `assets/` for the
  README and the pitch
- Photos of people at the event stay out of the repo
- Cloud credentials (Modal, Hugging Face) live in environment variables or the tool's own
  config. Never commit secrets or `.env`

## Code style

- Type hints on all public functions; small focused modules
- 80 characters per line, enforced by ruff. Docs and comments wrap at 80 too
- LF line endings in every text file, enforced by `.gitattributes`. Code that
  writes text files passes `newline="\n"`
- Name magic numbers as constants. No bare numbers in logic
- Comments only when the WHY is non-obvious
- **No assistant or tool attribution** anywhere: no "Generated by", "Made with", badges, bylines,
  or `Co-Authored-By:` trailers in code, docs, commits, PR descriptions or issues

## Writing style

- **No em dashes.** Use a regular hyphen (-) if a separator is needed. This applies to commit
  messages, PR descriptions, code comments, docstrings and docs

## CI

CI must never be what slows the team down.

- CI installs only the `default` environment (Python, numpy, ruff, pytest) and finishes in under
  a minute. Anomalib, OpenVINO, LeRobot, torch and other heavy libraries never go in `default`:
  use the station's Physical AI Studio install, or a separate pixi feature that CI does not
  install
- Import heavy libraries inside the functions that use them. A test that needs one starts with
  `pytest.importorskip("anomalib")`, so it runs on the station and skips in CI
- Tests run offline in seconds: no cameras, no arm, no downloads, no GPU
- Before pushing: `pixi run fmt && pixi run lint && pixi run test` in `code/`
- `code/pixi.lock` is never merged by hand. On a conflict, take `main`'s version
  (`git checkout origin/main -- code/pixi.lock`), run `pixi install` in `code/` and commit the
  result
- Use auto-merge to keep moving: `gh pr merge --auto --squash` merges the PR as soon as CI is
  green
- If CI is red close to the deadline, a collaborator may still merge (the ruleset lets them) and
  fix it in the next PR. Never disable CI or the ruleset for that

## Git and PR workflow

**Everything goes through pull requests.** No direct pushes to `main`, for anyone.

1. Open (or pick) a GitHub issue describing the change
2. Create a fresh branch named `type/issueNumber-short-description` (e.g. `feat/3-pick-policy`,
   `fix/7-camera-index`) in a new worktree of its own (see Worktree convention)
3. Commit in small logical steps using Conventional Commits
4. Push and open a PR that references the issue (`Closes #N`). Say what changed, why, and how it
   was tested (offline tests, a run on the station, or both). A PR that changes a model or the
   loop gives its success rate and latency on the station
5. Reviews are welcome but not required (0 approvals). The `ci` workflow runs ruff and pytest on
   every PR and must pass before merging
6. **Squash merge** into `main` (the only merge strategy). GitHub deletes the branch after merge

The `main` branch is protected by the "protect main" ruleset: no force pushes, no deletion,
changes only through PRs, squash merge only. Collaborators with write access can bypass it when
merging a PR (for example when CI is red at 3 am); direct pushes to `main` stay blocked.

Stacked PRs (a branch based on another open PR) are fine when changes depend on each other. Say so
in the PR description and merge in order.

### Commit messages

Conventional Commits. Every commit message must:

- Be a single sentence, lowercase, no period at the end
- Use the format `type: short description`
- Never include AI/tool signatures, co-author lines or attribution footers

**Allowed types:** `feat` (new capability), `fix` (bug fix), `chore` (tooling, config,
dependencies), `style` (formatting, no logic change), `refactor` (restructuring without behavior
change), `docs` (documentation), `perf` (performance), `test` (adding or updating tests).

```
feat: add anomalib detector with openvino export
fix: pick the side camera by serial number
perf: run the detector on the npu
docs: add latency table per device
```

## Worktree convention

**One PR = one issue = one branch = one worktree.** This applies to humans and agents alike.

- Every change, however small, is made on a fresh branch in its own worktree under `worktrees/`
- Never edit, commit or switch branches in the main repo folder. It stays on `main` and is only used
  to pull and to create or remove worktrees
- Never reuse a worktree or branch for a second PR. Start a new one from an up-to-date `main`
- Never share a worktree between two agents or people working at the same time. Parallel work
  means parallel worktrees
- Do not touch another agent's or person's worktree unless asked

Worktrees live in a gitignored `worktrees/` folder at the repo root. One folder per branch type,
and inside it the branch leaf (the part after `type/`). Branch `feat/5-pick-policy` checks out at
`worktrees/feat/5-pick-policy`.

Create (always from the main repo folder, never from inside another worktree):

```
git pull
git worktree add -b feat/5-pick-policy worktrees/feat/5-pick-policy main
```

For a stacked PR, branch from the parent PR's branch instead of `main`:

```
git fetch
git worktree add -b feat/6-sort-policies worktrees/feat/6-sort-policies origin/feat/5-pick-policy
```

Each worktree has its own `code/.pixi/`; run `pixi install` in `code/` inside it. `data/` is per
worktree too; point tools at the main folder's `data/` to share recordings.

Remove after the PR is merged (GitHub already deleted the remote branch), then update `main`:

```
git worktree remove worktrees/feat/5-pick-policy
git branch -D feat/5-pick-policy
git pull
```

(`-D` is needed because squash merges do not keep the branch commits in `main`.)

## License

- MIT (`LICENSE`)
- Do not add code, models or assets that cannot be licensed on those terms

## AI agents

These apply to every agent, whatever tool runs it.

- Agents follow the Worktree convention for every change. Create worktrees with the
  `git worktree add` command above, not with a tool's built-in worktree feature when that feature
  puts them outside `worktrees/` or generates branch names that break `type/N-desc`
- A sub-agent or parallel agent that edits code gets its own issue, branch and worktree before it
  starts, and is told the worktree path. Never point two agents at the same worktree. Read-only
  agents (search, review) need none
- Agents follow Robot and hardware safety above: no motion without a person at the station
- Memory or notes recalled from earlier sessions are background only. Verify that any file,
  function or flag they name still exists before acting on it
- Personal, non-shared instructions go in `AGENTS.local.md` (gitignored), never in the shared
  rules. Do not create a tool-specific project instructions file (such as `CLAUDE.md` or
  `CLAUDE.local.md`): some tools stop reading `AGENTS.md` when one exists
- **Adding a tool:** check that it reads `AGENTS.md` (or configure it locally to do so), and
  gitignore any worktree folder it creates outside `worktrees/` in a PR like any other change
