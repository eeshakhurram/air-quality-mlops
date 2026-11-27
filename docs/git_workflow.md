# Git, GitHub and DVC collaboration workflow

## Branching model
| Branch | Purpose | Rule |
|---|---|---|
| `main` | always working, deployable | protected: changes only through Pull Requests with green CI |
| `feature/<topic>` | code changes (e.g. `feature/tests`) | short-lived, deleted after merge |
| `data/<version>` | new data version (e.g. `data/v2`) | contains `data/raw.dvc`, `dvc.lock` changes + `dvc push` |
| `experiment/<idea>` | model/hyper-parameter experiments | merged only if the experiment wins |

## Everyday flow
```
git checkout main && git pull
git checkout -b feature/my-change
# ...edit, run: ruff check src pipelines tests ; pytest -m "not regression"
git add <files> && git commit -m "Short imperative message"
dvc push                      # only if data/models changed
git push -u origin feature/my-change
# open a Pull Request on GitHub -> CI runs -> review -> "Squash and merge"
```
Commit messages: imperative, specific ("Add drift check to Airflow DAG", not "update").

## Branch protection (GitHub -> Settings -> Branches -> Add rule for `main`)
* Require a pull request before merging
* Require status checks to pass: `Lint and security scan`, `Unit, data, model and integration tests`,
  `Model quality gate (regression tests on the champion)`, `Build (and on main, publish) the ML image`
* Result: a PR whose tests or quality gate fail **cannot be merged**.

## Merge conflicts in `.dvc` files and `dvc.lock`
`.dvc` files and `dvc.lock` are small text files containing **hashes** of data. A conflict means two
branches produced **different data versions**. You must pick ONE version (never mix hashes by hand).

Example conflict in `data/raw.dvc`:
```
<<<<<<< HEAD
- md5: 1111...dir
  size: 27718821
=======
- md5: 2222...dir
  size: 30122334
>>>>>>> data/v2b
```
Resolution procedure:
1. Decide which data version is correct (usually the newer/validated one).
2. Take that side completely, for the `.dvc` file AND for files generated from that data
   (e.g. `reports/ingestion_summary.json`), so everything describes the same version:
   `git checkout --theirs data/raw.dvc reports/ingestion_summary.json` (incoming branch) or `--ours` (current).
3. Make the working copy match the chosen hash: `dvc checkout data/raw.dvc`
   (if the data is missing locally: `dvc pull data/raw.dvc`).
4. If `dvc.lock` also conflicts, do **not** edit it by hand. Take either side, then run `dvc repro`
   to regenerate it from the chosen data, so the lock file is correct by construction.
5. `git add` the resolved files, then `git commit` (completes the merge), then `dvc push`.
6. Verify: `dvc status` reports "Data and pipelines are up to date".

Prevention: one person/branch changes data at a time; merge `main` into long-lived branches often.
