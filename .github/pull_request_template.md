## What does this PR change?
<!-- one or two sentences -->

## Type
- [ ] Code (src/, pipelines/)
- [ ] Data version (data/raw.dvc, dvc.lock)
- [ ] Config / hyper-parameters
- [ ] Tests / CI / docs

## Checklist
- [ ] `ruff check src pipelines tests` passes locally
- [ ] `pytest -m "not regression"` passes locally
- [ ] If data changed: `dvc push` done, `dvc.lock` and `.dvc` files committed
- [ ] If a model was retrained: MLflow run link: 
- [ ] No secrets, tokens or large data files in the diff
