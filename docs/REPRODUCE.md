# Reproduce the project (for a team member or the instructor)

## Access
* GitHub: be added as collaborator (or fork - the repository is public).
* DagsHub: be added as collaborator, then create **your own** token (DagsHub -> Settings -> Tokens).

## Steps (Windows PowerShell, Python 3.11)
```powershell
git clone https://github.com/<owner>/air-quality-mlops.git
cd air-quality-mlops
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env            # fill in YOUR DagsHub username + token
dvc remote modify origin --local access_key_id <your-token>
dvc remote modify origin --local secret_access_key <your-token>
dvc pull                               # exact data + models of the current commit
pytest -m "not regression"             # all automated tests
pytest -m regression                   # proves you have the same champion model + data
dvc repro                              # re-runs only what changed (nothing, if up to date)
docker compose up -d --build           # API + Prometheus + Grafana -> http://localhost:8000/health
```
Older version: `git checkout data-v1` then `dvc checkout`. Back: `git checkout main` then `dvc checkout`.

## Where things are
| Need | Location |
|---|---|
| Served model | `models/champion/` (or MLflow `models:/air-quality-pm25-forecaster@champion`) |
| Prediction logic | `src/models/predict.py`, `src/serving/app.py`, `src/serving/bentoml_service.py` |
| Configs | `configs/pipeline_config.yaml`, `configs/model_params.yaml`, `configs/serving_config.yaml` |
| Environment variable NAMES | `.env.example` (values are never committed) |
