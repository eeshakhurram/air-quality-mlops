# Complete Project Guide: Air Quality Forecasting and Pollution Alert System
### MLOps course project: all roles (Student 1, Student 2, Student 3), Section 12 (Feast, BentoML), report and demo

This guide takes you from an empty folder to a finished, demonstrable project. It covers:

* **Student 1 (Data & ML):** dataset, validation, features, modular ML code, training, tuning, evaluation, DVC versioning, MLflow tracking.
* **Student 2 (MLOps & automation):** GitHub workflow, DagsHub, DVC pipeline, tests, GitHub Actions CI/CD, Kubeflow, Airflow.
* **Student 3 (Deployment & reliability):** Flask REST API, BentoML, Docker + Compose, Kubernetes, AWS, monitoring (Prometheus, Grafana, CloudWatch, Evidently), alerts, retraining loop, security.
* **Section 12 additions:** Feast feature store and BentoML serving.
* **Deliverables:** `REPORT.md`, architecture and workflow diagrams, risk assessment, contribution statement, demo script.

**How to use it**
* The code is in **`air-quality-mlops-complete.zip`**. Extract it (Part 3) instead of typing code. Part 3 lists what every file does.
* Do the phases **in order**. Each step has **Do**, **Expected**, **Verify** and **📸 Screenshot** boxes. Don't continue until Verify passes.
* Terminal = VS Code PowerShell in the project folder, with `(.venv)` active, unless a step says otherwise.

> **What I tested before handing this over (and what I couldn't)**
> * **Full test suite:** 66 tests (65 pass on your PC, plus the Airflow DAG test, which runs in Airflow's environment), run in a **fresh** Python 3.11 environment. Lint (ruff) and the security scan (bandit) are clean.
> * **Dependencies:** every combination installs cleanly from scratch: the full dev set, the API image set, the CI container job set, and the deploy job set.
> * **Student 1 + 2 work:** both workflow files pass actionlint, and every Phase A–G item was tested in my earlier rehearsal (DVC pipeline, CI quality gate, Kubeflow local runner, real Airflow 3.4).
> * **Flask API:** run with Gunicorn from **exactly the files the Docker image contains**, with only the image's libraries installed (prod mode, API key, metrics, JSON logs).
> * **Feast:** export → apply → materialize → online lookup → historical retrieval → skew check (0 difference) → training from Feast.
> * **BentoML:** packaged, built into a Bento, served, and tested with valid and invalid requests.
> * **Monitoring:** Prometheus alert rules and all dashboard queries are valid PromQL; the traffic simulator triggers errors, drift and feedback; Evidently drift and performance with labels work. The retraining trigger was tested against a **real Airflow 3.4 API server** with the same login method as Docker.
> * **Configuration files:** the Kubernetes manifests pass strict schema validation (Kubernetes 1.33); the CloudFormation template passes **cfn-lint**; the Docker Compose files validate.
>
> **Not testable in my sandbox** (no access to Docker Hub, GitHub, DagsHub, AWS or a Kubernetes cluster): building the Docker images, running containers, kind/Kubeflow, Grafana's web UI, and the live GitHub/DagsHub/AWS connections. Those steps follow the official docs and have troubleshooting notes. My data was a synthetic copy with the real columns and row counts, so **your metric values will differ**.

> **Time and hardware.** About **30–40 hours** in total for two people:
> * Phases A–E (Student 1 + 2 base): 5–6 h
> * F–G (Kubeflow, Airflow): 3–4 h
> * H–L (Feast, API, monitoring, BentoML, Kubernetes): 6–8 h
> * M (AWS): 4–6 h
> * N–O (end-to-end demo + report): 6–10 h
>
> With 16 GB RAM, **don't run Kubeflow, Airflow and the monitoring stack all at once**. Each phase says what to stop first.

---

## Part 0. Architecture

```
 Developer PC ── git push / PR ──► GitHub ──► GitHub Actions CI
      │                               │        lint+bandit+gitleaks → pytest → regression gate → Flask+Bento containers → ML image (GHCR)
      │ dvc push · MLflow logging     │ mirror         └─(CI green on main)─► deploy.yml: approval → gate → ECR → ECS Fargate → CloudWatch
      ▼                               ▼
   DagsHub: DVC storage (data, models) | MLflow tracking + Model Registry (@candidate/@champion) | S3-compatible bucket
      ▲                                        ▲                                    ▲
 Airflow (weekly / drift / manual): ingest → validate → drift? ─yes─► upload ─► trigger Kubeflow and wait
 Kubeflow (kind): preprocess ─► train×4 + tune (parallel pods) ─► evaluate + gate + register ─[passed]─► package
 Serving: Flask API (Docker Compose, Kubernetes, AWS) · BentoML · Feast online store
 Monitoring: Prometheus ─► Grafana (dashboard + alerts) · Evidently report · CloudWatch logs/alarms ─► retraining trigger
```
Full diagrams: `docs/architecture.md`.

**ML problem:** predict PM2.5 at each station **6 hours ahead**; **alert** if forecast ≥ **75 µg/m³**. Models: persistence baseline, Ridge, Random Forest, XGBoost, tuned XGBoost. **Quality gate:** test R² ≥ 0.50, RMSE ≥ 5% better than baseline, alert recall ≥ 0.60.

---

## Part 1. Task breakdown

### Student 1: Data & ML
| # | Task | Output |
|---|---|---|
| S1-1 | Dataset selection + licence + task definition | `docs/dataset_card.md`, EDA figures |
| S1-2 | Ingestion (automatic download, 12 stations combined) | `src/data/ingestion.py` |
| S1-3 | Validation (Pandera; stops the pipeline on bad data) | `src/data/validation.py` |
| S1-4 | Cleaning + 43 features + chronological split | `src/features/preprocessing.py` |
| S1-5 | Modular ML code + YAML configs | `src/`, `configs/` |
| S1-6 | Training (4 models) + tuning | `train.py`, `tune.py` |
| S1-7 | Evaluation, quality gate, registry, promotion, rollback | `evaluate.py`, `promote.py` |
| S1-8 | DVC data versioning (2 versions, restore) | `data/raw.dvc`, tags |
| S1-9 | MLflow tracking (params, metrics, artifacts, code + data versions) | DagsHub MLflow |

### Student 2: MLOps & Automation
| # | Task | Output |
|---|---|---|
| S2-1 | GitHub: commits, branches, PRs, branch protection | repo + PRs |
| S2-2 | `.dvc` merge conflicts (demo + docs) | `docs/git_workflow.md` |
| S2-3 | DagsHub (DVC remote, MLflow, S3 bucket) | DagsHub repo |
| S2-4 | DVC pipeline | `dvc.yaml`, `dvc.lock` |
| S2-5 | Tests: unit, data, model, API, integration, regression, feature store | `tests/` |
| S2-6 | CI/CD with quality gates, security scans, image publishing | `.github/workflows/ci.yml`, `deploy.yml` |
| S2-7 | Kubeflow pipeline (components, parallel pods, conditional step) | `pipelines/kubeflow/` |
| S2-8 | Airflow DAG (schedule, retries, branch, triggers KFP) | `pipelines/airflow/` |

### Student 3: Deployment & Reliability
| # | Task (requirement) | Output |
|---|---|---|
| S3-1 | Flask REST API: `/health`, `/model-info`, `/predict` + validation, errors, safe logging (§3.8) | `src/serving/app.py`, `docs/api.md` |
| S3-2 | API tests + curl/Postman demo (§3.8) | `tests/test_api.py`, `docs/examples/` |
| S3-3 | Dockerfile with production server, no secrets/data (§3.7) | `docker/Dockerfile.api`, `gunicorn.conf.py` |
| S3-4 | Docker Compose: API + monitoring; dev/prod config separation (§3.7) | `docker-compose.yml`, `configs/serving_config.yaml` |
| S3-5 | Kubernetes: Deployment, Service, probes, scaling, self-healing (§3.10) | `k8s/`, `docs/kubernetes.md` |
| S3-6 | AWS: ECR, ECS Fargate, S3, CloudWatch, IAM, Secrets Manager, CD (§3.9) | `infra/aws/`, `deploy.yml`, `docs/aws_deployment.md` |
| S3-7 | Monitoring: Prometheus, Grafana dashboard + alert, CloudWatch, Evidently, feedback (§3.12, 3.12A) | `monitoring/`, `src/serving/metrics.py`, `src/monitoring/` |
| S3-8 | Retraining loop + promotion + rollback demo (§3.12 B/C) | `trigger_retraining.py`, `docs/monitoring.md` |
| S3-9 | Security, access control, risk assessment (§3.13) | `docs/security.md` |

### Section 12 additions (no owner in the spec; split as you like)
| # | Task | Output |
|---|---|---|
| X-1 | Feast feature store: entity, source, feature view, offline + online, materialize, tests | `feature_store/`, `src/features/feast_store.py`, `docs/feature_store.md` |
| X-2 | BentoML: package approved model, serve, validate, containerize, test | `src/serving/bentoml_service.py`, `bentofile.yaml` |

### Team deliverables
`REPORT.md` (results, architecture, risk assessment, automated vs manual steps, **contribution statement**), diagrams (`docs/architecture.md`), screenshots and evidence, live demo + oral defence (Phase N script).

---

## Part 2. Setup

### 2.1 Accounts (free)
1. **GitHub**: https://github.com/signup
2. **DagsHub**: https://dagshub.com/user/sign_up (choose **Sign up with GitHub**)
3. **AWS**: only needed in Phase M (sign up early; activation can take up to 24 h, sometimes longer). Follow the AWS account steps in Part 2.4.

### 2.2 Software
| Software | Why | Install |
|---|---|---|
| **Python 3.11.x** | all pinned libraries are tested on 3.11 | `winget install --id Python.Python.3.11 --source winget` (or python.org installer, tick **Add python.exe to PATH**) |
| **Git for Windows** | version control | git-scm.com/download/win |
| **VS Code** + extensions Python, Pylance, YAML, Docker | editor | code.visualstudio.com |
| **Docker Desktop** (WSL 2) | containers, Compose, kind | docker.com/products/docker-desktop |
| **kind** | local Kubernetes | `winget install Kubernetes.kind` |
| **kubectl** | Kubernetes CLI | `winget install Kubernetes.kubectl` |
| Postman (optional) | API demo client | postman.com/downloads (or use `curl.exe`, built into Windows) |

You don't need the AWS CLI on your PC: Phase M uses **AWS CloudShell** in the browser, so no AWS keys ever sit on your laptop.

**Docker memory.** Create `C:\Users\<you>\.wslconfig` in Notepad: Save as type **All files**, file name `.wslconfig`. Contents:
```
[wsl2]
memory=9GB
processors=4
```
Then run `wsl --shutdown` and restart Docker Desktop. Check with `docker info | Select-String "Total Memory"`, which should show about 8.7 GiB.

**Verify** (new PowerShell):
```powershell
py -3.11 --version; git --version; docker --version; docker compose version; kind --version; kubectl version --client
git config --global user.name "Your Full Name"
git config --global user.email "your-github-email@example.com"
git config --global init.defaultBranch main
```

### 2.3 Project folder, virtual environment, libraries
1. Right-click `air-quality-mlops-complete.zip` → **Extract All** → destination `C:\mlops` → Extract. Check that `C:\mlops\air-quality-mlops\README.md` exists (no double folder).
2. `code C:\mlops\air-quality-mlops`, then in VS Code: **Terminal → New Terminal** (powershell):
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python -c "import mlflow, dvc, kfp, feast, evidently, bentoml, flask; print('mlflow', mlflow.__version__, '| kfp', kfp.__version__, '| feast', feast.__version__)"
pip check
pip freeze > docs\evidence\pip_freeze.txt
```
**Expected:** `mlflow 2.22.4 | kfp 2.18.2 | feast 0.68.0` and `No broken requirements found.` The first install takes 5–10 minutes.
"Running scripts is disabled" → `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`. Then Ctrl+Shift+P → **Python: Select Interpreter** → `.venv`.

> 📸 **SS01** · versions + library check · `docs/screenshots/SS01_tools_and_libraries.png` · *Proves:* pinned, reproducible environment.

### 2.4 AWS account (Student 3, start on day 1)
1. **Card:** enable **international online transactions** for the debit/credit card (bank app). AWS places a temporary ~$1 hold.
2. aws.amazon.com/free → **Create a free account** → choose the **Free plan** (no charges; the account closes after 6 months or when the credits run out). Phone: country code **+92**; if the SMS doesn't arrive, choose a voice call or try another network.
3. After activation: **root MFA** (account menu → Security credentials → Assign MFA), **Budgets → Create budget → Zero spend budget** (your email), and create an IAM user `student3-admin` with **AdministratorAccess** for console work. Use it, not root.
4. Choose one region and use it everywhere (e.g. **us-east-1**).

---

## Part 3. The code (what each file does)

Everything is in the zip. Don't create `data/` or `models/` yourself; DVC and the pipeline create them.

| Folder / file | Purpose | Role |
|---|---|---|
| `configs/pipeline_config.yaml`, `model_params.yaml` | all data, feature, gate, drift and monitoring settings; hyperparameters | S1 |
| `configs/serving_config.yaml` | API settings, **dev vs prod** sections (API key, rate limit) | S3 |
| `src/data/` | `ingestion.py`, `validation.py` (Pandera), `eda.py`, `storage.py` (S3-compatible bucket) | S1/S2 |
| `src/features/preprocessing.py` | cleaning, 43 features, split; same code for serving | S1 |
| `src/features/feast_store.py`, `feature_store/` | Feast repo (entity, source, feature view), materialize, offline/online retrieval | X-1 |
| `src/models/` | `train.py`, `tune.py`, `evaluate.py` (gate + registry), `promote.py`, `predict.py`, `report.py`, `common.py`, `baselines.py` | S1 |
| `src/monitoring/` | `drift.py` (Airflow decision), `monitor.py` (Evidently + labels), `trigger_retraining.py` (Airflow REST) | S2/S3 |
| `src/serving/` | `app.py` (Flask), `metrics.py` (Prometheus), `model_loader.py` (local or MLflow `@champion`), `gunicorn.conf.py`, `bentoml_service.py`, `bento_package.py` | S3/X-2 |
| `src/utils/` | config/.env loading, logger (text or JSON), version tags (Git, DVC, Feast) | S1 |
| `dvc.yaml` | DVC pipeline (validate → preprocess → train → tune → evaluate → report) | S2 |
| `tests/` | 12 test files: unit, data, model, API, feature store, BentoML, monitoring, drift, storage, integration, regression, orchestration | S2 |
| `pipelines/kubeflow/` | components A–D, pipeline definition, submit script | S2 |
| `pipelines/airflow/` | DAG + Docker Compose for Airflow 3.4 | S2 |
| `docker/` | `Dockerfile.ml` (KFP pods), `Dockerfile.api` (Flask, gunicorn, non-root), `Dockerfile.airflow` | S2/S3 |
| `docker-compose.yml` | API + Prometheus + Grafana | S3 |
| `monitoring/` | Prometheus scrape config + 6 alert rules; Grafana datasource + 14-panel dashboard | S3 |
| `k8s/` | namespace, ConfigMap, Secret template, Deployment (probes), Service, HPA, IAM policy | S3 |
| `infra/aws/` | CloudFormation (ECR, S3, ECS Fargate, Secrets Manager, CloudWatch alarms, SNS), deploy-user policy | S3 |
| `.github/workflows/` | `ci.yml` (5 jobs), `deploy.yml` (approval, gate, ECR, ECS, rollback) | S2/S3 |
| `scripts/` | `load_test.py` (traffic, errors, drift, feedback), `make_example_requests.py` | S3 |
| `bentofile.yaml`, `requirements-*.txt` | BentoML build; split dependencies per image | S3 |
| `docs/`, `REPORT.md`, `README.md` | all documentation + report template | all |

**Check the extract:**
```powershell
ruff check src pipelines tests feature_store scripts
pytest -m "not regression" -q
```
**Expected:** `All checks passed!` and about `65 passed, 1 skipped` (about 1 minute; synthetic data and a throw-away MLflow, so nothing touches DagsHub).



---

## Part 4. Phase A: Git, GitHub, DagsHub, DVC remote, secrets  *(Student 2 + Student 1 versioning)*

### A1. First commit
```powershell
git init
git add .
git status
git commit -m "Initial commit: modular ML code, DVC pipeline, tests, CI, orchestration"
```
**Verify:** `git status` lists **no** `.venv`, `.env` or `data` files. Warnings `LF will be replaced by CRLF` are normal.

### A2. Create the GitHub repository
1. github.com → **+** (top right) → **New repository** → name `air-quality-mlops` → **Public** (simplest for sharing with your partner and DagsHub; secrets are never in the repo) → **do NOT** tick README/.gitignore/licence → **Create repository**.
2. **Before pushing**, add the CI secret: repository → **Settings → Secrets and variables → Actions → New repository secret** → Name `DAGSHUB_TOKEN`, Secret = your DagsHub token (from A3 step 3; you can come back and do this right after A3).

### A3. Connect DagsHub and get your token
1. dagshub.com → **+ Create** → **New Repository** → **Connect a repository** → **GitHub** → authorise → choose `air-quality-mlops` → **Connect**.
2. The DagsHub repository (`https://dagshub.com/<your-user>/air-quality-mlops`) now **mirrors** GitHub and gives you DVC storage, an MLflow server and an S3 bucket.
3. Token: DagsHub avatar → **Your settings → Tokens** → copy the default token (or generate a new one). Treat it like a password.
4. Go back to A2 step 2 and save it as the GitHub secret `DAGSHUB_TOKEN`.

> 📸 **SS02** · *Window:* browser, DagsHub repository page (shows "Connected to GitHub", tabs Files/Experiments/Data) · *Save:* `docs/screenshots/SS02_dagshub_connected.png` · *Proves:* DagsHub integration (§3.2).
> 📸 **SS03** · *Window:* GitHub → Settings → Secrets and variables → Actions showing **`DAGSHUB_TOKEN`** (the value is never shown) · *Save:* `SS03_github_secret.png` · *Proves:* credentials via GitHub secrets, never hard-coded (§3.6, §3.13).

### A4. Create your `.env` (secrets for your PC)
```powershell
Copy-Item .env.example .env
code .env
```
Replace the placeholders with your DagsHub username, repo name (`air-quality-mlops`) and token (the token appears **twice**: `DAGSHUB_TOKEN` and `MLFLOW_TRACKING_PASSWORD`). Also set `API_KEY` to a random value (generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"`) and choose a `GRAFANA_ADMIN_PASSWORD`. **No quotes.** At the bottom right of VS Code, click **CRLF** and choose **LF**, then save.

**Verify:**
```powershell
git check-ignore .env
python -c "import src.utils.config, os; print(os.getenv('MLFLOW_TRACKING_URI'))"
```
**Expected:** `.env` (meaning Git ignores it), then `https://dagshub.com/<you>/air-quality-mlops.mlflow`.

### A5. DVC with DagsHub storage
```powershell
dvc init
dvc remote add -d origin s3://dvc
dvc remote modify origin endpointurl https://dagshub.com/<your-user>/air-quality-mlops.s3
dvc remote modify origin --local access_key_id <your-token>
dvc remote modify origin --local secret_access_key <your-token>
Get-Content .dvc\config
git status
```
**Expected:** `.dvc\config` shows `url = s3://dvc` and `endpointurl`, and **no token**. The token is in `.dvc\config.local`, which DVC git-ignores automatically (`git status` must not list it).

### A6. Push and test connections
```powershell
git add .dvc .dvcignore
git commit -m "Configure DVC remote on DagsHub storage"
git remote add origin https://github.com/<your-github-user>/air-quality-mlops.git
git push -u origin main
python -m src.data.storage check
python -c "from src.models.common import setup_mlflow; from src.utils.config import load_config; setup_mlflow(load_config())"
```
**Expected:** a browser window may open once for GitHub login (Git Credential Manager), then the push succeeds. `Storage OK: bucket 'air-quality-mlops' reachable`, then `MLflow tracking URI: https://dagshub.com/...mlflow | experiment: air-quality-pm25-forecasting`.

The push also starts the first **CI run** (GitHub → **Actions** tab). The quality-gate job will say "No trained pipeline outputs committed yet"; that's expected for now.

**Troubleshooting:** `401/403` from storage or MLflow → wrong token or username in `.env`/`config.local`. `Bucket does not exist` → `DAGSHUB_REPO` must match the DagsHub repository name exactly. `git push` rejected → you ticked README when creating the repo: run `git pull origin main --allow-unrelated-histories` then push.

> 📸 **SS04** · *Window:* VS Code terminal with `Get-Content .dvc\config`, the storage check and the MLflow check outputs · *Save:* `SS04_dvc_remote_and_connections.png` · *Proves:* DVC remote configured, secrets kept local (§3.2).

---

## Part 5. Phase B: Data ingestion, validation, EDA, DVC versioning  *(Student 1)*

### B1. Ingest
```powershell
python -m src.data.ingestion
```
**Expected:** `Found 12 station files`, `Saved 315648 rows x 14 columns`, `Date range: 2013-03-01 00:00:00 to 2016-02-29 23:00:00`.
**Verify:** `reports\ingestion_summary.json` → `"rows": 315648`.
**Troubleshooting:** download fails → download the zip from https://archive.ics.uci.edu/dataset/501 in your browser and run `python -m src.data.ingestion --source-zip "$HOME\Downloads\beijing+multi+site+air+quality+data.zip"`.

> 📸 **SS05** · ingestion log + `ingestion_summary.json` · *Save:* `SS05_ingestion.png` · *Proves:* automated ingestion (§3.1).

### B2. Validate (pass and fail)
```powershell
python -m src.data.validation; echo "exit code: $LASTEXITCODE"
```
**Expected:** 5 checks `PASSED`, `DATA VALIDATION PASSED`, `exit code: 0`.

> 📸 **SS06** · *Save:* `SS06_validation_passed.png` · *Proves:* schema/quality validation.

**Failure demo:** in `configs\pipeline_config.yaml` change `co: 0.10` (under `max_missing_fraction`) to `co: 0.001`, save, and rerun the command. **Expected:** `missing_value_fraction FAILED`, `exit code: 1`. Then:
```powershell
Copy-Item reports\validation_report.json docs\evidence\validation_report_FAILED_demo.json
git restore configs\pipeline_config.yaml
python -m src.data.validation
```
(Must PASS again; `git status` must not show the config as modified.)

> 📸 **SS07** · FAILED + exit code 1 · *Save:* `SS07_validation_failed_demo.png` · *Proves:* bad data stops the pipeline.

### B3. EDA
```powershell
python -m src.data.eda
```
**Verify:** 4 PNGs in `reports\figures\`. Write down "Hours with PM2.5 >= 75: x%".

> 📸 **SS08** · `eda_pm25_monthly.png` open in VS Code · *Save:* `SS08_eda.png`.

### B4. Version raw data v1 with DVC
```powershell
dvc add data/raw
git add data/raw.dvc data/.gitignore
git commit -m "Data v1: raw data 2013-03-01 to 2016-02-29"
dvc push
git push
```
**Expected:** `dvc push` → `N files pushed`. On DagsHub, `data/raw` appears with a DVC icon and the file can be previewed.
**What happened:** the CSV went into DVC's cache and to DagsHub storage. Git only stores `data/raw.dvc`, a small file with the **md5 hash** of the data. That hash is recorded in every MLflow run.

> 📸 **SS09** · VS Code with `data/raw.dvc` (md5 visible) + DagsHub showing the DVC-tracked `data/raw` · *Save:* `SS09_dvc_raw_v1.png` · *Proves:* data tracked by DVC with a remote (§3.2).

---

## Part 6. Phase C: DVC pipeline + MLflow on DagsHub  *(Student 2 pipeline running Student 1 modules)*

### C1. Look at the pipeline graph
```powershell
dvc dag
```
**Expected:** a text graph `data/raw.dvc → validate → preprocess → train / tune → evaluate → report`.

> 📸 **SS10** · `dvc dag` output · *Save:* `SS10_dvc_dag.png` · *Proves:* DVC pipeline definition (§3.4).

### C2. Run the whole pipeline
`git status` must be clean (so every MLflow run records a clean commit). Then:
```powershell
dvc repro
```
**Expected (15–25 minutes, models upload to DagsHub):** `Running stage 'validate'`, `'preprocess'`, `'train'` (4 model lines with `val_RMSE`), `'tune'` (10 trials, `Best trial`), `'evaluate'` (3 gate checks **PASSED**, `registered 'air-quality-pm25-forecaster' version 1`), `'report'`, then `Use dvc push to send your updates to remote storage.`
```powershell
dvc metrics show
dvc status
git status
```
**Verify:** `dvc metrics show` prints the test metrics, `dvc status` says up to date, and `git status` shows `dvc.lock`, `reports/...`, `models/.gitignore`, `data/.gitignore` as new/changed.
```powershell
git add dvc.lock reports data/.gitignore models/.gitignore
git commit -m "Pipeline run on data v1 (dvc repro): train, tune, evaluate"
dvc push
git push
```
**Troubleshooting:** `MLFLOW_TRACKING_URI is not set` → `.env` missing or misnamed. MLflow `401` → token. Very slow uploads → normal on slow internet (the Random Forest model is about 40 MB). `ERROR: failed to reproduce 'evaluate'` → the gate failed: read the log, see C4.

> 📸 **SS11** · terminal end of `dvc repro` (gate PASSED, version 1 registered) + `dvc metrics show` · *Save:* `SS11_dvc_repro_v1.png` · *Proves:* reproducible automated training pipeline (§3.4, acceptance criterion 1).

### C3. MLflow on DagsHub
DagsHub repository → **Experiments** tab → **Go to MLflow UI** (or open `https://dagshub.com/<you>/air-quality-mlops.mlflow`).
* Experiment `air-quality-pm25-forecasting` → runs `baseline_persistence`, `ridge_regression`, `random_forest`, `xgboost`, `tuning_xgboost` (expand **+** for 10 trials), `xgboost_tuned`, `final_evaluation`.
* Open `xgboost`: **Parameters**, **Metrics** (`val_rmse`, `val_r2`, `val_alert_recall`, `training_duration_sec`), **Tags** (`git_commit`, `git_dirty=False`, `dvc_raw_md5`, `data_sha256_train`, `data_end_date`), **Artifacts** (`model/`, `plots/`, `configs/`).
* **Models** tab → `air-quality-pm25-forecaster` → Version 1, alias `@candidate`, tags `quality_gate=passed`, `test_rmse`, `git_commit`.

> 📸 **SS12** runs list with metric columns · **SS13** run details (params + tags with git commit and DVC hash) · **SS14** artifact plot `actual_vs_predicted.png` · **SS15** tuning parent with nested trials · **SS16** Compare view of the 5 candidate runs (`val_rmse`) · **SS17** Model Registry version 1 with alias and tags.
> *Save as* `SS12_mlflow_runs.png` … `SS17_model_registry_v1.png` · *Proves:* full experiment tracking, comparison, model registry (§3.3).

### C4. Quality-gate failure demo
1. `configs\pipeline_config.yaml`: change `min_test_r2: 0.50` to `0.99`, save.
2. `python -m src.models.evaluate; echo "exit code: $LASTEXITCODE"` → `min_test_r2 FAILED`, `QUALITY GATE FAILED -> model NOT registered`, `exit code: 1`. The registry still has only Version 1.
3. `Copy-Item reports\evaluation_report.json docs\evidence\evaluation_report_FAILED_gate_demo.json`
4. `git restore configs\pipeline_config.yaml reports\evaluation_report.json`, then `dvc status` → up to date.

> 📸 **SS18** · *Save:* `SS18_quality_gate_failed.png` · *Proves:* failing models are not registered or deployed (§3.5).

### C5. Promote, predict, version the champion, tag v1
```powershell
python -m src.models.promote
python -m src.models.predict
dvc add models/champion
git add models/champion.dvc models/.gitignore
git commit -m "Promote model v1 to champion"
dvc push
git tag -a data-v1 -m "Data v1 (to 2016-02-29) + champion v1"
git push --follow-tags
```
**Expected:** `Version 1 is now CHAMPION`, then a 12-row forecast table with `alert` and `model_version` columns, and DagsHub/MLflow shows alias `@champion`.

> 📸 **SS19** · promote + prediction table · *Save:* `SS19_promote_predict.png` · *Proves:* controlled promotion; prediction logic.

---

## Part 7. Phase D: Tests, CI/CD, pull requests  *(Student 2)*

### D1. Run the tests locally
```powershell
ruff check src pipelines tests feature_store scripts
pytest -m "not regression" -v
pytest -m regression -v
```
**Expected:** `All checks passed!`; then about **65 passed, 1 skipped** (takes about 1 minute; the Airflow DAG test is skipped on your PC because Airflow runs only in Docker, and it's checked inside the Airflow container in Phase G); then **2 passed** (the real champion meets the gate, and its metrics reproduce exactly).

| Test file | Category (§3.5) |
|---|---|
| `test_features.py` | unit tests (preprocessing) + training/serving skew |
| `test_data.py` | data tests (schema, missing, types, invalid records, ingestion parsing) |
| `test_model.py` | model tests (shape, valid predictions, metrics, gate logic) |
| `test_pipeline.py` | integration test (all modules together) |
| `test_regression.py` | regression tests (quality deterioration of the real model) |
| `test_api.py` | API tests (endpoints, validation, status codes, auth, limits, metrics, safe logging) |
| `test_feature_store.py` | feature store (schema, keys, timestamps, freshness, nulls, offline/online retrieval, skew) |
| `test_bentoml.py`, `test_monitoring.py` | BentoML logic + schema, Evidently drift, performance with labels, retraining trigger |
| `test_drift.py`, `test_storage.py`, `test_orchestration.py` | drift decision, storage, Kubeflow/Airflow definitions |

> 📸 **SS20** · pytest summary lines · *Save:* `SS20_pytest_local.png` · *Proves:* automated tests (§3.5).

### D2. CI on GitHub
GitHub → **Actions** → the run for your last push → all 5 jobs green: *Lint and security scan* → *Unit, data, model and integration tests* → *Model quality gate* → *API container - build, run and test (Flask + BentoML)* → *Build (and on main, publish) the ML image*. The API container job builds the Flask image and the BentoML container **on GitHub's machine**, starts them and sends real requests. That proves the container runs the same on another machine (§3.7). Open a job to see its logs; download the `test-results` artifact.

> 📸 **SS21** · the workflow run graph (5 green jobs) · *Save:* `SS21_ci_green.png` · *Proves:* CI on push (§3.6).

### D3. Protect `main`
GitHub → **Settings → Branches → Add classic branch protection rule** → Branch name pattern `main` → tick **Require a pull request before merging** (set required approvals to 0, since you're working alone) and **Require status checks to pass before merging** → search for and add the 5 job names above → **Create**.

> 📸 **SS22** · the protection rule · *Save:* `SS22_branch_protection.png` · *Proves:* failing checks block merges (§3.6).

### D4. A real pull request
```powershell
git checkout -b docs/evidence-phase-a-c
git add docs
git commit -m "Add environment evidence and screenshots for phases A-C"
git push -u origin docs/evidence-phase-a-c
```
GitHub shows **Compare & pull request**. Click it, fill in the template, **Create pull request**, wait for the 4 checks to go green, then **Squash and merge** → **Delete branch**. Locally:
```powershell
git checkout main
git pull
git branch -d docs/evidence-phase-a-c
```

> 📸 **SS23** · the PR page with green checks · *Save:* `SS23_pr_green.png` · *Proves:* branches + PRs (§3.2).

### D5. A failing pull request (quality gate blocks it)
```powershell
git checkout -b demo/failing-quality-gate
```
Change `min_test_r2: 0.50` to `0.99` in `configs\pipeline_config.yaml`, then:
```powershell
git commit -am "Demo: raise R2 requirement to 0.99"
git push -u origin demo/failing-quality-gate
```
Open the PR. **Expected:** *Model quality gate* goes **red** (`test_champion_still_passes_quality_gate FAILED`), the container and image jobs are skipped, and the merge button says merging is blocked.

> 📸 **SS24** · the red check + blocked merge · *Save:* `SS24_pr_blocked_by_gate.png` · *Proves:* "a quality-gate failure prevents deployment" (acceptance criterion).

Close the PR without merging (**Close pull request**), delete the branch on GitHub, then:
```powershell
git checkout main
git branch -D demo/failing-quality-gate
```

### D6. Published image
After the merge in D4, the `main` run pushes the image. GitHub profile → **Packages** → `air-quality-ml` (tags: commit SHA + `latest`).

> 📸 **SS25** · *Save:* `SS25_ghcr_image.png` · *Proves:* image published to a registry after checks pass (§3.6).

---

## Part 8. Phase E: Data v2 via PR, merge conflicts, time travel, rollback  *(Student 1 + Student 2)*

### E1. New data on a branch
```powershell
git checkout -b data/v2
```
Edit `configs\pipeline_config.yaml`: `end_date: "2017-02-28"`. Then:
```powershell
git commit -am "Config: extend data window to 2017-02-28 (data v2)"
python -m src.data.ingestion
dvc add data/raw
git add data/raw.dvc
git commit -m "Data v2: raw data to 2017-02-28"
dvc repro
```
**Expected:** `Saved 420768 rows`; `dvc repro` reruns **all** stages (the data changed), and evaluate prints `Current champion v1 on same test set: RMSE=...` and registers **version 2**.
```powershell
git add dvc.lock reports
git commit -m "Pipeline run on data v2"
python -m src.models.promote
```
**Two valid outcomes:** `Version 2 is now CHAMPION` (better) or `... WORSE than champion ... NOT promoted` (the system doesn't blindly promote). If it was promoted:
```powershell
dvc add models/champion
git add models/champion.dvc
git commit -m "Promote model v2 to champion"
```
Then:
```powershell
dvc push
git push -u origin data/v2
```
Open the PR → green → **Squash and merge**. Locally:
```powershell
git checkout main
git pull
dvc pull
git tag -a data-v2 -m "Data v2 (to 2017-02-28)"
git push --tags
```

> 📸 **SS26** · `dvc repro` evaluate output with champion comparison + promote decision · **SS27** registry with versions 1 and 2 · **SS28** the merged data PR showing the changes to `data/raw.dvc` and `dvc.lock` · *Save:* `SS26_v2_repro_promote.png`, `SS27_registry_v1_v2.png`, `SS28_data_pr.png`.

### E2. Merge-conflict demo with `.dvc` files (local, throw-away branches)
```powershell
git checkout -b demo/conflict-a
python -m src.data.ingestion --end-date 2016-08-31
dvc add data/raw
git commit -am "Demo A: data to 2016-08-31"
git checkout main
dvc checkout
git checkout -b demo/conflict-b
python -m src.data.ingestion --end-date 2016-11-30
dvc add data/raw
git commit -am "Demo B: data to 2016-11-30"
git merge demo/conflict-a
```
**Expected:** `CONFLICT (content): Merge conflict in data/raw.dvc` (and in `reports/ingestion_summary.json`). Open `data/raw.dvc` in VS Code: two md5 blocks between `<<<<<<<`, `=======` and `>>>>>>>`.

> 📸 **SS29** · VS Code showing the conflict in `data/raw.dvc` · *Save:* `SS29_dvc_merge_conflict.png`.

Resolve it following `docs/git_workflow.md` (keep version A):
```powershell
git checkout --theirs data/raw.dvc reports/ingestion_summary.json
dvc checkout data/raw.dvc
git add data/raw.dvc reports/ingestion_summary.json
git commit -m "Resolve data/raw.dvc conflict: keep demo A data version"
python -c "import pandas as pd; print(pd.read_csv('data/raw/beijing_air_quality_raw.csv')['datetime'].max())"
```
**Expected:** `2016-08-31 23:00:00`.

> 📸 **SS30** · the resolution commands + the date + `git log --oneline --graph -5` · *Save:* `SS30_conflict_resolved.png` · *Proves:* documented handling of `.dvc` merge conflicts (§3.2).

Clean up (the demo never reaches GitHub):
```powershell
git checkout main
dvc checkout
git branch -D demo/conflict-a demo/conflict-b
```

### E3. Restore an earlier code + data version
```powershell
git checkout data-v1
dvc checkout
python -c "import pandas as pd; d=pd.read_csv('data/raw/beijing_air_quality_raw.csv'); print(len(d), d['datetime'].max())"
Select-String -Path models\champion\model_metadata.json -Pattern '"model_version"'
git checkout main
dvc checkout
python -c "import pandas as pd; d=pd.read_csv('data/raw/beijing_air_quality_raw.csv'); print(len(d), d['datetime'].max())"
```
**Expected:** `315648 2016-02-29 23:00:00` and model version 1, then `420768 2017-02-28 23:00:00`.

> 📸 **SS31** · *Save:* `SS31_dvc_time_travel.png` · *Proves:* "retrieving an earlier code version and its dataset" (§3.2, acceptance criterion 2).

### E4. Rollback demo
```powershell
python -m src.models.promote --list
python -m src.models.promote --version 1
python -m src.models.promote --list
```
Now put back the correct champion: `python -m src.models.promote --version <the champion you had>`, then `dvc checkout models/champion`. **Expected:** the `champion` alias moves to version 1 and then back.

> 📸 **SS32** · *Save:* `SS32_rollback.png` · *Proves:* rollback (§3.12 deliverables).

---

## Part 9. Phase F: Kubeflow Pipelines on kind  *(Student 2)*

Use **two terminals**. Terminal 1 is your normal VS Code terminal (venv active). Terminal 2 keeps the port-forward running.

### F1. Create the cluster
```powershell
kind create cluster --name aq-kfp
kubectl cluster-info --context kind-aq-kfp
```
**Expected:** `Kubernetes control plane is running at https://127.0.0.1:xxxxx`.

### F2. Install Kubeflow Pipelines 2.18.2 (standalone)
```powershell
$env:PIPELINE_VERSION="2.18.2"
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$env:PIPELINE_VERSION"
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/dev?ref=$env:PIPELINE_VERSION"
kubectl get pods -n kubeflow
```
Repeat `kubectl get pods -n kubeflow` every minute until **every pod is `Running`** (usually 5–15 minutes; restarts and `CrashLoopBackOff` early on are normal while the database starts).
**Troubleshooting:** pods keep crashing after 20 minutes → use the alternative manifest from the official docs: `kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$env:PIPELINE_VERSION"`. `Pending` pods → not enough memory (check `.wslconfig`).

> 📸 **SS33** · `kubectl get pods -n kubeflow` all Running · *Save:* `SS33_kfp_pods.png`.

### F3. Open the Kubeflow UI (Terminal 2)
```powershell
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8888:80 --address 0.0.0.0
```
Leave it running. If Windows Firewall asks, allow access on **private networks**. Open http://localhost:8888.

### F4. Build the ML image and load it into the cluster (Terminal 1)
```powershell
docker build -f docker/Dockerfile.ml -t air-quality-ml:0.1.0 .
kind load docker-image air-quality-ml:0.1.0 --name aq-kfp
```
**Expected:** the build ends with `ML image OK` (5–10 minutes the first time), then `Image: "air-quality-ml:0.1.0" ... loading...`.

### F5. Give the pods your DagsHub credentials (Kubernetes secret)
```powershell
kubectl create secret generic aq-credentials -n kubeflow --from-env-file=.env
kubectl describe secret aq-credentials -n kubeflow
```
**Expected:** six keys listed with byte sizes. The values are never shown, and nothing is stored in Git or the image.

### F6. Run the pipeline
```powershell
python -m src.data.storage upload --file data/raw/beijing_air_quality_raw.csv --key raw/manual/beijing_air_quality_raw.csv
python -m pipelines.kubeflow.run_pipeline --raw-key raw/manual/beijing_air_quality_raw.csv --wait
```
**Expected:** `Submitted Kubeflow run 'air-quality-...'` plus a link. In the UI (**Runs**) the graph shows: *A. preprocess + split* → five parallel *B.* pods → *C. evaluate + quality gate + register* → *quality-gate-passed* → *D. package approved model*. It takes 20–40 minutes, then `Kubeflow run finished with state: SUCCEEDED`.
* Click a component → **Input/Output** shows the artifacts (e.g. `train_data` from preprocess is the input of every train pod). **Logs** shows our logger output.
* MLflow on DagsHub: new runs with tag `orchestrator=kubeflow`, and a new registry version with tag `kfp_packaged=true`.

**Troubleshooting:** `ImagePullBackOff` → repeat `kind load docker-image air-quality-ml:0.1.0 --name aq-kfp`. `CreateContainerConfigError` → the secret is missing (F5). `OOMKilled` on random_forest → give WSL more memory, or set `random_forest.n_estimators: 50`, rebuild the image (F4) and rerun. MLflow `401` inside pods → check `.env` (LF line endings, no quotes), then `kubectl delete secret aq-credentials -n kubeflow` and recreate it. Connection refused → Terminal 2's port-forward stopped; start it again.

> 📸 **SS34** run graph all green · **SS35** a train pod's Input/Output artifacts · **SS36** evaluate pod logs (gate PASSED) · **SS37** MLflow runs with `orchestrator=kubeflow` · *Save:* `SS34_kfp_run_graph.png` … `SS37_mlflow_from_kubeflow.png` · *Proves:* Kubeflow component graph, parallel pods, conditional execution, outputs feeding later stages (§3.4, §3.11).

---

## Part 10. Phase G: Airflow orchestration  *(Student 2)*

Keep Terminal 2 (port-forward) running: Airflow reaches Kubeflow through it.

### G1. Start Airflow
```powershell
docker compose -f pipelines/airflow/docker-compose.yaml up -d --build
docker compose -f pipelines/airflow/docker-compose.yaml ps
```
**Expected:** the first build takes 10–15 minutes. Then `postgres`, `airflow-apiserver`, `airflow-scheduler` and `airflow-dag-processor` show `Up (healthy)` (wait about 2 minutes), and `airflow-init` shows `Exited (0)`.
**Troubleshooting:** `env file ... .env not found` → run the command from the project root, with `.env` present. apiserver unhealthy → `docker compose -f pipelines/airflow/docker-compose.yaml logs airflow-apiserver --tail 50`.

**DAG test inside the container** (the test that was skipped on your PC):
```powershell
docker compose -f pipelines/airflow/docker-compose.yaml exec airflow-scheduler bash -c "airflow dags list-import-errors; airflow dags list | grep air_quality"
```
**Expected:** `No data found` for import errors, and the DAG listed.

> 📸 **SS38** · `docker compose ps` healthy · *Save:* `SS38_airflow_containers.png`.

### G2. Open the UI
Go to http://localhost:8080 and log in with `airflow` / `airflow`. Open **Dags** → `air_quality_ml_orchestrator`, switch the **toggle** on (unpause), then open the **Graph** view.

> 📸 **SS39** · the DAG graph (branch visible) · *Save:* `SS39_airflow_dag_graph.png` · *Proves:* DAG with dependencies (§3.11).

### G3. Run 1: no retraining needed
Click **Trigger**, keep the defaults (`end_date 2017-02-28`, `force_retrain false`), then **Trigger**. **Expected (about 2 minutes):** `ingest_data`, `validate_data`, `check_drift` and `decide_retraining` succeed; `upload_validated_data` and `trigger_kubeflow_pipeline` are **skipped** (pink); `skip_retraining` and `pipeline_summary` succeed. The `check_drift` log shows `RETRAIN RECOMMENDED: False (no drift, no new data)`.

> 📸 **SS40** · graph of this run + the `check_drift` log · *Save:* `SS40_airflow_skip_branch.png` · *Proves:* conditional execution.

### G4. Run 2: retraining triggers Kubeflow
**Trigger** with `force_retrain` = **true**. **Expected:** the upload task's log shows `Uploaded ... -> s3://air-quality-mlops/raw/<timestamp>/...`; `trigger_kubeflow_pipeline` logs `Submitted Kubeflow run`, and a new run appears in the Kubeflow UI. The task waits until KFP finishes (20–40 minutes), then `pipeline_summary` succeeds.

> 📸 **SS41** Airflow graph all green · **SS42** Kubeflow UI showing the run started by Airflow · **SS43** `trigger_kubeflow_pipeline` log · *Save:* `SS41`–`SS43_*.png` · *Proves:* "Airflow programmatically triggers the Kubeflow Pipeline", end to end from a single DAG trigger (§3.4).

### G5. Run 3: retries
Stop the port-forward (Terminal 2: **Ctrl+C**) and **Trigger** with `force_retrain=true`. When `trigger_kubeflow_pipeline` turns **up_for_retry** (yellow), take the screenshot, then **start the port-forward again** within a minute. The next attempt succeeds, and the task's log has entries for attempts 1 and 2.

> 📸 **SS44** · task in up_for_retry + log of the failed attempt · *Save:* `SS44_airflow_retry.png` · *Proves:* retries and logging (§3.11).

### G6. Schedule
DAG page → details show **Schedule `@weekly`** and the next run time. That's the scheduled-retraining requirement. The drift/new-data check is the defined trigger condition (§3.12).

### G7. Stop when done
```powershell
docker compose -f pipelines/airflow/docker-compose.yaml down
```
Your work is kept in Docker volumes; use `down -v` to delete it. Stop the port-forward with Ctrl+C. `kind delete cluster --name aq-kfp` removes Kubeflow when you're completely finished. It's all local, so there are no cloud costs.

---

## Part 11. Interim evidence pull request (end of Phases A–G)
```powershell
git checkout -b docs/evidence-phases-a-g
git log --oneline --graph --decorate --all > docs\evidence\git_log.txt
dvc status > docs\evidence\dvc_status.txt
python -m src.models.promote --list *> docs\evidence\model_registry_versions.txt
Copy-Item logs\pipeline.log docs\evidence\pipeline_log.txt
git add docs pipelines/kubeflow/compiled_pipeline.yaml
git commit -m "Add evidence for phases A-G and compiled Kubeflow pipeline"
git push -u origin docs/evidence-phases-a-g
```
Open the PR → green → merge → `git checkout main; git pull`.

> Phases A–G complete Student 1 and Student 2. Phases H–O below cover the feature store, serving, deployment and monitoring (Student 3), then the demo and report.



---

## Part 12. Phase H: Feature store with Feast  *(Section 12.1)*

You need `data/processed` (from Phase C/E; `dvc pull` if missing).

### H1. Export, register, materialize, query, check skew
```powershell
python -m feature_store.materialize --check
```
**Expected (1–2 minutes):**
* `Feature source written: ... rows, 43 features`
* `Feast repo applied (project air_quality, feature view pm25_station_features)`
* `Materializing 1 feature views ... into the sqlite online store`
* an **ONLINE features** table (latest row per station)
* `Feature repo version (feast_repo_hash): ...`
* `Training/serving skew check: 500 rows, max |parquet - feast| = 0.000000 -> OK`
* a freshness table (age in hours)

The ages are huge because the dataset ends in 2017. The check correctly reports these features as stale; in production the expectation is under 2 hours.

```powershell
cd feature_store\feature_repo
feast entities list
feast feature-views list
cd ..\..
```

> 📸 **SS45** · materialize output (online table + skew OK + freshness) · `SS45_feast_materialize.png` · *Proves:* offline → online materialization, online query, skew and freshness checks.
> 📸 **SS46** · `feast feature-views list` / `entities list` · `SS46_feast_definitions.png` · *Proves:* feature definitions, entity, registry.

### H2. Train from the offline store (historical retrieval)
```powershell
$env:AQ_FEATURE_SOURCE="feast"
python -m src.models.train --models xgboost
Remove-Item Env:AQ_FEATURE_SOURCE
```
**Expected (4–6 minutes):** `Fetching 3000 train rows from the Feast offline store ...`, then `Fetching 1500 val rows ...`, then an `xgboost val_RMSE=...` line. In MLflow the run has tags `feature_source=feast`, `feast_repo_hash=...` and `candidate=false`.

This run uses a sample because the local file offline store is slow for large joins (see `docs/feature_store.md`). It's a demonstration of the training path, so it's marked as never deployable.

### H3. Feature-store tests
```powershell
pytest tests/test_feature_store.py -v
```
**Expected:** 6 passed (schema, entity keys, UTC event timestamps, no nulls, feature view definition, offline retrieval equals training data, online retrieval returns the latest row, freshness, invalid entity).

> 📸 **SS47** · MLflow run with `feature_source=feast` + test output · `SS47_feast_training_and_tests.png`.

---

## Part 13. Phase I: Flask REST API locally  *(Student 3)*

### I1. Example requests
```powershell
python scripts/make_example_requests.py
```
This creates `docs/examples/predict_request.json` (30 hours × 2 stations from your real data), `predict_request_invalid.json` and `predict_request_feature_store.json`.

### I2. Start the API (Terminal 2)
```powershell
.\.venv\Scripts\Activate.ps1
python -m src.serving.app
```
**Expected:** `Loaded model air-quality-pm25-forecaster version N (xgboost) from local`, then `Running on http://127.0.0.1:8000`. This is development mode (`APP_ENV=dev`), so no API key is needed.

### I3. Call it (Terminal 1)
```powershell
curl.exe -s http://localhost:8000/health
curl.exe -s http://localhost:8000/model-info
curl.exe -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" --data "@docs/examples/predict_request.json"
curl.exe -s -o NUL -w "%{http_code}`n" -X POST http://localhost:8000/predict -H "Content-Type: application/json" --data "@docs/examples/predict_request_invalid.json"
curl.exe -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" --data "@docs/examples/predict_request_feature_store.json"
curl.exe -s -o NUL -w "%{http_code}`n" http://localhost:8000/predict
curl.exe -s http://localhost:8000/metrics | Select-String "aq_"
```
**Expected:**
* health: `"status": "ok", "model_version": "N"`
* predict: 2 forecasts with `forecast_for` 6 h after `observed_at`, plus `alert` and `model_version`
* invalid: `422`
* feature-store mode: forecasts **built from the Feast online store** (needs Phase H)
* GET on `/predict`: `405`
* metrics: `aq_api_requests_total`, `aq_predictions_total{model_version=...}` and so on

Optional: in **Postman**, create a POST request to `http://localhost:8000/predict`, Body → raw → JSON, and paste the file contents.

### I4. API tests
```powershell
pytest tests/test_api.py -v
```
**Expected:** 22 passed (status codes 200/400/401/404/405/413/422/429/503, prod API key, rate limit, feedback, metrics, request bodies never logged).

Stop the dev server with **Ctrl+C** in Terminal 2.

> 📸 **SS48** · the curl outputs (health, predict, 422, feature-store mode) · `SS48_api_curl_demo.png` · *Proves:* API endpoints, validation, request/response examples (§3.8).
> 📸 **SS49** · `pytest tests/test_api.py -v` · `SS49_api_tests.png` · *Proves:* automated API tests.

---

## Part 14. Phase J: Docker Compose + Prometheus + Grafana + alerts + Evidently  *(Student 3)*

**Free memory first:** `docker compose -f pipelines/airflow/docker-compose.yaml down` (stops Airflow; your data is kept) and `docker stop aq-kfp-control-plane` (pauses the kind cluster; restart it later with `docker start aq-kfp-control-plane`).

### J1. Start the stack
```powershell
docker compose up -d --build
docker compose ps
```
**Expected:** the first build takes 3–6 minutes. `api` (healthy), `prometheus` and `grafana` are Up.
**Verify:**
* `curl.exe -s http://localhost:8000/health`
* http://localhost:9090/targets: `air-quality-api` is **UP**
* http://localhost:9090/alerts: 6 rules, all **Inactive**
* http://localhost:3000: log in as `admin` with the `GRAFANA_ADMIN_PASSWORD` from `.env` → **Dashboards → Air Quality MLOps → Air Quality API - Operations & Model Monitoring**

**Troubleshooting:** `api` keeps restarting → `docker compose logs api` (usually `models/champion` is missing: run `dvc pull models/champion` and `docker compose up -d --build`). Grafana login fails → the password is taken from `.env` the first time Grafana starts; reset with `docker compose down -v` and `up -d`.

> 📸 **SS50** · `docker compose ps` + Prometheus Targets UP · `SS50_compose_prometheus.png` · *Proves:* multi-container setup (§3.7), Prometheus scraping.

### J2. Normal traffic → dashboard
```powershell
python scripts/load_test.py --mode normal --minutes 3
```
**Expected:** `HTTP status counts: {200: ~350}`. The Grafana panels fill in: request rate, latency p50/p95/p99, predictions by model version, CPU/memory, health = 1.

> 📸 **SS51** · the full Grafana dashboard with data · `SS51_grafana_dashboard.png` · *Proves:* dashboard of request rate, errors, latency, health, model version, resources (§3.12A).

### J3. Create a Grafana alert rule (UI)
Grafana → **Alerting → Alert rules → New alert rule**:
1. Name: `High API error rate`.
2. Query: data source **Prometheus**, switch to **Code**, and paste:
   `sum(rate(aq_api_errors_total[2m])) / clamp_min(sum(rate(aq_api_requests_total[2m])), 0.001)`
3. Expressions / alert condition: **Threshold → IS ABOVE 0.05**.
4. Folder **Air Quality MLOps**; evaluation group: new group `api-alerts`, interval **30s**; pending period **1m**.
5. **Save rule and exit**.

### J4. Error burst → alerts fire
```powershell
python scripts/load_test.py --mode errors --minutes 4
```
**Expected:** about 40% of requests return 400/422. Within 1–2 minutes Prometheus **Alerts** shows `HighErrorRate` as *Pending*, then **Firing**, and the Grafana alert rule shows **Firing**. The *Data-quality failures* panel shows the rejection reasons.

> 📸 **SS52** · Prometheus Alerts page with HighErrorRate FIRING · `SS52_prometheus_alert_firing.png`
> 📸 **SS53** · Grafana alert rule in Firing state + error-rate panel above the red line · `SS53_grafana_alert_firing.png` · *Proves:* "at least one alert is demonstrated" (acceptance criterion).

### J5. Simulated drift → drift alert
```powershell
python scripts/load_test.py --mode drift --minutes 3
```
**Expected:** the *Input drift (PSI)* panel rises above 0.2 for pm25/pm10/no2/co/wspm, and the `InputDataDrift` alert fires.

### J6. Ground-truth feedback → live performance metric
```powershell
python scripts/load_test.py --mode feedback
```
**Expected:** `feedback sent for ~195 forecasts`, and the *Model error with ground truth* panel shows a rolling MAE.

> 📸 **SS54** · drift panel above threshold + InputDataDrift firing + MAE panel · `SS54_drift_and_feedback.png` · *Proves:* drift monitoring and performance once labels are available (§3.12).

### J7. Offline Evidently report + retraining decision
```powershell
python -m src.monitoring.monitor --predictions logs/api/predictions.jsonl --reference data/processed/train.parquet --actuals data/raw/beijing_air_quality_raw.csv
start reports\monitoring\evidently_report.html
Get-Content reports\monitoring\monitoring_summary.json
```
**Expected:** `Drift share 0.xx (drifted: [...])`, plus performance per model version from ground truth, then `RETRAIN RECOMMENDED: True -> data drift ...`. The Evidently report opens in your browser.

> 📸 **SS55** · the Evidently report (drift table) · `SS55_evidently_report.png`
> 📸 **SS56** · terminal with the monitor output (RETRAIN RECOMMENDED) · `SS56_monitor_decision.png` · *Proves:* Evidently data-drift and data-quality checks, and a defined retraining trigger.

### J8. Development vs production configuration
```powershell
$env:APP_ENV="prod"
docker compose up -d api
curl.exe -s -o NUL -w "%{http_code}`n" -X POST http://localhost:8000/predict -H "Content-Type: application/json" --data "@docs/examples/predict_request.json"
Remove-Item Env:APP_ENV
docker compose up -d api
```
**Expected:** `401`. In prod mode the API needs the key (Compose reads `API_KEY` from `.env`). Settings come from `configs/serving_config.yaml` (`dev`/`prod` sections).

Stop when done: `docker compose down`. Keep `logs/api/predictions.jsonl`, since Phase N uses it.

---

## Part 15. Phase K: BentoML  *(Section 12.2)*

### K1. Package the approved model straight from the MLflow registry
```powershell
python -m src.serving.bento_package --source mlflow
bentoml models list
```
**Expected:** `Saved BentoML model air_quality_pm25:<tag> (registry version N)`. The packaging script resolves `models:/air-quality-pm25-forecaster@champion` to a **fixed version** (that's how a known approved version is selected), then imports it. If you're offline, `--source local` uses `models/champion/`.

### K2. Build the versioned Bento and run it as a container
```powershell
bentoml build
bentoml list
bentoml containerize air_quality_forecaster:latest -t air-quality-bento:local
docker run --rm -d --name bento -p 3000:3000 air-quality-bento:local
```
After about 20 seconds:
```powershell
curl.exe -s http://localhost:3000/readyz
curl.exe -s -X POST http://localhost:3000/predict -H "Content-Type: application/json" --data "@docs/examples/bentoml_request.json"
curl.exe -s -X POST http://localhost:3000/model_info -H "Content-Type: application/json" --data "{}"
curl.exe -s -o NUL -w "%{http_code}`n" -X POST http://localhost:3000/predict -H "Content-Type: application/json" --data "@docs/examples/predict_request_invalid.json"
docker stop bento
```
**Expected:** readyz `OK`; predict returns forecasts with `model_version` and `bento_model_tag`; `model_info` shows the registry version; the invalid request gets `400` (the schema rejects `pm25=99999`).

On Windows, run the Bento in Docker as shown. `bentoml serve` directly on Windows may not work.

**How it is promoted:** the CI job *API container* runs the same `bento_package → build → containerize → run → request` sequence on every push. For production, the Bento image would be pushed to ECR exactly like the Flask image in `deploy.yml`.

> 📸 **SS57** · `bentoml list` + container predict + 400 on invalid input · `SS57_bentoml.png` · *Proves:* BentoML packaging, serving, validation, model version metadata, Docker.

---

## Part 16. Phase L: Kubernetes scaling and self-healing  *(Student 3)*

```powershell
docker start aq-kfp-control-plane
kubectl cluster-info --context kind-aq-kfp
```
If you deleted that cluster, run `kind create cluster --name aq-kfp` instead.

### L1. Build and load the API image
```powershell
docker build -f docker/Dockerfile.api -t air-quality-api:0.1.0 .
kind load docker-image air-quality-api:0.1.0 --name aq-kfp
```

### L2. Deploy
```powershell
kubectl apply -f k8s/namespace.yaml
$key = (Select-String -Path .env -Pattern '^API_KEY=').Line.Split('=',2)[1]
kubectl create secret generic air-quality-api-secret -n aq-serving --from-literal=API_KEY=$key
kubectl apply -f k8s/api-configmap.yaml -f k8s/api-deployment.yaml -f k8s/api-service.yaml
kubectl rollout status deployment/air-quality-api -n aq-serving
kubectl get pods,svc -n aq-serving -o wide
```
**Expected:** `deployment "air-quality-api" successfully rolled out`, 3 pods `Running` and `1/1` ready, and the service `air-quality-api` (ClusterIP).

> 📸 **SS58** · pods + service · `SS58_k8s_deployment.png` · *Proves:* Deployment + Service with probes (§3.10).

### L3. Call it through the Service (Terminal 2: `kubectl port-forward -n aq-serving svc/air-quality-api 8001:80`)
```powershell
curl.exe -s http://localhost:8001/health
curl.exe -s -X POST http://localhost:8001/predict -H "Content-Type: application/json" -H "X-API-Key: $key" --data "@docs/examples/predict_request.json"
```

### L4. Load balancing across replicas
```powershell
kubectl run lb-test -n aq-serving --rm -i --restart=Never --image=curlimages/curl -- sh -c 'for i in $(seq 1 12); do curl -s http://air-quality-api/health; echo; done'
```
**Expected:** 12 health answers whose `served_by` values are **different pod names**, showing the Service spreading requests across replicas.

> 📸 **SS59** · the 12 responses with different `served_by` · `SS59_k8s_load_balancing.png`.

### L5. Scale out and in
```powershell
kubectl scale deployment/air-quality-api -n aq-serving --replicas=5
kubectl get pods -n aq-serving
kubectl scale deployment/air-quality-api -n aq-serving --replicas=3
```

> 📸 **SS60** · 5 running pods · `SS60_k8s_scaled.png` · *Proves:* scaling to multiple replicas.

### L6. Failure → restart and replacement
```powershell
$pod = kubectl get pods -n aq-serving -l app=air-quality-api -o jsonpath='{.items[0].metadata.name}'
kubectl exec -n aq-serving $pod -- python -c "import os,signal; os.kill(1, signal.SIGTERM)"
kubectl get pods -n aq-serving
kubectl delete pod -n aq-serving $pod
kubectl get pods -n aq-serving
kubectl describe pod -n aq-serving $pod | Select-String -Pattern "Restart|Liveness|Readiness"
```
**Expected:** after the kill, that pod's **RESTARTS** goes to 1 (the container was restarted). After the delete, a **new pod** with a new name appears, so there are still 3. The `describe` output shows the probe definitions and restart events. If `describe` says "not found", the pod has already been replaced, so run it on the new pod name.

> 📸 **SS61** · RESTARTS = 1, then the replacement pod · `SS61_k8s_self_healing.png` · *Proves:* "a failed container being restarted or replaced".

### L7. Rolling update and rollback
```powershell
kubectl rollout restart deployment/air-quality-api -n aq-serving
kubectl rollout status deployment/air-quality-api -n aq-serving
kubectl rollout history deployment/air-quality-api -n aq-serving
kubectl rollout undo deployment/air-quality-api -n aq-serving
```

### L8. Optional: autoscaling (HPA)
```powershell
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch deployment metrics-server -n kube-system --type=json --patch-file k8s/metrics-server-patch.json
kubectl apply -f k8s/api-hpa.yaml
kubectl get hpa -n aq-serving
```
After about a minute, TARGETS shows a CPU percentage.

Explain load balancing and the remaining limitations using `docs/kubernetes.md`. Clean up with `kubectl delete namespace aq-serving` and stop the port-forward.



---

## Part 17. Phase M: AWS deployment (ECR, ECS Fargate, S3, CloudWatch, Secrets Manager)  *(Student 3)*

Before starting: AWS account active, **budget alert created** (Part 2.4), region chosen, and the GitHub repository is **public** (environment approvals are free for public repositories).

### M1. Open CloudShell and get the code
AWS console (your region selected, top right) → the **CloudShell** icon (`>_`) in the top bar. In CloudShell:
```bash
git clone https://github.com/<your-github-user>/air-quality-mlops.git
cd air-quality-mlops
VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query "Vpcs[0].VpcId" --output text)
SUBNETS=$(aws ec2 describe-subnets --filters Name=vpc-id,Values=$VPC Name=default-for-az,Values=true --query "Subnets[0:2].SubnetId" --output text | tr '\t' ',')
echo "$VPC  $SUBNETS"
```
**Expected:** `vpc-...  subnet-...,subnet-...`. If the VPC shows `None`, run `aws ec2 create-default-vpc` and repeat.

On **your PC's browser**, open https://checkip.amazonaws.com. That's your public IP: only this IP will be able to reach the API.

### M2. Create all resources with CloudFormation (Infrastructure as Code)
```bash
aws cloudformation deploy --stack-name air-quality --template-file infra/aws/cloudformation.yaml \
  --capabilities CAPABILITY_IAM \
  --parameter-overrides VpcId=$VPC SubnetIds=$SUBNETS AllowedCidr=<YOUR.IP>/32 AlertEmail=<your-email>
aws cloudformation describe-stacks --stack-name air-quality --query "Stacks[0].Outputs" --output table
```
**Expected (3–5 minutes):** `Successfully created/updated stack`, then a table with `EcrRepositoryUri`, `ArtifactBucketName`, `ClusterName`, `ServiceName`, `TaskFamily`, `ApiKeySecretArn`, `LogGroupName`, `TaskExecutionRoleArn` and `TaskRoleArn`. The ECS service exists with **0 tasks**, so it costs nothing until the first deployment.

**Open your email and confirm the SNS subscription.** Otherwise alarms can't email you.

> 📸 **SS62** · CloudFormation stack (CREATE_COMPLETE) + outputs table · `SS62_cloudformation.png` · *Proves:* reproducible infrastructure (IaC), the documented services.

### M3. Least-privilege deploy user for GitHub Actions
```bash
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
OUT() { aws cloudformation describe-stacks --stack-name air-quality --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
sed -e "s/<ACCOUNT_ID>/$ACCOUNT/g" -e "s/<REGION>/$AWS_REGION/g" \
    -e "s#<TASK_EXECUTION_ROLE_ARN>#$(OUT TaskExecutionRoleArn)#" -e "s#<TASK_ROLE_ARN>#$(OUT TaskRoleArn)#" \
    infra/aws/github-deploy-policy.json > /tmp/deploy-policy.json
aws iam create-user --user-name github-deployer
aws iam put-user-policy --user-name github-deployer --policy-name air-quality-deploy --policy-document file:///tmp/deploy-policy.json
aws iam create-access-key --user-name github-deployer
```
The last command prints `AccessKeyId` and `SecretAccessKey`, **once**. Copy them straight into GitHub (M4) and nowhere else.

### M4. GitHub secrets, variables and the approval environment
GitHub repository → **Settings → Secrets and variables → Actions**:
* **Secrets:** `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` (from M3). `DAGSHUB_TOKEN` already exists.
* **Variables** tab: `AWS_REGION` (e.g. `us-east-1`), `ECR_REPOSITORY` = `air-quality-api`, `ECS_CLUSTER` = `air-quality-cluster`, `ECS_SERVICE` = `air-quality-api`, `ECS_TASK_FAMILY` = `air-quality-api`, `S3_BUCKET` = (output `ArtifactBucketName`), `API_SECRET_ARN` = (output `ApiKeySecretArn`).

**Settings → Environments → New environment** `production` → tick **Required reviewers** → add yourself (and your partner) → **Save protection rules**. This is the manual approval gate before production.

> 📸 **SS63** · Actions variables list (names visible, secret values hidden) + the `production` environment with a required reviewer · `SS63_github_aws_config.png` · *Proves:* no hard-coded credentials, a deployment approval gate (§3.6).

### M5. First deployment through CI/CD
Make a small real change on a branch (for example, fill in the AWS section of `REPORT.md`), open a PR, let CI go green, and **merge**. Then:
1. **Actions** → *CI* runs on `main` → when it's green, *Deploy to AWS* starts and shows **Waiting for review**.
2. Click **Review deployments → production → Approve and deploy**.
3. Watch the steps: DVC pull → **regression gate** → ECR login → build + push (tag = commit SHA) → model package to S3 → render task definition → **deploy (rolling, waits until stable)** → endpoint + `Container health: HEALTHY` in the summary. This takes 8–15 minutes.

**Troubleshooting:**
* `AccessDenied` → a variable or ARN in the policy is wrong (re-check M3/M4).
* The deploy step hangs, then the circuit breaker rolls back → CloudWatch log group `/ecs/air-quality-api` shows why (often a missing `models/champion`, so check that `dvc pull` worked).
* `CannotPullContainerError` → the image tag doesn't exist in ECR.

> 📸 **SS64** · the Deploy workflow run graph + summary (endpoint, HEALTHY) · `SS64_deploy_workflow.png`
> 📸 **SS65** · ECR repository (image tagged with the SHA, **scan** results) · `SS65_ecr_image_scan.png`
> 📸 **SS66** · ECS service with 1 running task (healthy) · `SS66_ecs_service.png` · *Proves:* image published to ECR after checks, GitHub Actions deploys to AWS (§6 steps 6–7).

### M6. Call the AWS endpoint from your PC
API key (CloudShell): `aws secretsmanager get-secret-value --secret-id air-quality/api-key --query SecretString --output text`

PC (PowerShell):
```powershell
$env:AWS_API="http://<public-ip-from-summary>:8000"
$env:AWS_KEY="<key>"
curl.exe -s "$env:AWS_API/health"
curl.exe -s -X POST "$env:AWS_API/predict" -H "Content-Type: application/json" -H "X-API-Key: $env:AWS_KEY" --data "@docs/examples/predict_request.json"
curl.exe -s -o NUL -w "%{http_code}`n" -X POST "$env:AWS_API/predict" -H "Content-Type: application/json" --data "@docs/examples/predict_request.json"
```
**Expected:** health `ok` with `"environment": "prod"`, a prediction JSON, then `401` without the key. From another network (for example, your phone's mobile data) the endpoint doesn't answer at all, because the security group only allows your IP.

> 📸 **SS67** · the three calls · `SS67_aws_prediction.png` · *Proves:* "deployed to AWS and can serve a valid prediction request" (acceptance criterion), with access control.

### M7. CloudWatch logs, metrics and an alarm
```powershell
$env:API_URL=$env:AWS_API; $env:API_KEY=$env:AWS_KEY
python scripts/load_test.py --mode errors --minutes 6 --rps 2
```
* **CloudWatch → Log groups → /ecs/air-quality-api**: JSON request lines (no request bodies).
* **Metrics → AirQualityApi → ApiErrors** rises.
* **Alarms → air-quality-api-errors** goes to **In alarm** within about 5 minutes, and the alert email arrives.
* **ECS → service → Metrics**: CPU and memory.
* **S3 → bucket → models/vN/**: the stored model package.

> 📸 **SS68** · the log group with JSON lines · `SS68_cloudwatch_logs.png`
> 📸 **SS69** · alarm In alarm + the email · `SS69_cloudwatch_alarm.png`
> 📸 **SS70** · the S3 model package · `SS70_s3_model_package.png` · *Proves:* CloudWatch logs and alarms, S3 artifact storage (§3.9, 3.12A).

### M8. Rollback on AWS
You need two deployed versions. Merge one more small change, approve, and let it deploy (a new image SHA). Then: **Actions → Deploy to AWS → Run workflow** → `image_tag` = the **previous** SHA (from the first run's summary, or the ECR image list) → Run → approve. The regression gate is skipped for rollbacks; the step logs `Rolling back to existing image ...`. ECS → service → **Deployments** shows the new task definition revision running the old image.

> 📸 **SS71** · the rollback run + ECS deployments list · `SS71_aws_rollback.png` · *Proves:* "deploy an approved candidate through CI/CD and demonstrate how to roll back".

### M9. Stop costs between demos
CloudShell: `aws ecs update-service --cluster air-quality-cluster --service air-quality-api --desired-count 0`. The next deployment sets it back to 1. Final deletion is in Part 22.

---

## Part 18. Phase N: End-to-end demonstration (retraining loop + rehearsal script)

### N1. Retraining triggered by monitoring
Free memory: `docker compose down`. Start the orchestration: `docker start aq-kfp-control-plane`, the **port-forward** (Terminal 2: `kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8888:80 --address 0.0.0.0`), and Airflow (`docker compose -f pipelines/airflow/docker-compose.yaml up -d`, then wait until it's healthy).
```powershell
python -m src.monitoring.monitor --predictions logs/api/predictions.jsonl --reference data/processed/train.parquet --actuals data/raw/beijing_air_quality_raw.csv --trigger-retraining
```
**Expected:** `RETRAIN RECOMMENDED: True ...`, then `Triggered Airflow DAG air_quality_ml_orchestrator -> run manual__...`. In Airflow the run has a **note** with the reason (drift). Because `force_retrain=true`, it uploads the data and **triggers Kubeflow**. Kubeflow trains and evaluates a **candidate**, and evaluate logs `Current champion vX on same test set` plus the gate result.

Then the **decision** (manual approval):
```powershell
python -m src.models.promote --list
python -m src.models.promote
```
`promote` promotes only if the candidate passed the gate and isn't worse than the champion. If it's promoted:
1. `git checkout -b retrain/promote-vN`
2. `dvc add models/champion`
3. commit `models/champion.dvc`
4. `dvc push`
5. push, then open a PR. CI runs the regression gate, then merge → Deploy (approval) → AWS runs the new champion.

> 📸 **SS72** · monitor output with the triggered run · `SS72_monitor_triggers_airflow.png`
> 📸 **SS73** · the Airflow run (note: drift) + the Kubeflow run it started · `SS73_retraining_run.png`
> 📸 **SS74** · the promote decision (candidate vs champion) · `SS74_candidate_decision.png` · *Proves:* retraining by a defined condition, candidate evaluation, controlled promotion (§3.12 A–C).

### N2. Demo script for the oral defence (about 20 minutes; rehearse it once)
| Min | Show | Requirement (§6 step) |
|---|---|---|
| 0–2 | Architecture diagram (`docs/architecture.md`), the problem, the dataset | overview |
| 2–4 | Open a PR → CI runs; show the earlier **blocked PR** (red quality gate) | 1, 2 |
| 4–6 | `dvc dag`, `dvc.lock`, `git checkout data-v1` + `dvc checkout` (old data back), then return to main | 3, reproducibility |
| 6–8 | DagsHub MLflow: runs, compare, tags (git commit, DVC hash, Feast hash), registry aliases | 4 |
| 8–9 | Quality gate pass + fail evidence; promotion and rollback (`promote --list`) | 5 |
| 9–11 | ECR image + scan, the Deploy workflow with approval, `curl` to AWS (200, then 401 without key) | 6, 7 |
| 11–14 | Grafana dashboard live (`load_test.py --mode normal`), an alert firing, the Evidently report, CloudWatch alarm | 8 |
| 14–17 | Airflow DAG (graph, retries, branch), the Kubeflow run graph, a monitoring-triggered retraining run | 9 |
| 17–19 | Kubernetes: 3 replicas, load balancing, kill a pod → restart; BentoML container; Feast online query | K8s, 12.1, 12.2 |
| 19–20 | Security measures + risk assessment; automated vs manual steps | 3.13, §6 |

Each team member should be able to run any row. The spec says all members must explain the whole workflow.

---

## Part 19. Phase O: Report, diagrams and submission

1. **Diagrams:** open `docs/architecture.md`, paste each Mermaid block into https://mermaid.live → **Actions → PNG** → save as `docs/screenshots/architecture.png` and `workflow.png`.
2. **Results:** `python -m src.models.report` (it runs as part of `dvc repro` too), then copy `reports/model_comparison.md` into `REPORT.md` section 5.
3. **Fill `REPORT.md`:** every `<...>` placeholder: names, URLs, endpoint, numbers, screenshots (`![caption](docs/screenshots/SS51_grafana_dashboard.png)`), limitations, and the **individual contribution statement**. Say honestly that the team has two members and who covered which role.
4. **Evidence:** in GitHub Actions, open one green and one red CI run → **⋯ → Download log archive** → save into `docs/evidence/`. Also save the Deploy run logs and the rollback run logs.
5. **Final PR:**
```powershell
git checkout -b docs/final-report
python -m src.models.promote --list *> docs\evidence\model_registry_versions.txt
git log --oneline --graph --decorate --all > docs\evidence\git_log.txt
dvc status > docs\evidence\dvc_status.txt
git add REPORT.md docs reports
git commit -m "Final report, diagrams and evidence"
git push -u origin docs/final-report
```
   Open the PR → CI green → merge.
6. **Submit:** the repository URL, `REPORT.md` (export it to PDF if required: VS Code extension *Markdown PDF* → right-click → Export (pdf)), the diagrams, and the evidence. Then do the cleanup in Part 22 (unless your instructor asks you to keep AWS running until grading).

---

## Part 20. Screenshot and evidence index

| Range | Phase | Shows |
|---|---|---|
| SS01 | setup | tools + libraries |
| SS02–SS04 | A | DagsHub connected, GitHub secret, DVC remote + connections |
| SS05–SS09 | B | ingestion, validation pass/fail, EDA, DVC v1 |
| SS10–SS19 | C | `dvc dag`, `dvc repro`, MLflow (runs, details, artifacts, tuning, compare, registry), gate failure, promote + predict |
| SS20–SS25 | D | local tests, CI green, branch protection, PR green, PR blocked, GHCR image |
| SS26–SS32 | E | data v2, registry v1+v2, data PR, `.dvc` conflict + resolution, time travel, rollback |
| SS33–SS37 | F | Kubeflow pods, run graph, artifacts, logs, MLflow runs from KFP |
| SS38–SS44 | G | Airflow containers, graph, skip branch, retrain branch + KFP, task log, retry |
| SS45–SS47 | H | Feast materialize + online + skew, definitions, training from Feast + tests |
| SS48–SS49 | I | API curl demo, API tests |
| SS50–SS56 | J | Compose + Prometheus, Grafana dashboard, alerts firing (Prometheus + Grafana), drift + feedback, Evidently, monitor decision |
| SS57 | K | BentoML |
| SS58–SS61 | L | K8s deployment, load balancing, scaling, self-healing |
| SS62–SS71 | M | CloudFormation, GitHub AWS config, deploy run, ECR + scan, ECS, AWS prediction, CloudWatch logs, alarm, S3 model, rollback |
| SS72–SS74 | N | monitoring-triggered retraining, Airflow + KFP run, candidate decision |

**Other evidence to keep:**
* `docs/evidence/` (pip freeze, failed-demo reports, git log, DVC status, registry versions, CI/CD log archives)
* `reports/` (all JSON reports, `model_comparison.md`, figures, `monitoring/`)
* `dvc.lock`, `pipelines/kubeflow/compiled_pipeline.yaml`
* the CloudFormation outputs

---

## Part 21. Final checklist: rubric and minimum acceptance criteria

| ✔ | Item | Evidence |
|---|---|---|
| ☐ | Problem, dataset, modular ML (6) | dataset card, `src/`, SS05–SS08 |
| ☐ | Git, DVC, DagsHub, reproducibility (9) | SS02–SS04, SS09, SS28–SS31, `docs/REPRODUCE.md` |
| ☐ | MLflow tracking, tuning, evaluation, registry (9) | SS11–SS19, SS27 |
| ☐ | Feast: definitions, offline/online, retrieval, quality validation (6) | SS45–SS47, `docs/feature_store.md` |
| ☐ | Airflow + Kubeflow: schedule, orchestration, retries, conditions (12) | SS33–SS44, SS73 |
| ☐ | Tests + CI/CD + code quality + security scanning (12) | SS20–SS25, workflow logs |
| ☐ | Docker, Flask API, BentoML, HF justification (10) | SS48–SS50, SS57, `docs/api.md` |
| ☐ | AWS: S3, ECR, ECS Fargate, CloudWatch (12) | SS62–SS71, `docs/aws_deployment.md` |
| ☐ | Kubernetes: deployment, service, scaling, health checks (6) | SS58–SS61, `docs/kubernetes.md` |
| ☐ | Monitoring, logging, drift, feedback, retraining strategy (6) | SS51–SS56, SS72–SS74, `docs/monitoring.md` |
| ☐ | Security, privacy, ethics, secrets, access control, scanning (2) | `docs/security.md`, SS03, SS63, SS65, SS67 |
| ☐ | Documentation, live demo, oral defence (10) | `README.md`, `REPORT.md`, Phase N script |
| ☐ | Acceptance: reproducible training pipeline | `dvc repro`, SS11 |
| ☐ | Acceptance: data + code versions recoverable | SS31 |
| ☐ | Acceptance: experiments in MLflow | SS12–SS16 |
| ☐ | Acceptance: tests in GitHub Actions; a quality-gate failure prevents deployment | SS21, SS24 |
| ☐ | Acceptance: Flask API in Docker | SS50 |
| ☐ | Acceptance: AWS serves a valid prediction | SS67 |
| ☐ | Acceptance: Kubernetes deployment + scaling | SS58–SS61 |
| ☐ | Acceptance: Airflow + Kubeflow demonstrated | SS34–SS44 |
| ☐ | Acceptance: Grafana + Prometheus working, alert shown, retraining by condition, candidate evaluation, promotion, rollback, security implemented | SS51–SS56, SS72–SS74, SS32, SS71 |
| ☐ | Acceptance: README lets someone else reproduce the main workflow | your partner follows `docs/REPRODUCE.md` once |

---

## Part 22. Cleanup (after grading)

**AWS** (CloudShell), in this order:
```bash
aws ecs update-service --cluster air-quality-cluster --service air-quality-api --desired-count 0
BUCKET=$(aws cloudformation describe-stacks --stack-name air-quality --query "Stacks[0].Outputs[?OutputKey=='ArtifactBucketName'].OutputValue" --output text)
echo $BUCKET
```
S3 console → that bucket → **Empty** (it's versioned; the console removes all versions) → confirm. Then:
```bash
aws cloudformation delete-stack --stack-name air-quality
aws cloudformation wait stack-delete-complete --stack-name air-quality
KEY=$(aws iam list-access-keys --user-name github-deployer --query "AccessKeyMetadata[0].AccessKeyId" --output text)
aws iam delete-access-key --user-name github-deployer --access-key-id $KEY
aws iam delete-user-policy --user-name github-deployer --policy-name air-quality-deploy
aws iam delete-user --user-name github-deployer
```
Finally, check **Tag Editor** / **Billing → Bills** a day later, and remove the AWS secrets from GitHub.

**Local:**
* `docker compose down -v`
* `docker compose -f pipelines/airflow/docker-compose.yaml down -v`
* `kind delete cluster --name aq-kfp`
* `docker image prune` (optional)

---

## Part 23. Troubleshooting (additions for Phases H–N)

| Problem | Fix |
|---|---|
| Feast `No online features for stations` | run `python -m feature_store.materialize` (after `dvc pull`) |
| Feast historical retrieval slow or using lots of memory | expected for the local file store; keep `AQ_FEAST_SAMPLE` small (default 3000) |
| API `Model not loaded` (503) | `dvc pull models/champion`; for Docker, rebuild the image |
| `curl.exe` sends a broken body | always use `--data "@file.json"`, not inline JSON, in PowerShell |
| Compose `api` unhealthy | `docker compose logs api`; check `models/champion/` exists before `--build` |
| Prometheus target DOWN | the API container isn't running or still starting; `docker compose ps` |
| Grafana shows "No data" | run `load_test.py`; set the time range to *Last 30 minutes*; refresh |
| Grafana alert never fires | the error rate must stay above 5% for the pending period; run errors mode longer |
| `bentoml containerize` fails | Docker Desktop must be running; retry `bentoml build` first |
| K8s pod `ErrImageNeverPull` / `ImagePullBackOff` | `kind load docker-image air-quality-api:0.1.0 --name aq-kfp` (tag must match) |
| K8s pod `CreateContainerConfigError` | the secret `air-quality-api-secret` is missing (L2) |
| CloudFormation `ROLLBACK_COMPLETE` | Events tab shows the reason; delete the stack and redeploy with fixed parameters |
| Deploy workflow skipped | it only runs after a **successful** CI run on `main` (or manually) |
| Endpoint unreachable from your PC | your IP changed: redeploy the stack with the new `AllowedCidr`, or update the security group rule |
| ECS task keeps stopping | CloudWatch logs; usually the model is missing in the image or the memory is too small |
| Airflow REST trigger `401` | the Airflow user/password in `.env` (`AIRFLOW_USERNAME` / `AIRFLOW_PASSWORD`) |

### Sources
* Dataset: Chen, S. (2017). Beijing Multi-Site Air Quality, UCI ML Repository, CC BY 4.0. https://doi.org/10.24432/C5RK5G
* DagsHub DVC storage: https://dagshub.com/docs/integration_guide/dvc/
* Kubeflow Pipelines installation: https://www.kubeflow.org/docs/components/pipelines/operator-guides/installation/
* Airflow Docker Compose: https://airflow.apache.org/docs/apache-airflow/stable/howto/docker-compose/index.html
* AWS Free Tier: https://aws.amazon.com/free/
* Project requirements: `MLOps_Course_Project_Requirements_1.pdf`
