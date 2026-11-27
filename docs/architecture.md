# Architecture and workflow diagrams

GitHub renders these Mermaid diagrams. For the report: paste each block into https://mermaid.live and export PNG.

## System architecture
```mermaid
flowchart LR
  subgraph Dev["Developer PC"]
    code["src/ + configs/"] --> git["Git"]
    dvc["DVC"]
  end
  git -->|push / PR| GH["GitHub"]
  GH -->|mirror| DH["DagsHub"]
  dvc -->|dvc push/pull| DHS[("DagsHub storage<br/>data + models")]
  subgraph DH2["DagsHub"]
    MLF["MLflow tracking<br/>+ Model Registry"]
    BUCKET[("S3-compatible bucket")]
  end
  GH --> CI["GitHub Actions CI<br/>lint, bandit, gitleaks, pytest,<br/>regression gate, containers"]
  CI --> GHCR[("GHCR: ML image")]
  CI -->|success on main| CD["deploy.yml<br/>approval + gate"]
  CD --> ECR[("Amazon ECR")]
  CD --> ECS["ECS Fargate<br/>Flask API"]
  ECS --> CW["CloudWatch logs/alarms"]
  CD --> S3[("Amazon S3<br/>model packages")]
  subgraph Local["Local Docker / kind"]
    AF["Airflow DAG<br/>ingest, validate, drift"] -->|upload| BUCKET
    AF -->|trigger| KFP["Kubeflow Pipelines<br/>preprocess, train x4, tune,<br/>evaluate, package"]
    KFP --> MLF
    API["Flask API (Compose / K8s)"] --> PROM["Prometheus"] --> GRAF["Grafana"]
    FEAST["Feast<br/>offline + online store"] --> API
    BENTO["BentoML service"]
  end
  MLF -->|"@champion"| API
  MLF --> BENTO
```

## ML lifecycle / automation workflow
```mermaid
flowchart TD
  A["1 Push / PR"] --> B["2 CI: lint + security + tests"]
  B -->|fail| X1["blocked"]
  B --> C["3 DVC: validate + process data"]
  C --> D["4 Train + tune -> MLflow"]
  D --> E{"5 Quality gate"}
  E -->|fail| X2["not registered"]
  E -->|pass| F["Register candidate"]
  F --> G{"Better than champion?"}
  G -->|no| X3["keep champion"]
  G -->|yes, human approves| H["Promote champion"]
  H --> I["6 Build image -> ECR"]
  I --> J{"Deployment approval"}
  J --> K["7 Deploy to ECS"]
  K --> L["8 Monitor: Prometheus, Grafana, CloudWatch, Evidently"]
  L -->|drift / errors / schedule| M["9 Airflow retraining -> Kubeflow"]
  M --> E
  K -.->|problem| R["Rollback: older image / registry version"]
```
Automated: 2, 3, 4, 5, 6, 8, scheduled 9. Manual approval gates: promotion to champion, production deployment, rollback.
