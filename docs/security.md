# Security, privacy and ethics

## Implemented measures
| Area | Measure |
|---|---|
| Secrets | `.env` and `.dvc/config.local` git-ignored; GitHub secrets for CI/CD; Secrets Manager for the API key; K8s Secret; gitleaks scan in CI |
| Least privilege | ECS task role limited to two S3 prefixes; deploy user limited to one ECR repo, ECS deploy and two roles; API container runs as non-root, capabilities dropped |
| Network | security group: only your IP on port 8000; outbound HTTPS only |
| Input validation | Pandera schema (types, ranges, categories), size limits (2 MB, 2000 rows), rate limit 120/min, API key, generic 500 messages |
| Safe logging | no request bodies or keys in logs; JSON request logs; prediction log rotation; CloudWatch retention 7 days; S3 log expiry 30 days |
| Vulnerability scanning | bandit (code), pip-audit (dependencies), Trivy (ML image), ECR scan on push (API image) |
| Reproducibility / audit | Git commit + DVC hashes + Feast repo hash on every MLflow run; registry versions with gate results; promotion timestamps |
| Licensing | UCI dataset CC BY 4.0, attribution in `docs/dataset_card.md` |
| Data protection | no personal data in the dataset; nothing sensitive is stored in the feature repository |

## Ethics, limitations, fairness, explainability
* Trained on Beijing 2013-2017 only; it must not be used for other cities without retraining and evaluation.
* Station-level fairness: errors differ between stations (suburban vs central); evaluate per station before use.
* Explainability: feature importance plots (MLflow artifacts) show which inputs drive forecasts (recent PM2.5 lags).
* Potential harm: a missed alert can expose vulnerable people; therefore alert recall is part of the quality gate
  and monitored; the system is decision support, not an official warning service.

## Risk assessment
| # | Risk | Likelihood / impact | Mitigation |
|---|---|---|---|
| 1 | Missed pollution alert (false negative) during an episode | medium / high | alert recall >= 0.6 in the quality gate; recall monitored with ground truth; conservative threshold; human review of promotions |
| 2 | Data drift or sensor failure produces wrong forecasts | medium / medium | Pandera validation rejects invalid inputs; PSI drift metric + Evidently report; alerts; retraining workflow |
| 3 | Leaked cloud credentials or API key | low / high | secrets only in GitHub secrets / Secrets Manager / .env (ignored); gitleaks; least-privilege IAM; key rotation by re-creating the secret |
| 4 | Unexpected AWS cost or exhausted credits | medium / medium | budget alert first; smallest Fargate size; desired count 0 when idle; no NAT/ALB; cleanup checklist |
| 5 | A worse model reaches production | low / high | quality gate, champion comparison, manual promotion, CI regression tests, deployment approval, ECS circuit breaker, rollback |
