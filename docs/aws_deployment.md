# AWS deployment (ECS Fargate) - services, access control, cost control, reproduction, cleanup

## Services used
| Capability | Service | Resource (CloudFormation `infra/aws/cloudformation.yaml`) |
|---|---|---|
| Container images | Amazon ECR (scan on push, keep last 10) | `air-quality-api` |
| API hosting | Amazon ECS on Fargate, 0.25 vCPU / 1 GB, 1 task, public IP, no load balancer | `air-quality-cluster` / `air-quality-api` |
| Model + log artifacts | Amazon S3 (private, encrypted, versioned, 30-day expiry for logs) | `air-quality-artifacts-<account>-<region>` |
| Logs, metrics, alarms | CloudWatch Logs (7-day retention), metric filters, 3 alarms -> SNS email | `/ecs/air-quality-api` |
| Secrets | AWS Secrets Manager (generated API key, injected into the container) | `air-quality/api-key` |
| Permissions | IAM: task execution role, task role (S3 prefixes only), GitHub deploy user (least privilege) | `infra/aws/github-deploy-policy.json` |
| Automated deployment | GitHub Actions `deploy.yml` (approval gate, regression gate, ECR push, ECS rolling deploy) | - |

## Access control
* Security group: port 8000 only from **your** IP (`AllowedCidr`, e.g. `203.0.113.7/32`); outbound only HTTPS.
* API key required (`X-API-Key`) for `/predict` and `/feedback`; `/health` and `/model-info` are public to the allowed IP.
* No credentials in GitHub code: AWS keys of a dedicated deploy user are GitHub **secrets**; the API key lives in
  Secrets Manager; the deploy user can only push to one ECR repo, update one service and pass two roles.

## Endpoint
`http://<public-ip>:8000` - printed in the deploy workflow summary; it changes when a new task starts
(no load balancer, to stay within the smallest practical/free resources). Production would add an ALB + HTTPS
(ACM certificate) + a fixed DNS name.

## Cost control
* Budget alert created **before** deployment (AWS Budgets, zero-spend or $5).
* Smallest Fargate size, one task, no NAT gateway, no load balancer, Container Insights off, short log retention.
* Stop when not demonstrating: `aws ecs update-service --cluster air-quality-cluster --service air-quality-api --desired-count 0`.

## Reproduce
See the step-by-step guide (Phase M): CloudShell -> clone repo -> `aws cloudformation deploy ...` -> create
deploy user -> GitHub secrets/variables/environment -> merge to `main` -> approve deployment -> `curl`.

## Cleanup (after the demo)
```bash
aws ecs update-service --cluster air-quality-cluster --service air-quality-api --desired-count 0
aws s3 rm s3://air-quality-artifacts-<account>-<region> --recursive
aws s3api delete-objects ... (old versions: or empty the bucket in the S3 console -> "Empty")
aws cloudformation delete-stack --stack-name air-quality
aws cloudformation wait stack-delete-complete --stack-name air-quality
```
Then delete the IAM user `github-deployer` (and its access key), and check Billing -> Free Tier/Bills.

## Deployment record (Phase M)
- Region: ap-southeast-2 (Sydney); CloudFormation stack `air-quality` (CREATE_COMPLETE).
- Release 1: commit b17c40d, model v5 (drift-retrained, promoted after the Airflow -> Kubeflow run), approved in the GitHub `production` environment; ECS container HEALTHY.
- Endpoint: `http://<public-ip>:8000`, shown in each deploy run summary (the IP changes when a new task starts; only allow-listed IPs can connect).
- Verified: /health 200 (prod), /model-info = v5, /predict 401 without X-API-Key and 200 with it.
- Alarm test: 15 x 401 within 5 minutes -> air-quality-api-errors OK -> ALARM -> SNS email; returned to OK by itself.
- Rollback: Actions -> Deploy to AWS -> Run workflow -> image_tag = previous commit SHA (re-uses the existing ECR image, no rebuild).
