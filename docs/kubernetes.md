# Kubernetes deployment of the API (kind)

Manifests: `k8s/namespace.yaml`, `api-configmap.yaml`, `api-secret.example.yaml` (template),
`api-deployment.yaml` (3 replicas, startup/readiness/liveness probes, limits, non-root, rolling update),
`api-service.yaml` (ClusterIP load balancing), `api-hpa.yaml` (optional autoscaling).

## How load balancing works here
The Service gets a stable virtual IP. kube-proxy spreads connections across all pods whose **readiness** probe
passes; a pod that is starting or failing is removed from the Service automatically. `/health` returns
`served_by` (pod name), so repeated requests show different pods answering.

## Self-healing
* **liveness** probe fails 3x -> kubelet restarts the container (RESTARTS increases).
* container process exits -> restarted (demo: send SIGTERM to PID 1).
* pod deleted -> the Deployment's ReplicaSet creates a replacement to keep 3 replicas.

## Limitations (local kind cluster)
* One node: replicas share one machine, so this shows orchestration, not real high availability.
* `kubectl port-forward` connects to ONE pod; use in-cluster requests (curl pod) to see load balancing.
* No Ingress/TLS, no cluster autoscaler; HPA needs metrics-server.
* Prometheus metrics are per pod; a cluster Prometheus would scrape every pod (annotations are set).
* `/feedback` must reach the replica that made the forecast (state is in memory); production would use a
  shared store (e.g. Redis or the prediction log in S3) - offline evaluation (`monitor.py`) has no such limit.
