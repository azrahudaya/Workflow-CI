# Workflow-CI

CI pipeline for the Telco Customer Churn model. Every push trains the model through an MLflow Project, stores the run artifacts, then builds and pushes a serving image to Docker Hub.

![ci](https://github.com/azrahudaya/Workflow-CI/actions/workflows/ci.yml/badge.svg)

## Layout

```
.github/workflows/ci.yml    train, save artifacts, build and push image
MLProject/
  MLProject                 entry point and parameters
  conda.yaml                environment spec
  modelling.py              training script
  telco_churn_preprocessing/ train.csv and test.csv from the experiment repo
  DockerHub.txt             published image link
```

## Pipeline steps

1. Checkout repository.
2. Set up Python 3.12.7.
3. Check environment (python, pip, docker versions).
4. Install training dependencies.
5. `mlflow run MLProject --env-manager=local`.
6. Read the newest run id from the local tracking store.
7. Install serving dependencies.
8. Commit `mlruns` back to the repository and upload it as a workflow artifact.
9. `mlflow models build-docker` from `runs:/<run_id>/model`.
10. Log in to Docker Hub with repository secrets.
11. Tag the image with the run id.
12. Push `latest` and the run tag to Docker Hub.

## Run locally

```bash
pip install mlflow==2.19.0 numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2
mlflow run MLProject --env-manager=local

RUN_ID=$(python -c "from mlflow.tracking import MlflowClient; print(MlflowClient().search_runs(['0'], order_by=['attributes.start_time DESC'], max_results=1)[0].info.run_id)")
mlflow models build-docker --model-uri "runs:/$RUN_ID/model" --env-manager=local --name azrahudaya/smsml-telco-churn:latest
docker run -p 5005:8080 azrahudaya/smsml-telco-churn:latest
```

## Required secrets

`DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`, set in Settings, Secrets and variables, Actions. No credential is stored in the repository.
