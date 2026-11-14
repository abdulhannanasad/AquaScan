"""DagsHub MLflow configuration and Model Registry tracking."""
import os
import mlflow
import torch
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient


def setup_mlflow(experiment_name: str) -> None:
    """Explicitly configure MLflow to log to DagsHub."""
    load_dotenv()
    owner = os.environ["DAGSHUB_REPO_OWNER"]
    repo = os.environ["DAGSHUB_REPO_NAME"]

    mlflow.set_tracking_uri(f"https://dagshub.com/{owner}/{repo}.mlflow")
    mlflow.set_experiment(experiment_name)


def register_pytorch_model(model, registered_name: str, stage: str = "Staging") -> None:
    """Log model to MLflow, register in Model Registry, and transition to Staging."""
    # Log and register in one shot using registered_model_name
    mlflow.pytorch.log_model(
        pytorch_model=model,
        artifact_path="model",
        registered_model_name=registered_name,
        serialization_format="pickle",
    )

    # Transition to requested stage (Staging)
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{registered_name}'")
    if versions:
        latest = max(versions, key=lambda v: int(v.version))
        try:
            client.transition_model_version_stage(
                name=registered_name,
                version=latest.version,
                stage=stage,
                archive_existing_versions=False,
            )
        except Exception as e:
            print(f"[tracking] Stage transition warning: {e}")
