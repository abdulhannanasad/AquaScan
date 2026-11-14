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
    active_run = mlflow.active_run()
    run_id = active_run.info.run_id

    dummy_input = torch.randn(1, 3, 256, 256)
    mlflow.pytorch.log_model(
        pytorch_model=model,
        artifact_path="model",
        serialization_format="pickle",
        input_example=dummy_input,
    )
    model_uri = f"runs:/{run_id}/model"
    reg = mlflow.register_model(model_uri=model_uri, name=registered_name)

    client = MlflowClient()
    client.transition_model_version_stage(
        name=registered_name,
        version=reg.version,
        stage=stage,
        archive_existing_versions=False,
    )