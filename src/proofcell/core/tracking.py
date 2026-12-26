"""MLflow helper: local SQLite tracking store + artifact folder inside the project."""

from __future__ import annotations

from contextlib import contextmanager

from proofcell.core.config import get_settings


@contextmanager
def mlflow_run(experiment: str, run_name: str, tags: dict | None = None):
    """Yield an active MLflow run, or None when MLflow is not installed (training still works)."""
    try:
        import mlflow
    except ImportError:
        yield None
        return
    root = get_settings().root
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(root / "mlartifacts" / experiment).as_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
        yield run
