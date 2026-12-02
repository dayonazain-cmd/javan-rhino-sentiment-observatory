"""Pelacakan eksperimen dengan MLflow. Tidak error jika MLflow tidak terpasang."""
from contextlib import contextmanager

from .config import ROOT

try:
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None


def init(experiment: str) -> bool:
    """Aktifkan tracking lokal (SQLite ./mlflow.db; lihat hasil dengan `mlflow ui --backend-store-uri sqlite:///mlflow.db`). Return False bila MLflow tidak tersedia."""
    if mlflow is None:
        return False
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(experiment)
    return True


@contextmanager
def run(name: str, params: dict | None = None, enabled: bool = True):
    """Konteks satu run; `log(metrics)` di dalamnya mencatat metrik."""
    if not (enabled and mlflow is not None):
        yield lambda metrics, artifacts=(): None
        return
    with mlflow.start_run(run_name=name):
        mlflow.log_params({k: str(v)[:250] for k, v in (params or {}).items()})

        def log(metrics: dict, artifacts=()):
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for path in artifacts:
                mlflow.log_artifact(str(path))

        yield log
