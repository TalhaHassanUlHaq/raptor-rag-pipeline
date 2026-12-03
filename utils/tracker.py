"""
utils/tracker.py
Wrappers and utilities for MLflow experiment tracking and tracing.
"""
import mlflow
import os
from dotenv import load_dotenv

load_dotenv()

DATABRICKS_EMAIL = "27100306@lums.edu.pk"

# Local MLflow server used by the local Parts (2-4). Part 1 runs on Databricks
# and uses MLFLOW_TRACKING_URI=databricks instead.
LOCAL_TRACKING_URI = "http://127.0.0.1:5000"


def setup_mlflow(experiment_name: str, tracking_uri: str | None = None):
    """Set the tracking URI and initialize an MLflow experiment.

    Args:
        experiment_name: Experiment to create/activate.
        tracking_uri: Explicit tracking URI. When given it wins over the
            ``MLFLOW_TRACKING_URI`` env var -- the local Parts pass the local
            server here so they do not accidentally log to the Databricks
            workspace configured in ``.env`` for Part 1.
    """

    if tracking_uri is None:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)

    # Databricks experiments must live under a workspace path; local/file/http
    # stores take a bare experiment name.
    if tracking_uri == "databricks" or "databricks.com" in tracking_uri:
        if not experiment_name.startswith("/"):
            experiment_name = f"/Users/{DATABRICKS_EMAIL}/{experiment_name}"

    mlflow.set_experiment(experiment_name)
    print(f"MLflow experiment set: {experiment_name} at {tracking_uri}")

def trace_llm_call(func):
    """
    A decorator that wraps a function with an MLflow span of type 'LLM'.
    """

    import functools
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        @mlflow.trace(name=func.__name__, span_type="LLM")
        def _traced():
            return func(*args, **kwargs)
        return _traced()
        
    return wrapper