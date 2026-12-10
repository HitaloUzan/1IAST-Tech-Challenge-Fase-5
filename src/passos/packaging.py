"""Package a calibrated model as an MLflow pyfunc with an explicit input/output contract."""

from __future__ import annotations

import os
import tempfile

import joblib
import mlflow
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types.schema import ColSpec, Schema

from passos.features import RAW_CATEGORICAL, RAW_NUMERIC
from passos.predict import RULES, PassosModel, score

SERVING_REQUIREMENTS = [
    "pandas==2.2.3",
    "numpy==1.26.4",
    "scikit-learn==1.5.2",
    "lightgbm==4.5.0",
    "catboost==1.2.8",
    "venn-abers==1.5.4",
    "joblib",
]

OUTPUT_SCHEMA = Schema([
    ColSpec("string", "status"), ColSpec("string", "erros"), ColSpec("double", "prob_queda"),
    ColSpec("double", "prob_min"), ColSpec("double", "prob_max"), ColSpec("string", "prioridade"),
    ColSpec("string", "fatores"), ColSpec("string", "campos_ausentes"), ColSpec("string", "aviso"),
])


def signature() -> ModelSignature:
    """Layer 1 of input validation: MLflow rejects wrong types and missing required columns.

    Layer 2 (ranges, scope, nulls in required fields) is done by the model and reported per row.
    """
    cols = [ColSpec("double", c, required=RULES[c][2]) for c in RAW_NUMERIC]
    cols += [ColSpec("string", c, required=False) for c in RAW_CATEGORICAL]
    return ModelSignature(inputs=Schema(cols), outputs=OUTPUT_SCHEMA)


def code_path() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def log_model(calibrated, thresholds: dict, input_example: pd.DataFrame, name: str = "model",
              registered_model_name: str | None = None):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "passos_model.joblib")
        joblib.dump({"calibrated": calibrated, "thresholds": thresholds}, path)
        example = input_example.astype({c: "float64" for c in RAW_NUMERIC})
        return mlflow.pyfunc.log_model(
            name=name,
            python_model=PassosModel(),
            artifacts={"model": path},
            code_paths=[code_path()],
            signature=signature(),
            input_example=example,
            pip_requirements=SERVING_REQUIREMENTS,
            registered_model_name=registered_model_name,
        )


def preview(calibrated, thresholds: dict, frame: pd.DataFrame) -> pd.DataFrame:
    return score(calibrated, thresholds, frame)
