"""Experiment template."""
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

pipeline = Pipeline([
    ("model", get_model(
        "tabpfn",
        categorical_features=[
            "stays_in_weekend_nights",
            "adults",
            "children",
            "babies",
            "previous_cancellations",
            "required_car_parking_spaces",
            "total_of_special_requests",
        ],
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="log_loss",
    experiment_name="portfolio_autocat",
    description="Portfolio: mark integer code columns as categorical: ['stays_in_weekend_nights', 'adults', 'children', 'babies', 'previous_cancellations', 'required_car_parking_spaces', 'total_of_special_requests'].",
    based_on="baseline",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
