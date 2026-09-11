from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLUMNS = [
    "PrevLapTimeSeconds",
    "PrevTyreLife",
    "PrevCompound",
    "PrevLapNumber",
]


def make_random_forest_model():
    """Create a fresh model with the original Australia settings."""

    numeric_features = [
        "PrevLapTimeSeconds",
        "PrevTyreLife",
        "PrevLapNumber",
    ]

    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_features),
        (
            "compound",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
            ["PrevCompound"],
        ),
    ])

    return Pipeline([
        ("preprocess", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=2,
            ),
        ),
    ])