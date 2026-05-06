from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("churn_modelling.xlsx")
MODEL_PATH = Path("churn_pipeline_v1.pkl")

TARGET_COLUMN = "Exited"
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname"]

RANDOM_STATE = 42


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {DATA_PATH}")

    data = pd.read_excel(DATA_PATH)

    required_columns = set(DROP_COLUMNS + [TARGET_COLUMN])
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes no dataset: {sorted(missing_columns)}")

    return data


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_features = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        max_depth=None,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def main() -> None:
    data = load_dataset()

    X = data.drop(columns=DROP_COLUMNS + [TARGET_COLUMN])
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("==== TREINAMENTO CONCLUÍDO ====")
    print(f"Acurácia: {accuracy:.4f}")
    print()
    print("==== MATRIZ DE CONFUSÃO ====")
    print(confusion_matrix(y_test, predictions))
    print()
    print("==== RELATÓRIO DE CLASSIFICAÇÃO ====")
    print(classification_report(y_test, predictions))

    joblib.dump(pipeline, MODEL_PATH)

    print()
    print(f"Modelo salvo em: {MODEL_PATH}")


if __name__ == "__main__":
    main()
