import joblib
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

print("Загрузка датасета Titanic...")
X, y = fetch_openml("titanic", version=1, as_frame=True, return_X_y=True)
y = y.astype(int)

features = ["pclass", "sex", "age", "sibsp", "parch", "fare"]
X = X[features]

numeric_features = ["pclass", "age", "sibsp", "parch", "fare"]
categorical_features = ["sex"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)

print("Обучение модели...")
pipeline.fit(X, y)

joblib.dump(pipeline, "model.joblib")
print("Модель успешно сохранена в model.joblib!")