import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from joblib import dump

DATASET_PATH = "dataset_desequilibrio.csv"
MODEL_PATH = "model_desequilibrio.joblib"
FEATURE_IMPORTANCE_CSV = "feature_importances.csv"

if __name__ == "__main__":
    df = pd.read_csv(DATASET_PATH)

    X = df[["estado_n", "calidad_n", "deficit_n", "malestares_n"]]
    y = df["desequilibrio"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("MSE:", mse)
    print("MAE:", mae)
    print("R2 :", r2)

    dump(model, MODEL_PATH)
    print(f"Modelo guardado en: {MODEL_PATH}")

    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": importances
    }).sort_values("importance", ascending=False)
    importance_df.to_csv(FEATURE_IMPORTANCE_CSV, index=False)
    print(f"Importancia de variables guardada en: {FEATURE_IMPORTANCE_CSV}")
