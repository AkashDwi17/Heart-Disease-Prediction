
import pandas as pd


def preprocess_input(patient_data, columns, scaler):
    """
    Convert raw patient data into scaled model input.
    """

    # Step 1: Create a DataFrame
    df = pd.DataFrame([patient_data])

    # Step 2: Identify categorical columns
    categorical_columns = [
        "Sex",
        "ChestPainType",
        "RestingECG",
        "ExerciseAngina",
        "ST_Slope"
    ]

    # Step 3: Perform one-hot encoding
    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        dtype=int
    )

    # Step 4: Match the original training columns
    # Missing columns are filled with zero
    df = df.reindex(
        columns=columns,
        fill_value=0
    )

    # Step 5: Convert features into numeric format
    df = df.astype(float)

    # Step 6: Apply the previously trained scaler
    scaled_data = scaler.transform(df)

    return scaled_data
