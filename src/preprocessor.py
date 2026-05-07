import pandas as pd

def preprocess_data(df):
    """
    Cleans and preprocesses incident data.
    """
    # 1. Fill missing categorical values with "Unknown"
    categorical_columns = ['Region', 'Cause of Death', 'Location of death', 'Migration route']
    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')

    # 2. Fill missing numerical values with the median
    numerical_columns = [
        'Number Dead', 'Minimum Estimated Number of Missing',
        'Total Number of Dead and Missing', 'Number of Survivors',
        'Number of Females', 'Number of Males', 'Number of Children'
    ]
    for col in numerical_columns:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # 3. Drop rows with missing values (if any remain in critical columns)
    df = df.dropna()

    # 4. Dropping unnecessary columns
    drop_cols = ['Incident ID', 'URL', 'Coordinates']
    df = df.drop(columns=[c for col in drop_cols if (c := col) in df.columns])

    return df
