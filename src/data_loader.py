import pandas as pd
import os

def load_data(file_path):
    """Loads incident data from a CSV file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found at {file_path}")
    return pd.read_csv(file_path)
