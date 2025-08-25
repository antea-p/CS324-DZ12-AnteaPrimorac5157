from typing import Tuple, Dict

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.base import BaseEstimator
from sklearn.model_selection import train_test_split


def load_data(file_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        required_columns = ['cs_101_ocena', 'cs_115_izostanci', 'cs_115_ocena', 'cs_115_polozen']
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Nedostaje kolona: {col}")
        return df
    except Exception as e:
        raise Exception(f"Greška pri učitavanju: {str(e)}")

def prepare_single_feature(df: pd.DataFrame, feature_col: str, target_col: str) -> Tuple[np.ndarray, np.ndarray]:
    X = df[feature_col].values.reshape(-1, 1)
    y = df[target_col].values
    return X, y

def prepare_all_features(df: pd.DataFrame, target_col: str) -> Tuple[np.ndarray, np.ndarray]:
    exclude_cols = ['cs_115_ocena', 'cs_115_polozen']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols].values
    y = df[target_col].values
    return X, y

def train_test_split_data(X: np.ndarray, y: np.ndarray, train_size: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return train_test_split(X, y, train_size=train_size, random_state=42)

def save_plot(fig, filename: str):
    fig.tight_layout()
    fig.savefig(filename)
    plt.close()