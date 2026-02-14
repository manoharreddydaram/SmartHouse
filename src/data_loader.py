import numpy as np
from sklearn.datasets import fetch_california_housing


def load_data():
    """
    Loads the California Housing dataset.

    Returns:
        X (ndarray): Feature matrix of shape (m, n)
        y (ndarray): Target vector of shape (m,)
        feature_names (list): List of feature names
    """

    housing = fetch_california_housing()

    X = np.array(housing.data)
    y = np.array(housing.target)
    feature_names = housing.feature_names

    return X, y, feature_names
