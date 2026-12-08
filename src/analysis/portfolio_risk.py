import numpy as np
import pandas as pd

def compute_portfolio_variance(covariance: pd.DataFrame, weights: pd.Series) -> float:
    """
    Calculate portfolio variance from asset weights and covariance.

    Parameters
    ----------
    covariance : pandas.DataFrame
        Square covariance matrix with asset names as row and column labels.

    weights : pandas.Series
        Portfolio weights indexed by asset names.

    Returns
    -------
    float
        Portfolio variance in squared return units.
    """

    # Ensure covariance rows and columns refer to the same assets
    if not covariance.index.equals(covariance.columns):
        raise ValueError("Covariance row and column labels must match.")

    # Ensure portfolio weights contain exactly the required assets
    if (not covariance.index.is_unique or not weights.index.is_unique or set(weights.index) != set(covariance.index)):
        raise ValueError("Portfolio weights must match covariance assets.")

    # Align weights with the ordering of the covariance matrix
    w = weights.loc[covariance.index].to_numpy(dtype=float)
    sigma = covariance.to_numpy(dtype=float)

    if not np.isfinite(w).all() or not np.isfinite(sigma).all():
        raise ValueError("Weights and covariance must contain finite values.")

    # Portfolio variance: w^T Σ w
    return float(w @ sigma @ w)