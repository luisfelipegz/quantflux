import math
import pandas as pd
import numpy as np

def summarize_returns(data,return_field="Log Return"):
    """
    Calculate descriptive statistics of historical financial returns

    Parameters
    ----------
    data : pandas.DataFrame
        Market data with financial variables on the first column level and tickers on the second.
    
    return_field : str
        Return variable to analyze. Default is "Log Return" 

    Returns
    -------
    pandas.DataFrame
        Descriptive statistics for each ticker.
    """

    # Select the financial return variable
    returns = data[return_field]

    # Calculate descriptive statistics for each ticker
    summary = pd.DataFrame({
        "Count": returns.count(),           # Number of valid daily return observations
        "Mean": returns.mean(),             # Average daily return
        "Std Dev": returns.std(ddof=1),     # Sample standard deviation of daily returns
        "Skewness": returns.skew(),         # Asymmetry of the return distribution
        "Excess Kurtosis": returns.kurt()   # Tail behavior and peakedness relative to a normal distribution
    })

    return summary

def compute_return_covariance(data, return_field="Log Return"):
    """
    Calculate the sample covariance matrix of historical returns.

    Parameters
    ----------
    data : pandas.DataFrame
        Market data with financial variables on the first column level and tickers on the second.

    return_field : str
        Return variable to analyze. Default is "Log Return".

    Returns
    -------
    pandas.DataFrame
        Sample covariance matrix with tickers as rows and columns.
    """

    # Select the financial return variable
    returns = data[return_field]

    # Calculate sample covariance matrix
    covariance = returns.cov(ddof=1)

    return covariance

def compute_return_correlation(data, return_field="Log Return"):
    """
    Calculate the Pearson correlation matrix of historical returns.

    Parameters
    ----------
    data : pandas.DataFrame
        Market data with financial variables on the first column level and tickers on the second.

    return_field : str
        Return variable to analyze. Default is "Log Return".

    Returns
    -------
    pandas.DataFrame
        Pearson correlation matrix with tickers as rows and columns.
    """

    # Select the financial return variable
    returns = data[return_field]

    # Calculate Pearson correlation matrix
    correlation = returns.corr(method="pearson")

    return correlation

def compute_jarque_bera(data, return_field="Log Return"):
    """
    Calculate Jarque-Bera normality statistics for each asset.

    Uses moment-based skewness and excess kurtosis.

    Parameters
    ----------
    data : pandas.DataFrame
        Market data with fields and tickers as column levels.

    return_field : str
        Return variable to analyze.

    Returns
    -------
    pandas.DataFrame
        Sample size, skewness, excess kurtosis,
        Jarque-Bera statistic, and asymptotic p-value.
    """

    returns = data[return_field]
    results = {}

    for ticker in returns.columns:

        # Remove missing returns for this asset
        values = returns[ticker].dropna()
        n = len(values)

        if n < 4:
            raise ValueError(f"{ticker}: at least 4 observations required.")

        # Calculate deviations from the sample mean
        deviations = values - values.mean()

        # Central moments
        m2 = (deviations**2).mean()
        m3 = (deviations**3).mean()
        m4 = (deviations**4).mean()

        if m2 == 0:
            raise ValueError(f"{ticker}: returns have zero variance.")

        # Moment-based skewness and excess kurtosis
        skewness = m3 / m2**1.5
        kurtosis = m4 / m2**2 - 3

        # Jarque-Bera
        jb = n / 6 * (skewness**2 + kurtosis**2 / 4)

        # Asymptotic p-value for chi-squared with 2 degrees of freedom
        p_value = math.exp(-jb / 2)

        # Logarithmic p-value remains informative when p_value underflows
        log10_p_value = -jb / (2 * math.log(10))

        results[ticker] = {
            "Count": n,
            "Skewness": skewness,
            "Excess Kurtosis": kurtosis,
            "JB Statistic": jb,
            "p-value": p_value,
            "log10(p)": log10_p_value
        }

    return pd.DataFrame.from_dict(results, orient="index")

def compute_ewma_covariance(data, return_field="Log Return", decay=0.94):
    """
    Calculate a normalized, zero-mean EWMA covariance matrix.

    Parameters
    ----------
    data : pandas.DataFrame
        Market data with fields and tickers as column levels.
    return_field : str
        Return variable to analyze.
    decay : float
        Exponential decay factor, between 0 and 1.

    Returns
    -------
    pandas.DataFrame
        EWMA covariance matrix with tickers as rows and columns.
    """

    if not 0 < decay < 1:
        raise ValueError("The decay factor must be between 0 and 1.")

    # Use dates with valid returns for every asset
    returns = data[return_field].dropna()
    n = len(returns)
    if n < 2:
        raise ValueError("At least two observations are required.")

    # Oldest observation receives the smallest weight
    lags = np.arange(n - 1, -1, -1)
    weights = decay ** lags

    # Normalize the finite-window weights
    weights = weights / weights.sum()

    # Convert the return observations into a numerical matrix
    values = returns.to_numpy(dtype=float)

    # Weighted outer-product sum, assuming zero expected returns
    covariance = values.T @ (weights[:, None] * values)

    # Preserve asset labels in the output
    return pd.DataFrame(
        covariance,
        index=returns.columns,
        columns=returns.columns
    )