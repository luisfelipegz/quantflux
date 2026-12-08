import math


def compute_qlike_loss(predicted_variance: float, realized_return: float) -> float:
    """
    Calculate QLIKE loss for a one-period variance forecast.

    Assumes the conditional expected return is approximately zero.

    Parameters
    ----------
    predicted_variance : float
        Forecast variance for the evaluation period.
    realized_return : float
        Observed simple return during that period.

    Returns
    -------
    float
        QLIKE loss. Lower values indicate better forecasts when compared using the same evaluation observations.
    """

    if not math.isfinite(predicted_variance) or predicted_variance <= 0:
        raise ValueError("Predicted variance must be finite and positive.")

    if not math.isfinite(realized_return):
        raise ValueError("Realized return must be finite.")

    return (math.log(predicted_variance) + realized_return**2 / predicted_variance)