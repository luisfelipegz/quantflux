
import unittest
import pandas as pd
from src.analysis.portfolio_risk import compute_portfolio_variance


class TestPortfolioRisk(unittest.TestCase):

    def test_compute_portfolio_variance(self):
        # Covariance matrix for two assets
        covariance = pd.DataFrame(
            [[0.0004, 0.0001],[0.0001, 0.0009]],
            index=["AAPL", "MSFT"],
            columns=["AAPL", "MSFT"],
        )

        # Intentionally reverse the order of the asset weights
        weights = pd.Series({"MSFT": 0.4, "AAPL": 0.6})

        # Calculate portfolio variance using Quantflux
        result = compute_portfolio_variance(covariance, weights)

        # Independently calculated analytical result
        expected = (0.6**2 * 0.0004 + 0.4**2 * 0.0009 + 2 * 0.6 * 0.4 * 0.0001)
        self.assertAlmostEqual(result, expected)
        self.assertAlmostEqual(result, 0.000336)


if __name__ == "__main__":
    unittest.main()
