import unittest
from src.analysis.forecast_evaluation import compute_qlike_loss


class TestForecastEvaluation(unittest.TestCase):

    def test_compute_qlike_loss(self):
        # Two competing variance forecasts
        variance_a = 0.0001
        variance_b = 0.0004

        # Case 1: Realized return is +2%
        loss_a = compute_qlike_loss(variance_a, 0.02)
        loss_b = compute_qlike_loss(variance_b, 0.02)

        # Expected values calculated analytically
        self.assertAlmostEqual(loss_a, -5.2103, places=4)
        self.assertAlmostEqual(loss_b, -6.8240, places=4)

        # Model B has lower loss for this observation
        self.assertLess(loss_b, loss_a)

        # Case 2: Realized return is 0%
        loss_a_zero = compute_qlike_loss(variance_a, 0.0)
        loss_b_zero = compute_qlike_loss(variance_b, 0.0)

        self.assertAlmostEqual(loss_a_zero, -9.2103, places=4)
        self.assertAlmostEqual(loss_b_zero, -7.8240, places=4)

        # Model A has lower loss for this observation
        self.assertLess(loss_a_zero, loss_b_zero)


if __name__ == "__main__":
    unittest.main()
