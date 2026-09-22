"""Small, hand-checkable examples for the updated paper's aggregate metrics."""
import unittest
import numpy as np
import pandas as pd
from run_aggregated import aggregate


def frame(errors, intervals):
    rows = []
    for rep, (error, bounds) in enumerate(zip(errors, intervals)):
        for j in range(5):
            rows.append(dict(scenario='example', condition='example', method='example',
                             rep=rep, class_id=j+1, p_true=.2, estimate=.2+error[j],
                             ci_low=bounds[j][0], ci_high=bounds[j][1],
                             N=500, ncal=100, m_calibration=500))
    return pd.DataFrame(rows)


class AggregationTests(unittest.TestCase):
    def test_whole_vector_errors(self):
        errors = [[.1, -.1, 0, 0, 0], [.2, -.1, -.1, 0, 0]]
        result = aggregate(frame(errors, [[(0, 1)]*5]*2)).iloc[0]
        self.assertAlmostEqual(result.l1_error, .3)
        self.assertAlmostEqual(result.vector_rmse, .2)

    def test_all_five_valid_conditioning(self):
        bounds = [[(0, .4)]*5, [(.3, .5)]*5, [(np.nan, .4)]+[(0, .4)]*4]
        result = aggregate(frame([[0]*5]*3, bounds)).iloc[0]
        self.assertEqual(result.valid_intervals, 2)
        self.assertAlmostEqual(result.interval_failure_rate, 1/3)
        self.assertAlmostEqual(result.coverage, .5)
        self.assertAlmostEqual(result.mean_width, .3)
        self.assertEqual(result.replications, 3)

    def test_within_replication_dependence(self):
        bounds = [[(0, .4)]*5, [(.3, .5)]*5]
        result = aggregate(frame([[0]*5]*2, bounds)).iloc[0]
        # The two coverage fractions are 1 and 0, so sample SD / sqrt(2) = .5.
        self.assertAlmostEqual(result.coverage_mcse, .5)
        self.assertEqual(result.coverage_flag, '')
        self.assertNotAlmostEqual(result.coverage_mcse, np.sqrt(.5*.5/10))


if __name__ == '__main__':
    unittest.main()
