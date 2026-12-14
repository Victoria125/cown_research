import unittest
import numpy as np
import pandas as pd
from daily_interval_diagnostics import daily_counts, endpoint_risk, conditional_first_day
from run_analysis import risk


class DailyIntervalTests(unittest.TestCase):
    def test_repeated_nc_not_repeated_incidence(self):
        d=pd.DataFrame({'Agent':[1]*4,'date':pd.date_range('2024-06-05',periods=4),
            'LA':[0,1,1,1],'RA':[0,0,1,1],'infected':[0,1,1,1],'NC':[0,1,1,1]})
        daily,_=daily_counts(d)
        self.assertEqual(daily.NC_flags.sum(),3)
        self.assertEqual(daily.infected_new.sum(),1)
        self.assertEqual(daily.LA_new.sum(),1)
        self.assertEqual(daily.RA_new.sum(),1)

    def test_missing_day_endpoint_not_exact_daily_onset(self):
        d=pd.DataFrame({'Agent':[1,1,2,2,2],'date':pd.to_datetime(
            ['2024-06-06','2024-06-13','2024-06-06','2024-06-09','2024-06-13']),
            'infected':[0,1,0,1,1]})
        self.assertEqual(len(risk(d,2024)),0)
        e=endpoint_risk(d)
        self.assertEqual(e.Agent.tolist(),[1])
        self.assertEqual(e.C.tolist(),[1])

    def test_daily_probability_is_interval_probability(self):
        h=np.array([[.01,.03,.07],[0.,.04,0.]])
        p=conditional_first_day(h)
        np.testing.assert_allclose(p.sum(1),1.)
        np.testing.assert_allclose(p[1],[0.,1.,0.])
        expected=(1-np.exp(-h[0,0]))/(1-np.exp(-h[0].sum()))
        self.assertAlmostEqual(p[0,0],expected)
        with self.assertRaises(ValueError): conditional_first_day(np.zeros((1,7)))


if __name__=='__main__': unittest.main()
