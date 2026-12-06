import math
import unittest
import numpy as np

from monitor import CrossTimeMonitor
from probe import alerts_for_thresholds


class CrossTimeMonitorTests(unittest.TestCase):
    def test_direct_scalar_matches_raw_u_statistic_at_every_step(self):
        rng = np.random.default_rng(771)
        gradients = rng.normal(size=(180,7))
        for beta in (0.1,0.9,0.99):
            monitor = CrossTimeMonitor(beta=beta)
            m = np.zeros(7)
            r = mass = sqmass = 0.0
            for n,g in enumerate(gradients):
                old_m = m.copy()
                monitor.observe(g,old_m,n)
                m = beta*m+(1-beta)*g
                r = beta*beta*r+(1-beta)**2*float(g@g)
                mass = beta*mass+(1-beta)
                sqmass = beta*beta*sqmass+(1-beta)**2
                if n >= 1:
                    raw = (float(m@m)-r)/(mass*mass-sqmass)
                    self.assertAlmostEqual(monitor.C,raw,places=10)

    def test_scores_and_alerts_match_independent_probe_formula(self):
        rng = np.random.default_rng(909)
        gradients = rng.normal(size=(650,13))
        gradients[:160,0] += 3
        gradients[160:240,0] -= 4
        gradients[240:360,1] += 4
        gradients[360:] *= 3
        for beta in (0.9,0.99):
            threshold,warmup=1.5,32
            monitor = CrossTimeMonitor(beta,threshold,warmup)
            m = np.zeros(13)
            r = V = 0.0
            oracle_scores = np.zeros((len(gradients),1))
            actual_scores,actual_alerts=[],[]
            for n,g in enumerate(gradients):
                actual = monitor.observe(g,m,n)
                actual_scores.append(actual["z"])
                actual_alerts.append(actual["alert"])
                if n:
                    mass=1-beta**n
                    h=m/mass
                    nu=(1-beta)/(1+beta)*(1+beta**n)/(1-beta**n)
                    if n>=2:
                        C=(float(h@h)-r/(mass*mass))/(1-nu)
                        D=C-float(g@h)
                    else:
                        D=0.
                    oracle_scores[n,0]=np.clip(D/math.sqrt(V+1e-24),-2.,2.)
                    V=beta*V+(1-beta)*D*D
                m=beta*m+(1-beta)*g
                r=beta*beta*r+(1-beta)**2*float(g@g)
            expected_alerts=alerts_for_thresholds(oracle_scores,[threshold],warmup)[0,:,0]
            np.testing.assert_allclose(actual_scores,oracle_scores[:,0],rtol=1e-10,atol=2e-10)
            np.testing.assert_array_equal(actual_alerts,expected_alerts)
            self.assertGreater(sum(actual_alerts),0)

    def test_signed_signal_and_first_observations(self):
        beta=.9
        monitor=CrossTimeMonitor(beta,warmup=0)
        m=np.zeros(2)
        first=np.array([2.,-1.])
        d0=monitor.observe(first,m,0)
        self.assertFalse(d0["ready"])
        self.assertEqual((monitor.C,monitor.V,monitor.S),(0.,0.,0.))
        m=(1-beta)*first
        d1=monitor.observe(-first,m,1)
        self.assertFalse(d1["ready"])
        self.assertAlmostEqual(monitor.C,-5.)
        self.assertEqual(d1["D"],0.)
        self.assertEqual(monitor.V,0.)

    def test_no_input_mutation_or_persistent_vector(self):
        monitor=CrossTimeMonitor(warmup=0)
        rng=np.random.default_rng(123)
        g=rng.normal(size=(3,4)).astype(np.float32)
        m=rng.normal(size=(3,4)).astype(np.float32)
        saved_g,saved_m=g.copy(),m.copy()
        g.flags.writeable=False
        m.flags.writeable=False
        monitor.observe(g,m,2)
        np.testing.assert_array_equal(g,saved_g)
        np.testing.assert_array_equal(m,saved_m)
        self.assertEqual(set(monitor.__slots__),{"beta","threshold","warmup","C","V","S"})
        self.assertTrue(all(not isinstance(getattr(monitor,name),np.ndarray) for name in monitor.__slots__))

    def test_alert_resets_only_evidence(self):
        monitor=CrossTimeMonitor(beta=.9,threshold=1.,warmup=0)
        monitor.C,monitor.V,monitor.S=10.,1.,.7
        m=np.array([1.,0.])
        result=monitor.observe(np.array([-2.,0.]),m,30)
        self.assertTrue(result["alert"])
        self.assertEqual(monitor.S,0.)
        self.assertGreater(monitor.C,0.)
        self.assertGreater(monitor.V,1.)
        np.testing.assert_array_equal(m,np.array([1.,0.]))

    def test_beta_zero_disabled_and_warmup(self):
        monitor=CrossTimeMonitor(beta=0.)
        g=np.ones(3)
        for n in (0,1,2,100):
            result=monitor.observe(g,g,n)
            self.assertFalse(result["ready"])
            self.assertFalse(result["alert"])
        self.assertEqual((monitor.C,monitor.V,monitor.S),(0.,0.,0.))
        default=CrossTimeMonitor(beta=.9)
        self.assertEqual(default.warmup,max(32,math.ceil(5/(1-.9))))
        dormant=CrossTimeMonitor(beta=.9,warmup=100)
        dormant.C=3.
        result=dormant.observe(-g,g,30)
        self.assertTrue(result["ready"])
        self.assertFalse(result["active"])
        self.assertEqual(dormant.S,0.)
        self.assertGreater(dormant.V,0.)

    def test_invalid_inputs_do_not_poison_state(self):
        for kwargs in ({"beta":1.},{"beta":-.1},{"threshold":-1},{"warmup":1.5}):
            with self.assertRaises(ValueError):
                CrossTimeMonitor(**kwargs)
        monitor=CrossTimeMonitor()
        with self.assertRaises(FloatingPointError):
            monitor.observe(np.array([np.nan]),np.zeros(1),2)
        with self.assertRaises(ValueError):
            monitor.observe(np.ones(2),np.ones(3),2)
        with self.assertRaises(ValueError):
            monitor.observe(np.ones(2),np.ones(2),-1)
        self.assertEqual((monitor.C,monitor.V,monitor.S),(0.,0.,0.))


if __name__ == "__main__":
    unittest.main()
