"""Independent implementation and trace-integrity checks, not extra tuning."""
import json
import sys
import unittest
from pathlib import Path
import numpy as np
import study

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'rco_noise_design'))
from monitor import CrossTimeMonitor


class StudyChecks(unittest.TestCase):
    def test_vectorized_scores_match_original_monitor(self):
        p=study.read_protocol(); case_index=5;case=study.scenarios()[case_index]
        seeds=[701,702,703]
        for beta in [.9,.99]:
            scores,ta,old,new,meta=study.simulate(case,case_index,beta,seeds,'calibration',p)
            T=meta['total_steps'];e=meta['event_step_zero_based'];d=p['dimension']
            energy=np.ones(T)/case['snr'];energy[e:]*=16
            for j,seed in enumerate(seeds):
                rng=np.random.default_rng(np.random.SeedSequence([p['rng_namespace'],0,case_index,seed]))
                g=rng.normal(size=(T,d))*np.sqrt(energy/d)[:,None]
                g[:,0]+=1
                m=np.zeros(d);det=CrossTimeMonitor(beta,2.5)
                for n in range(T):
                    obs=det.observe(g[n],m,n)
                    self.assertAlmostEqual(float(scores[n,j,0]),obs['z'],places=10)
                    m=beta*m+(1-beta)*g[n]

    def test_freeze_hashes_match(self):
        f=json.loads((study.ROOT/'frozen_thresholds.json').read_text())
        self.assertEqual(f['protocol_sha256'],study.digest(study.ROOT/'protocol.json'))
        self.assertEqual(f['code_sha256'],study.digest(study.ROOT/'study.py'))

    def test_saved_traces_reproduce_reported_counts(self):
        report=json.loads((study.ROOT/'evaluation_results.json').read_text())
        for row in report['records']:
            z=np.load(study.ROOT/row['trace_file'])
            alerts=np.unpackbits(z['alerts_packed'],axis=0,count=int(z['active_steps'])).astype(bool)
            event=int(z['event_relative_index']);prefix=row['metadata']['expected_baseline_harmful_prefix_steps']
            for ti,track in enumerate(z['track_order']):
                for mi,method in enumerate(z['method_order']):
                    m=row['metrics'][str(track)][str(method)]
                    self.assertEqual(int(alerts[event:event+32,:,ti,mi].any(0).sum()),m['first32']['events'])
                    if prefix:
                        self.assertEqual(int(alerts[event:event+prefix,:,ti,mi].any(0).sum()),m['timely']['events'])


if __name__=='__main__':
    unittest.main()
