"""Paired report checks use algebraic fixtures and never write evidence."""
from dataclasses import replace
import unittest
import numpy as np
from suite import Job
from paired import Matched,summary
from report import holm,sign_test
from identity import METHODS

class PairedTests(unittest.TestCase):
    def test_units(self):
        for n in (3,):
            x=np.arange(n)/n-.42
            rec=summary(x)
            np.testing.assert_allclose(rec['paired_seed_p'],sign_test(x))
            loo=[np.delete(x,j).mean() for j in range(n)]
            self.assertAlmostEqual(rec['loo_min'],min(loo))
            self.assertAlmostEqual(rec['loo_max'],max(loo))
            self.assertEqual(rec['negative']+rec['positive']+rec['tied'],n)
        with self.assertRaises(ValueError):summary(np.zeros(4))
        with self.assertRaises(ValueError):summary(np.full(3,np.nan))

    @staticmethod
    def fake(job,step):
        return dict(rows=[dict(method=m,tick=t,map10=.25+step*(m=='clock')*t/8)
                      for m in METHODS['gallery'] for t in (1,2,4,8)],
                    refreshed=[dict(tick=t,map10=.2) for t in (1,2,4,8)])
    def test_matching(self):
        run=Matched()
        row=dict(study='gallery',dataset='objbg')
        for i in range(3):
            job=Job('gallery','objbg','fresh',i,1024)
            run.add(job,self.fake(job,.04))
            row['seed'+str(i)]=.04*15/32
            alt=replace(job,width=64)
            run.add(alt,self.fake(alt,.02))
        out=run.tables(3,[row],holm)
        r=out['paired_interventions'][0]
        self.assertEqual(len(out['paired_curves']),4)
        self.assertEqual(len(out['paired_controls']),22)
        self.assertEqual(r['changes'],'width=64')
        self.assertAlmostEqual(r['mean_gain'],-.02*15/32)
        self.assertEqual(r['seeds'],3)
        self.assertEqual(r['negative'],3)
        with self.assertRaises(ValueError):run.add(job,self.fake(job,.04))
        row['seed0']+=.01
        with self.assertRaises(ValueError):run.tables(3,[row],holm)
    def test_duplicates(self):
        main=Job('gallery','objbg','fresh',0,1024)
        d=self.fake(main,.1)
        d['rows']+=d['rows'][:1]
        with self.assertRaises(ValueError):Matched().add(main,d)
        with self.assertRaises(ValueError):Matched().add(replace(main,pilot=True),d)
