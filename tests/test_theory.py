import unittest
import torch
import numpy as np
from theory import jobs,case_id
from pathlib import Path
tag=Path(__file__).resolve().parents[1]/'STUDY'
included=tag.read_text().strip() if tag.is_file() else 'all'
if included in ['all','gallery']:import theory_gallery as g
if included in ['all','meter']:import theory_meter as m
if included in ['all','refine']:import theory_refine as r

class FalsificationTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(17)

    def test_queues(self):
        expected={'gallery':600,'meter':387,'refine':1100}
        for study,n in expected.items():
            if included not in ('all',study):continue
            items=list(jobs(study))
            self.assertEqual(n,len(items))
            self.assertEqual(len(set(map(case_id,items))),n)
            self.assertEqual(len(set(map(case_id,items[:1]+items[:-1]))),n-1)
            for ranks in (1,3,8):
                for gpu in (1,2,4):
                    parts=[]
                    for j in range(ranks):
                        for i in range(gpu):
                            parts+=items[j+i*ranks::ranks*gpu]
                    self.assertEqual(sorted(map(case_id,parts)),sorted(map(case_id,items)))

    @unittest.skipUnless(included in ('all','gallery'),'separate study')
    def test_live(self):
        for law in ['iid','coupled','ties']:
            g.corners(dict(law=law,d=4,s=5),'cpu',True)
        for noise in ['none','erasure','heterogeneous','jitter']:
            rows=g.wiring(dict(d=2,t=3,noise=noise,seed=0),'cpu',True)
            self.assertEqual(len(rows),16)
        for condition in ['iid','tied','changed']:
            rows=g.inclusion(dict(m=15,condition=condition),'cpu',True)
            self.assertEqual(len(rows),6)
            for row in rows:
                self.assertLessEqual(row['coverage'],row['nested'])

    @unittest.skipUnless(included in ('all','meter'),'separate study')
    def test_clock(self):
        for d,s in [(3,3),(4,3),(6,2),(7,5)]:
            m.enumeration(dict(d=d,s=s),'cpu',True)
            m.sharp(dict(d=d,s=s,seed=0),'cpu',True)
        for law in ['confounded','broad']:
            m.bank(dict(d=4,k=4,law=law,seed=2),'cpu',True)
        m.audit(dict(k=4,m=32,n=32),'cpu',True)

    @unittest.skipUnless(included in ('all','refine'),'separate study')
    def test_packets(self):
        for lag in [False,True]:
            r.exhaustive(dict(T=2,q=1,lag=lag),'cpu',True)
            r.scale(dict(T=16,d=32,lag=lag,law='ties'),'cpu',True)
        for density in [0.,.01,.9,1.]:
            r.packet(dict(T=16,cells=70,bits=1,density=density),'cpu',True)
        for law in ['iid','ties','shifted']:
            r.risk(dict(m=39,law=law),'cpu',True)

if __name__=='__main__':unittest.main()
