"""Reporting regressions. Test tensors and fixtures are independent of the H100 queue."""
import tempfile
from pathlib import Path
import collections
import itertools
import unittest
import numpy as np
import report,evidence
from suite import Job,jobs

class EvidenceTests(unittest.TestCase):
    def test_cannot_overwrite_factor(self):
        with self.assertRaises(ValueError):
            report.identified({'q':32},{'q':1})
        raw=[]
        for i in range(5):
            ident=report.annotation(Job('meter','shd','base',i,64),dict(system=dict(device='fixture')))
            raw.append(report.identified(ident,dict(method='order',mix='natural',size=32,shift=0.,width=.2*i)))
        rec=report.cross_seed(raw,5)[0]
        self.assertEqual(rec['hidden_width'],128)
        self.assertAlmostEqual(rec['width_mean'],.4)
    def test_controls(self):
        rows=[dict(family='stress',seed=seed,draw=i,method='test',level=1,fault='test',v=x)
              for seed,vals in enumerate([(1,2),(3,)]) for i,x in enumerate(vals)]
        a=next(report_row for report_row in evidence.aggregate(rows,()))
        self.assertAlmostEqual(a['v_mean'],2.25)
        self.assertEqual(a['observations'],3)
        self.assertEqual(a['seeds'],2)
        for r in rows:r['family']='variable'
        with self.assertRaises(ValueError):list(evidence.aggregate(rows,()))
    def test_distinct_hardware(self):
        rows=[dict(family='hardware',seed=i,environment=e,scope='test',batch=32,joules_per_item='')
              for i,e in enumerate(['A','A','B'])]
        out=list(evidence.aggregate(rows,()))
        self.assertEqual(len(out),2)
        self.assertNotIn('joules_per_item_mean',out[0])
    def test_paired_class_counts(self):
        fake={'labels':np.array([0,0,1]),'coarse':np.array([1,0,0],bool),'fine':np.ones(3,bool),
              'a':np.array([0,1]),'b':np.array([4,5]),'correct':np.array([[0,1],[0,1],[0,0]])}
        for k in ['value','traffic','raw','gru','spectrum','activity','state','oracle']:
            fake[k+'_4']=np.array([1,1,0])
        rows=list(evidence.sensor_cases(fake))
        a=next(r for r in rows if r.get('group')=='all' and r['method']=='value')
        self.assertAlmostEqual(a['accuracy'],2/3)
        self.assertAlmostEqual(a['repairs'],1/3)
        self.assertAlmostEqual(a['unavoidable'],1/3)
    def test_main_settings(self):
        c=collections.Counter()
        for j in jobs('all','confirm'):
            if evidence.main_setting(j):c[j.study,j.dataset]+=1
        self.assertEqual(set(c.values()),{3})
        self.assertEqual(len(c),14)
    def test_column_grid(self):
        trial=[]
        for st in evidence.DATASETS:
            for ds,m,col,i in itertools.product(evidence.DATASETS[st],evidence.METHODS[st],evidence.METRICS[st],range(3)):
                trial.append(dict(study=st,dataset=ds,method=m,metric=col,seed=i,score=0.))
        cells=evidence.summarize_cells(trial,evidence.DATASETS,3)
        primary=[dict(study=st,dataset=ds,mean_gain=0.,seed_sd=0.,paired_seed_p=1.,holm_within_study=1.)
                 for st,datasets in evidence.DATASETS.items() for ds in datasets]
        with tempfile.TemporaryDirectory() as tmp:
            for st in evidence.DATASETS:
                files=evidence.latex(Path(tmp),cells,primary,st)
                self.assertTrue(all(f.is_file() for f in files))
                self.assertEqual(len(files[0].read_text().splitlines()),{'meter':7,'gallery':4,'refine':13}[st])
        with self.assertRaises(ValueError):evidence.summarize_cells(trial[:-1],evidence.DATASETS,3)
        with self.assertRaises(ValueError):evidence.summarize_cells(trial+trial[:1],evidence.DATASETS,3)
