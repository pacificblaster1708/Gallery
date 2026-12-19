"""Only algebraic fixtures. No benchmarks are written."""
import unittest
from collections import defaultdict
from itertools import product
from types import SimpleNamespace
from pathlib import Path
import tempfile
import frontier

def toy(study,disagree=False):
    v=defaultdict(dict)
    panel=[]
    for ds in frontier.DATASETS[study]:
        def put(k,**row):
            v[study,ds][k]={seed:row for seed in range(3)}
        if study=='gallery':
            for m,b,t in product(('fit_cap','instant_cap','trim','random_cap'),(0,1,8,16,32,64,96,128),(1,2,4,8)):
                put((m,b,t),active=b,events=b,peak=b,frame_bytes=0,archive_bits_per_record=0,
                    map10=0.,objective=float(disagree and m=='fit_cap'))
        if study=='meter':
            levels=(0.,.02,.05,.1) if ds in frontier.DATASETS['gallery'] else (0.,.1,.3,.5)
            for (pool,shift),rho,(a,b) in product([('audit',0.)]+[('test',x) for x in levels],
                    (.01,.04,.10),(('order','rate'),('rate','order'))):
                put((a,b,pool,shift,rho),donor_optimum=0.,recipient_optimum=0.,exact_difference=0.,
                    lower_difference=float(disagree),safe_difference=0.,retained=0.)
        if study=='refine':
            for m,l,b in product(('value','traffic','raw','gru'),(1,2,4,8),range(7)):
                panel.append(dict(dataset=ds,method=m,length=l,reverse=b,shared_maximum=0.,
                    blind_maximum=0.,informed_maximum=0.,full_feedback=0.,excess=0.,activity=0.,random=0.))
                for sensor in ('activity','excess','random'):
                    put((m,l,b,sensor),accuracy=float(disagree),bits=6)
    return v,panel

class Frontier(unittest.TestCase):
    def test_schedules(self):
        for study,n in [('gallery',128),('meter',210),('refine',336)]:
            rows=frontier.records(study,*toy(study))
            self.assertEqual(len(rows),n)
            with tempfile.TemporaryDirectory() as f:
                tex=frontier.typeset(f,study,rows).read_text(encoding='utf8')
                self.assertEqual(tex.count(r'\section*'),len(frontier.DATASETS[study]))
            with self.assertRaises(ValueError):frontier.records(study,*toy(study,True))
    def test_require_all_seeds(self):
        jobs=[SimpleNamespace(name=lambda h=h:Path(str(h)),pilot=False,study='gallery',dataset='m10',
                mode='spike',encoding='local',plain=False,grouped=False,variant='fresh',q=32,bits=1,
                width=128,size=1024,seed=h) for h in range(3)]
        examples=[dict(family='capacity',study='gallery',dataset='m10',job=str(h),seed=h,
                       method='fit_cap',cap=32,tick=8) for h in range(3)]
        frontier.handles(jobs,examples)
        with self.assertRaises(ValueError):frontier.handles(jobs,examples[:-1])
        with self.assertRaises(ValueError):frontier.handles(jobs,examples+examples[-1:])
