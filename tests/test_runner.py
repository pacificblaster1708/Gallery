"""Queue accounting, data isolation, statistical units and recovery after interruption."""
from contextlib import redirect_stdout,redirect_stderr
import io
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import json
import numpy as np
import torch

import nets
from config import settings,folder
from datasets import load,cache,groups,transfer_sets,analysis_groups
from identity import old_key,verify_artifacts,record_artifacts,claim,active,Busy,atomic_json
from suite import jobs,distribute,family,Job,TIERS,input_pairs
from report import sign_test,holm,bootstrap,cross_seed,cluster_bootstrap,collect
from forecast import estimate,reference
from strata import session_means

class GridTests(unittest.TestCase):
    def test_all_job_names(self):
        counts={'pilot':(12,15),'scout':(42,54),'core':(42,54),'main':(210,246),'full':(582,702),'primary':(42,54),'confirm':(582,702)}
        x=SimpleNamespace(data=Path('data'),out=Path('runs'),energy=False)
        before=set()
        for tier in TIERS:
            items=jobs('all',tier)
            paths={j.name() for j in items}
            classification=len({family(j) for j in items if j.study=='gallery'})
            self.assertEqual((len(items),len(items)+classification),counts[tier])
            self.assertEqual(len(paths),len(items))
            self.assertTrue(before.issubset(paths))
            if tier not in ('pilot','primary'):before=paths
            for j in items:
                opt=settings(j.args(x))
                self.assertEqual(folder(opt),x.out/j.name())
                self.assertEqual(opt.device,'cuda')
                self.assertEqual(opt.pilot,tier=='pilot')
        self.assertTrue(set(jobs('all','primary')).issubset(jobs('all','confirm')))
        self.assertTrue(set(jobs('all','full')).issubset(jobs('all','confirm')))
        self.assertEqual([len(jobs(study,'full')) for study in ('gallery','meter','refine')],[192,201,189])
        self.assertIn(('pb',1024),input_pairs(jobs('all','full')))
        self.assertNotIn(('pb',48),input_pairs(jobs('all','pilot')))

    def test_shards(self):
        data=jobs('all','full')
        for n in [1,2,3,7,8,31,70,581]:
            order=[]
            families={}
            for i,shard in enumerate(distribute(data,n)):
                for unit in shard:
                    for k,j in unit:
                        order.append(k)
                        self.assertEqual(families.setdefault(family(j),i),i)
            self.assertEqual(sorted(order),list(range(len(data))))

    def test_cli_rejects(self):
        with redirect_stderr(io.StringIO()):
            for cmd in ('meter --dataset m10 --device cpu','refine --dataset shd --batch 1',
                'gallery --dataset ssc','meter --dataset m40 --encoding lag',
                'refine --dataset shd --size 2 --lengths 3','meter --dataset m40 --epochs 0'):
                with self.assertRaises(SystemExit):settings(cmd.split())

    def test_forecast_reuse(self):
        info={'fits':{'old':{'original_seconds':3.,'elapsed_seconds':3.},
                      'new':{'original_seconds':7.,'elapsed_seconds':7.}},'last_invocation_seconds':15.}
        ref=reference(info)
        job=jobs('gallery','scout')[0]
        self.assertEqual(estimate(job,ref,True),15.)
        self.assertEqual(estimate(job,ref,False),12.)
        self.assertEqual(old_key({'variant':'warm','seed':0}),old_key({'variant':'fresh','seed':0}))
        self.assertNotEqual(old_key({'seed':1}),old_key({'seed':0}))

    def test_transfer_is_evaluation_only(self):
        for j in jobs('all','full'):
            self.assertNotEqual(j.dataset,'pb')
            for t in transfer_sets(j):
                self.assertIn(t,('objonly','objbg','pb'))
                self.assertNotEqual(t,j.dataset)
                self.assertIn(j.dataset,('objonly','objbg'))

class InputTests(unittest.TestCase):
    def test_partition(self):
        labels=np.repeat(np.arange(10),65)
        for weights in ([60,10,15,15],[55,10,10,15],[65,10,25],[3,2]):
            a=groups(labels,weights)
            self.assertEqual(sorted(np.concatenate(a).tolist()),list(range(len(labels))))
            for ix,j in zip(a,groups(labels,weights)):
                self.assertEqual(len(np.unique(labels[ix])),10)
                np.testing.assert_array_equal(ix,j)
        with self.assertRaises(ValueError):groups(np.array([0,0,1,1]),[1,1,1])

    def test_training_only_pilot(self):
        with tempfile.TemporaryDirectory() as d:
            # Deliberately omit the test keys. A pilot must not request them.
            xx=np.arange(1200).reshape(-1,1,1)
            y=np.arange(len(xx))%10
            np.savez(cache(d,'m10',48),train_x=xx,train_y=y)
            x,y,xv,yv=load(d,'m10',48,pilot=True)
            self.assertEqual(len(x)+len(xv),600)
            self.assertFalse(set(x.flatten())&set(xv.flatten()))
            self.assertTrue((x[:,0,0]%10==y).all())
            self.assertTrue((xv[:,0,0]%10==yv).all())
            with self.assertRaises(KeyError):load(d,'m10',48,pilot=False)

    def test_group_disjointness(self):
        speaker=np.array([1,1,1,2,3,4,4,5,5])
        known=np.isin(speaker,[1,3])
        sets=dict(analysis_groups(speaker,known))
        self.assertTrue((sets['overlap']^sets['unseen']).all())
        self.assertEqual(len(list(analysis_groups(speaker,np.zeros_like(known)))),2)
        _,ids=np.unique(speaker,return_inverse=True)
        np.testing.assert_allclose(session_means(np.arange(9),ids),[1.,3.,4.,5.5,7.5])

    def test_rate_and_surrogate(self):
        x=torch.tensor([-2.,-.5,0.,.5,2.],requires_grad=True)
        s=nets.step(x)
        torch.testing.assert_close(s,torch.tensor([0.,0.,1.,1.,1.]))
        s.sum().backward()
        torch.testing.assert_close(x.grad,torch.tensor([0.,.5,1.,.5,0.]))
        z=nets.response(torch.tensor([[.3,2.,-.1]]),4)
        torch.testing.assert_close(z.sum(1),torch.tensor([[1.,4.,0.]]))

    def test_graph_backward(self):
        for mode in ('spike','analog','constant'):
            nets.seed_all(9)
            g=nets.Graph(5,15,8,True,mode)
            x=torch.randn(4,18,3)
            z,s=g(x)
            self.assertEqual(s.shape,(4,8,15))
            self.assertTrue(((s==0)|(s==1)).all())
            torch.nn.functional.cross_entropy(z,torch.arange(4)).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters()))

class RecoveryTests(unittest.TestCase):
    def test_resume_exact(self):
        args=SimpleNamespace(lr=.002,epochs=3,seed=0,device='cpu',batch=4)
        x=np.random.default_rng(7).standard_normal((20,9,3)).astype('float32')
        y=np.arange(20)%3
        tr,val=np.split(np.arange(len(y)),[16])
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            p=Path(d)
            def run(which):
                nets.seed_all(99)
                return nets.fit(nets.Graph(3,8,8,True),x,y,tr,val,args,p/which)
            standard=run('whole')
            real=nets.save
            def cut(path,content):
                real(path,content)
                if path.suffix=='.resume' and content['next']==1:
                    raise InterruptedError('simulated preemption at epoch boundary')
            with patch('nets.save',cut):
                with self.assertRaises(InterruptedError):run('continued')
            self.assertTrue((p/'continued.resume').is_file())
            actual=run('continued')
            self.assertFalse((p/'continued.resume').exists())
            self.assertEqual(args._fits['continued']['resumed_after'],1)
            for k,v in standard.state_dict().items():
                torch.testing.assert_close(v,actual.state_dict()[k],rtol=0,atol=0)
            def history(name):return torch.load(p/name,weights_only=True)['history']
            self.assertEqual(history('whole.pt'),history('continued.pt'))

    def test_lock_and_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            flag=p/'worker.lock'
            with claim(flag):
                self.assertTrue(active(flag))
                with self.assertRaises(Busy):
                    with claim(flag):pass
            self.assertFalse(active(flag))
            (p/'weights.pt').write_bytes(b'abc')
            data={'artifacts':record_artifacts(p)}
            atomic_json(p/'check.json',data)
            self.assertTrue(verify_artifacts(p,json.loads((p/'check.json').read_text()),True))
            (p/'weights.pt').write_bytes(b'xyz')
            import identity
            identity._cached.cache_clear()
            self.assertFalse(verify_artifacts(p,data,True))

    def test_no_partial_collection(self):
        with self.assertRaises(SystemExit):
            collect(None,jobs('all','pilot'),lambda j,a:'pending')

class StatisticsTests(unittest.TestCase):
    def test_discrete_tests(self):
        self.assertEqual(sign_test(np.ones(3)),.25)
        self.assertEqual(sign_test(np.zeros(3)),1.)
        np.testing.assert_allclose(holm([.08,.02,.25]),[.16,.06,.25])
        self.assertEqual(bootstrap(np.ones(5),np.random.default_rng(),10),[1.,1.])
        cluster=cluster_bootstrap(np.array([0.,0.,0.,1.]),np.array([0,0,0,1]),np.random.default_rng(),50)
        self.assertAlmostEqual(cluster['equal_speaker_gain'],.5)

    def test_means(self):
        ident=dict(study='refine',dataset='shd',mode='spike',encoding='local',variant='mixed',
                   q=32,hidden_width=128,preview_bits=1,plain=False,grouped=False,resolution=64,method='probe',length=4)
        records=[dict(ident,seed=i,metric=i) for i in range(5)]
        mean=cross_seed(records,5)
        self.assertEqual(mean[0]['metric_mean'],2)
        self.assertAlmostEqual(mean[0]['metric_sd'],np.sqrt(2.5))
        with self.assertRaises(ValueError):cross_seed(records[:-1],5)
        with self.assertRaises(ValueError):cross_seed(records+records[:1],5)

if __name__=='__main__':unittest.main()
