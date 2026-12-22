"""Synthetic invariants and exhaustive small continuation tests."""
import itertools
import unittest
import numpy as np
import torch
import next as cli
from pulse_compiler import (T,S,atoms,center,prefix,Compiler,check_stream,cap_stream)
from stability import certified,evaluate_stops
from search_stream import frame,decode


class Pulse(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(220)
        self.x=rng.integers(1,S+1,(32,8));self.g=rng.integers(1,S+1,(30,8))
        self.x[0]=S
        self.old=rng.integers(1,S+1,(32,8))
        self.model=Compiler(self.x,self.old,self.g,'cpu')

    def test_atom_identity_all_prefixes(self):
        g=torch.tensor(self.g).float()
        s0,A=atoms(g)
        x=torch.tensor(self.x)
        for t in range(1,S):
            q=prefix(x,t)
            target=center(-torch.cdist(q.float(),g,p=1))
            reconstruction=torch.stack([s0+sum((A[u-1,j] for j,u in enumerate(row) if u!=S),0)
                                        for row in q])
            torch.testing.assert_close(reconstruction,target,atol=2e-5,rtol=1e-5)
        gap=target[0]-target[1]
        self.assertAlmostEqual(((gap[:,None]-gap[None])**2).mean().item(),
                               2*gap.var(unbiased=False).item(),places=4)

    def test_causal_credit_and_frame(self):
        x=torch.tensor(self.x)
        for budget in [0,1,4,8]:
            for wait in (True,False):
                code,gain=self.model.forward(x,budget,wait=wait,diagnose=True)
                self.assertTrue((gain>=0).all())
                self.assertEqual((gain>0).sum().item(),(code<S).sum().item())
                check_stream(code.numpy(),self.x,budget)
                self.assertTrue((code[0]==S).all())
                for t in range(1,S):
                    # Replace the unseen suffix by absence. Everything sent through t must agree.
                    y=self.model.forward(prefix(x,t),budget,wait=wait)
                    self.assertTrue(torch.equal(prefix(code,t),prefix(y,t)))
                for row in code.numpy():
                    buf=frame(row)
                    self.assertEqual(len(buf),8+int((row<S).sum()))
                    np.testing.assert_array_equal(decode(buf,len(row)),row)
        for bad in (b'',bytes([2,1,1]+[0]*7),bytes([1,9]+[0]*7),bytes([0]*9)):
            with self.assertRaises(ValueError):decode(bad,8)

    def test_comparator_credit(self):
        x=self.x
        comp=cap_stream(np.where(x%2==0,x,S),x,5)
        ceil=(comp[:,:,None]<=np.arange(1,S)).sum(1)
        code=self.model.emit(x,5,ceiling=torch.tensor(ceil))
        self.assertTrue(((code[:,:,None]<=np.arange(1,S)).sum(1)<=ceil).all())
        for t in range(1,S):
            limit=ceil.copy();limit[:,t:]=8
            alt=self.model.emit(x,5,ceiling=torch.tensor(limit))
            np.testing.assert_array_equal(np.where(code<=t,code,S),np.where(alt<=t,alt,S))
        rows,stats=evaluate_stops(code,self.g,5,'cpu')
        self.assertEqual(stats['ordered_topk_exact'],1)
        self.assertTrue(all(r['certified']>=r['loose'] for r in rows))

    def test_robust_topk_exhaustive(self):
        rng=np.random.default_rng(43)
        for t in (3,6,7,8):
            for _ in range(12):
                g=rng.integers(1,S+1,(7,4))
                g[1]=g[0] # archive ties
                y=rng.choice([1,t,S,S],(1,4))
                budget=max(2,int((y<S).sum()))
                def ranking(x):return tuple(np.argsort(abs(g-x).sum(1),kind='stable')[:3])
                here=ranking(y)
                ok=all(ranking(z)==here for z in itertools.product(
                    *(range(t+1,S+1) if v==S else [v] for v in y[0]))
                    if sum(v!=S for v in z)<=budget)
                got,loose=certified(torch.tensor(y),torch.tensor(g),t,budget,3)
                self.assertEqual(ok,bool(got))
                self.assertFalse(bool(loose) and not ok)

    def test_jobs(self):
        jobs=cli.schedule('full')
        self.assertEqual(len(jobs),60)
        self.assertCountEqual(jobs,sum(cli.partitions('full',8),[]))
        self.assertEqual(cli.exact([.1,.1,.1]),.25)
if __name__=='__main__':unittest.main()
