import itertools
import unittest
import numpy as np
import torch
from future import distances,best_gap,surviving,limits

class JointBounds(unittest.TestCase):
    def test_enumerate_every_corner(self):
        rng=np.random.default_rng(616)
        for n in [1,2,3,5]:
            g=torch.from_numpy(rng.integers(1,6,(13,n)))
            low=torch.from_numpy(rng.integers(1,6,(9,n)))
            hi=torch.from_numpy(rng.integers(1,6,(9,n))).maximum(low)
            mid,m2,l,u=distances(g,low,hi)
            exact=best_gap(mid,m2,torch.arange(len(g)).expand(len(low),-1))
            corners=torch.tensor(list(itertools.product([0,1],repeat=n)))
            z=low[:,None,:]+(hi-low)[:,None,:]*corners
            d=(z[:,:,None,:]-g).abs().sum(3)
            expected=(d[:,:,:,None]-d[:,:,None,:]).amax(1)
            self.assertTrue(torch.equal(2*expected,exact))
            for k in (1,4,12):
                winners=d.argsort(dim=-1,stable=True)[:,:,:k]
                last=torch.ones(len(low),len(g),dtype=torch.bool)
                for keep in surviving(g,low,hi,k).values():
                    self.assertTrue(keep.gather(1,winners.flatten(1)).all())
                    self.assertTrue((keep<=last).all())
                    last=keep

    def test_appendix_counterexamples(self):
        from gallery import radius,rank
        archive=np.array([[1,1],[3,3]])
        q=np.array([[1,3]])
        y=np.array([[3,1]])
        self.assertEqual(2*radius(q,y,archive)[0],8)
        self.assertTrue(np.array_equal(rank(q,archive)[1],rank(y,archive)[1]))
        archive=np.array([[3],[1]])
        q=np.array([[1]])
        y=np.array([[2]])
        self.assertEqual(2*radius(q,y,archive)[0],2)
        self.assertEqual(np.ptp(rank(q,archive)[1]),2)
        self.assertNotEqual(rank(y,archive)[0][0,0],rank(q,archive)[0][0,0])

    def test_tied_terminal(self):
        g=torch.tensor([[1,2],[1,2],[2,2],[2,2],[2,2],[2,1]])
        for k in range(1,len(g)+1):
            order=(g[:,None,:]-g).abs().sum(-1).argsort(dim=1,stable=True)
            gold=torch.zeros_like(order,dtype=torch.bool).scatter(1,order[:,:k],True)
            for v in surviving(g,g,g,k).values():
                self.assertTrue(torch.equal(v,gold))

    def test_information_order(self):
        ids=torch.tensor([1,0])
        lut=torch.tensor([[0,4,2,5,4,5],[0,2,2,4,5,5]])
        full=torch.tensor(list(itertools.product(range(1,6),repeat=2)))
        y=lut[torch.arange(2),full[:,ids]]
        for t in range(1,5):
            revealed=full.masked_fill(full>t,5)
            lastlo=torch.zeros_like(y)
            lasthi=torch.full_like(y,5)
            for mode in ('observed','emissions','router'):
                lo,hi=limits(revealed,ids,lut,t,4,mode)
                self.assertTrue(((lo>=lastlo)&(hi<=lasthi)&(lo<=y)&(y<=hi)).all())
                if mode=='router':
                    for j in range(len(full)):
                        feasible=y[(revealed==revealed[j]).all(1)]
                        self.assertTrue(torch.equal(lo[j],feasible.amin(0)))
                        self.assertTrue(torch.equal(hi[j],feasible.amax(0)))
                lastlo,lasthi=lo,hi

    def test_strict_improvement(self):
        # Unresolved first coordinate affects both records equally.
        g=torch.tensor([[1,1],[1,2]])
        l=torch.tensor([[1,1]])
        u=torch.tensor([[5,1]])
        keep=surviving(g,l,u,1)
        self.assertTrue(keep['independent'].all())
        self.assertEqual(keep['joint1'].tolist(),[[True,False]])

if __name__=='__main__':unittest.main()
