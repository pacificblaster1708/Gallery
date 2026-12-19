"""Compare capped routes with all feasible masks, including silent coordinates."""
import itertools
import unittest
import numpy as np
import torch
from gallery import translator,apply
from capacity import select,match,install,serialize,verify_anchor,keys
from theory_gallery import capacity

class Capped(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(932)
        for d in (1,2,3,4,5):
            base=rng.integers(1,5,size=d)
            costs=rng.integers(0,8,size=(d,d))
            for B in range(d+1):
                i,j=match(costs,base,B)
                self.assertEqual(len(i),B)
                obtained=np.maximum(0,base[j]-costs[i,j]).sum()
                choices=(sum(max(0,base[k]-costs[order[k],k]) for k in keep)
                    for keep in itertools.combinations(range(d),B) for order in itertools.permutations(range(d)))
                self.assertEqual(obtained,max(choices))
        with self.assertRaises(ValueError):match(costs,base,d+1)

    def test_compact(self):
        rng=np.random.default_rng(9)
        for T in (1,2,4,8):
            for d in (1,3,6):
                x,y,g=[rng.integers(1,T+2,size=(33,d)) for _ in range(3)]
                deadlines=list(range(1,T+1))
                full=translator(x,y,g,T,deadlines)
                info=translator(x,y,g,T,deadlines,components=True)
                for B in range(d+1):
                    state=select(info,B,T)
                    i,j,lut,cost=state
                    payload,bits=serialize(state,d,T)
                    self.assertEqual(len(payload),(bits+7)//8)
                    self.assertAlmostEqual(verify_anchor(x,y,g,T,deadlines,state),cost/len(x))
                    projected,distance=install(state,torch.tensor(g).float(),T)
                    z=projected(torch.tensor(x))
                    dense=np.full_like(x,T+1);dense[:,j]=z.numpy()
                    if B==d:np.testing.assert_array_equal(dense,apply(x,full))
                    for tick in deadlines:
                        pred=torch.where(z<=tick,z,T+1)
                        actual=distance(pred)
                        reference=np.abs(np.where(dense<=tick,dense,T+1)[:,None]-g[None]).sum(2)
                        np.testing.assert_array_equal(actual.numpy(),reference)
                        top=keys(actual,10,torch.arange(len(g))).numpy()
                        np.testing.assert_array_equal(top,np.argsort(reference,axis=1,kind='stable')[:,:10])
                        self.assertLessEqual(int((pred<=T).sum(1).max()),B)
    def test_constructed_rewire(self):
        # Figure in the appendix. Only one input fires on each example.
        x=np.array([[1,2]]*6+[[2,1]]*4)
        y=np.array([[1,1]]*5+[[1,2]]+[[1,1]]*2+[[1,2]]*2)
        g=np.array([[1,1],[2,2]])
        for kind in ('immediate','clock'):
            table=translator(x,y,g,1,[1],kind,components=True)
            cost,_,silent=table
            np.testing.assert_array_equal(silent-cost,[[6,4],[4,0]])
            self.assertEqual(silent.sum()-select(table,2,1)[3],8)
            self.assertEqual(silent.sum()-select(table,1,1,'trim')[3],4)
            self.assertEqual(silent.sum()-select(table,1,1)[3],6)
            # The actual archive mixture never needs both outputs at once.
            tr,dist=install(select(table,2,1),torch.tensor(g,dtype=torch.float32),1)
            self.assertTrue(((tr(torch.tensor(x))<=1).sum(1)==1).all())
            self.assertEqual(int((tr(torch.tensor([[1,1]]))<=1).sum()),2)

    def test_limits(self):
        for law in ('iid','coupled','silent'):
            rows=capacity(dict(d=4,t=4,law=law),'cpu')
            self.assertEqual(10,len(rows))
            self.assertFalse(any(r['mismatches'] for r in rows))
        with self.assertRaises(ValueError):
            serialize((np.array([0,0]),np.array([0,1]),np.ones((2,1),int),0.),2,1)
