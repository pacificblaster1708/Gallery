"""Independent finite checks of archive channel uncertainty and timing constraints."""
import itertools,unittest
import numpy as np
from gallery import apply,translator,channel_law,radius,prefix
from retrieval_controls import transmission

class LossyChannelTests(unittest.TestCase):
    def test_common_erasure_mixture(self):
        rng=np.random.default_rng(81)
        for T,d in [(2,2),(4,7),(8,11)]:
            x=rng.integers(1,T+2,(21,d))
            y=rng.integers(1,T+2,(21,d))
            g=rng.integers(1,T+2,(37,d))
            for c in (0,.1,.5,1):
                alpha=.15
                base=translator(x,y,g,T,[1,T],emit=alpha)
                drop=translator(x,y,g,T,[1,T],emit=alpha,channel=channel_law(d,T,c))
                silent=radius(np.full_like(y,T+1),y,g).mean()
                self.assertAlmostEqual(drop[-1],(1-c)*base[-1]+c*silent)
    def test_mixed_channel_pair_enumeration(self):
        rng=np.random.default_rng(104)
        T=2
        for _ in range(7):
            x=rng.integers(1,4,(9,2))
            y=rng.integers(1,4,(9,2))
            g=rng.integers(1,4,(6,2))
            ker=channel_law(2,T,[.4,.05],delay=1)
            model=translator(x,y,g,T,[1,2],emit=.07,channel=ker)
            maps=[(0,p,q,3) for p in [1,2,3] for q in [2,3]]
            def score(ids,table):
                total=0.
                for z in itertools.product(range(1,4),repeat=2):
                    proba=ker[0,x[:,0]-1,z[0]-1]*ker[1,x[:,1]-1,z[1]-1]
                    sent=apply(np.array([z]),(np.array(ids),np.array(table),0))
                    cost=sum(.5*radius(prefix(sent,h,2),y,g) for h in (1,2))+.07*(sent<=2).sum()
                    total+=float((proba*cost).mean())
                return total
            best=min(score(i,j) for i in ((0,1),(1,0)) for j in itertools.product(maps,repeat=2))
            self.assertAlmostEqual(model[2],best)
            self.assertAlmostEqual(score(*model[:2]),best)
    def test_noncausal_silence(self):
        x=np.array([[3],[3]])
        y=np.array([[1],[1]])
        g=np.array([[1],[3]])
        a=translator(x,y,g,2,[1,2],kind='offline')
        b=translator(x,y,g,2,[1,2])
        self.assertEqual(a[-1],0)
        self.assertEqual(b[-1],2)
        np.testing.assert_array_equal(apply(x,a),y)
        with self.assertRaises(ValueError):
            translator(x,y,g,2,[1,2],channel=np.ones((1,3,3))/3)
    def test_opposite_loss_masks(self):
        x=np.full((11,8),2)
        rng=np.random.default_rng(37)
        a=transmission(x,8,8,rng,'alternating',1)
        b=transmission(x,8,8,rng,'mismatch',1)
        np.testing.assert_array_equal(a+b,x+9)
if __name__=='__main__':unittest.main()
