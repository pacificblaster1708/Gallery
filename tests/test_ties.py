import itertools,unittest
import numpy as np
from retrieval_controls import tie_expectation,tie_membership

class TieAudit(unittest.TestCase):
    def test_full_enumeration(self):
        rng=np.random.default_rng(71)
        relevance=np.array([0,1,0,1,1,1])
        d=np.r_[rng.integers(0,4,(24,6)),np.zeros((1,6),int),np.arange(6)[None,:]]
        y=np.arange(len(d))%2
        allorders=np.array(list(itertools.permutations(range(6))))
        for k in range(1,7):
            ids=d.argsort(axis=1,kind='stable')
            ap,hit=tie_expectation(d,ids,relevance,y,k)
            prob=tie_membership(d,k)
            for i,row in enumerate(d):
                sorted_orders=allorders[(np.diff(row[allorders],axis=1)>=0).all(1),:k]
                rel=(relevance[sorted_orders]==y[i])
                score=(rel*rel.cumsum(1)/np.arange(1,k+1)).sum(1)/min(k,(relevance==y[i]).sum())
                self.assertAlmostEqual(ap[i],score.mean())
                self.assertAlmostEqual(hit[i],rel[:,0].mean())
                mean=np.stack([(sorted_orders==u).any(1) for u in range(6)]).mean(1)
                np.testing.assert_allclose(prob[i],mean,rtol=0,atol=1e-14)
if __name__=='__main__':unittest.main()
