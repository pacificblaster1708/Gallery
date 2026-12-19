import unittest
import torch
import precision
import theory_gallery

class APTests(unittest.TestCase):
    def test_extrema(self):
        for n in (3,5,7):
            for law in ('random','ties','separated'):
                torch.manual_seed(n)
                rows=theory_gallery.ap(dict(n=n,law=law,delta=2),'cpu')
                self.assertEqual(len(rows),n)
                self.assertTrue(all(r['max_endpoint_error']<1e-10 for r in rows))

    def test_shelf(self):
        d=torch.tensor([[1,0,0,8,4,5,0],[0,4,0,3,0,2,3]])
        y=torch.tensor([0,0,1,1,0,1,2])
        for k in (1,2,5,7):
            shelf=precision.shelf(d,y,k)
            for shift in (0,1,3):
                low,high=precision.bound(shelf,shift)
                for ci in range(3):
                    match=y==ci
                    for target,delta in [(low,shift),(high,-shift)]:
                        rankings=torch.argsort(d+match.long()*delta,dim=1,stable=True)[:,:k]
                        g=match[rankings].double()
                        ap=(g*g.cumsum(1)/(torch.arange(k)+1)).sum(1)/min(k,int(match.sum()))
                        torch.testing.assert_close(target[:,ci],ap)
    def test_equal_support_reordering(self):
        # At depth 2 the relevant set is unchanged but the relevant item moves.
        s=precision.shelf(torch.tensor([[0,1]]),torch.tensor([0,1]),2)
        lo,hi=precision.bound(s,2)
        self.assertEqual(float(lo[0,0]),.5)
        self.assertEqual(float(hi[0,0]),1.)
        self.assertEqual(float(precision.blind(s[4],2,0)),0.)
