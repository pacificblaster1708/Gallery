"""Check the static-input reduction independently of the training code."""
import unittest
import torch
from nets import direct_block,two_phases,Graph

def loop(v,currents):
    count=torch.zeros_like(v)
    first=torch.full_like(v,len(currents)+1)
    for i,d in enumerate(currents,1):
        v=v+d
        pulse=(v>=1)
        first=torch.where((count==0)&pulse,i,first)
        v=v-pulse.long()
        count=count+pulse.long()
    return count,v,first

class DirectTests(unittest.TestCase):
    def test_incoming_residue(self):
        a,b=torch.meshgrid(torch.arange(-32,49).double()/8,torch.arange(-64,65).double()/16,indexing='ij')
        for m in (0,1,2,3,4,7,8,16):
            actual=direct_block(a,b,m)
            ref=loop(a,[b]*m)
            for x,y in zip(actual,ref,strict=True):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
    def test_two_phases(self):
        a,b=torch.meshgrid(*(torch.arange(-64,65).double()/16,)*2,indexing='ij')
        for m,n in [(1,0),(1,1),(4,4),(5,4),(8,8),(12,4)]:
            c,h=two_phases(a,b,m,n)
            num,_,first=loop(torch.zeros_like(a),[a]*m+[b]*n)
            self.assertTrue(torch.equal(c,num.long()) and torch.equal(h,first.long()))
    def test_static_control(self):
        torch.manual_seed(3)
        for mode in ['spike','constant']:
            g=Graph(7,width=32,pilot=True,mode=mode).eval()
            point=torch.rand(4,20,3)
            with torch.no_grad():
                z,s=g(point)
                z2,h,c=g.direct(point)
                self.assertTrue(torch.equal(s.sum(1),c))
                self.assertTrue(torch.equal(h,torch.where(s.any(1),s.argmax(1)+1,9)))
                torch.testing.assert_close(z,z2)
        with self.assertRaises(ValueError):
            Graph(7,mode='analog').direct(point)
