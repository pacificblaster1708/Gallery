import torch
import unittest
from nets import Graph

class PointAlternatives(unittest.TestCase):
    def test_points(self):
        torch.manual_seed(4)
        x=torch.randn(4,48,3)
        for mode in ['one_step','k10','k40','pointwise','count_tie']:
            model=Graph(10,24,pilot=True,mode=mode).eval()
            logits,s=model(x)
            self.assertEqual(s.shape,(4,8,24))
            out,h,c=model.direct(x)
            self.assertTrue(torch.equal(c,s.sum(1)))
            self.assertTrue(torch.equal(out,logits))
            logits.sum().backward()
            self.assertTrue(all(t.grad is not None and t.grad.isfinite().all() for t in model.parameters()))
            if mode in ('k10','k40'):self.assertEqual(model.blocks[0].k,int(mode[1:]))
            if mode=='pointwise':self.assertFalse(hasattr(model.blocks[0],'k'))
            if mode=='one_step':self.assertEqual(model.blocks[0].ticks,1)



    def test_local_control(self):
        import itertools
        from nets import route_response,first_count_winner,local_slope
        grid=[-.25,0.,.125,.375,.5,.625,.75,.875,1.,1.25]
        h=torch.tensor(list(itertools.product(grid,repeat=3)),dtype=torch.float64)
        h=h.reshape(1,1,-1,3).requires_grad_()
        for t in (1,2,4,8):
            p=route_response(h,t,False)
            q=route_response(h,t,True)
            a=h.max(-1).indices
            d=first_count_winner(h,t)
            quant=(h*t).floor().clamp(0,t)
            self.assertTrue(torch.equal(quant.argmax(-1),d))
            self.assertTrue(torch.equal(p,q))
            self.assertTrue(torch.equal(q,quant.amax(-1).transpose(1,2)/t))
            u=torch.autograd.grad(p.sum(),h)[0]
            v=torch.autograd.grad(q.sum(),h)[0]
            for j,g in [(a,u),(d,v)]:
                chosen=h.gather(-1,j.unsqueeze(-1)).squeeze(-1)
                expected=torch.zeros_like(h).scatter_(-1,j.unsqueeze(-1),local_slope(chosen,t).unsqueeze(-1))
                self.assertTrue(torch.equal(g,expected))
            self.assertGreater(int((u!=v).sum()),0)
            predicted=(a!=d)*(u.square().sum(-1)+v.square().sum(-1))
            self.assertTrue(torch.equal(predicted,(u-v).square().sum(-1)))

    def test_control_graph(self):
        from nets import gradient_audit
        import numpy as np
        torch.manual_seed(262)
        a=Graph(10,24,pilot=True).train()
        b=Graph(10,24,pilot=True,mode='count_tie').train()
        b.load_state_dict(a.state_dict())
        x=torch.randn(8,48,3)
        p,s=a(x)
        q,z=b(x)
        self.assertTrue(torch.equal(p,q))
        self.assertTrue(torch.equal(s,z))
        p.sum().backward()
        q.sum().backward()
        self.assertTrue(torch.equal(a.read.weight.grad,b.read.weight.grad))
        self.assertFalse(torch.equal(a.blocks[0].map.weight.grad,b.blocks[0].map.weight.grad))
        r=gradient_audit(b,x.numpy(),np.arange(8),'fit')
        self.assertEqual([s['layer'] for s in r],[1,2,3,4])
        self.assertTrue(all(s['rerouted']>0 and s['rms_jacobian']>0 for s in r))
        self.assertTrue(all(not block.norm._forward_hooks for block in b.blocks))
