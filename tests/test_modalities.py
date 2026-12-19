"""Modality invariants and identity-disjoint roles. No benchmark outputs."""
from pathlib import Path
import io,tempfile,unittest
from types import SimpleNamespace
import numpy as np
import torch
from datasets import role_split
from gesture import bins,recording
from nets import Graph,Packets,canonical_order,seed_all

class InputInvariance(unittest.TestCase):
    def test_canonical_xyz(self):
        torch.manual_seed(24)
        x=torch.randint(-3,4,(2,81,3)).float()
        p=torch.randperm(81)
        target=np.array([sorted(m.tolist()) for m in x])
        for ar in (x,x[:,p]):
            np.testing.assert_array_equal(canonical_order(ar).numpy(),target)
        for mode in ('constant','analog','spike'):
            net=Graph(15,24,pilot=True,mode=mode).eval()
            with torch.no_grad():
                for a,b in zip(net(x),net(x[:,p])):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
    def test_gesture_time(self):
        a=np.array([[0.,0.,0.,0.],[7,7,0,15.999],[8,8,1,16],[127,127,0,2047.999],[1,1,1,2048]])
        v=bins(a,128)
        self.assertEqual(v.sum(),4)
        self.assertEqual(v[0,0],2)
        self.assertEqual(v[1,256+17],1)
        self.assertEqual(v[-1,255],1)
        f=io.BytesIO()
        np.save(f,a)
        f.seek(0)
        np.testing.assert_array_equal(recording(f,32),v.reshape(32,4,-1).sum(1))
        with self.assertRaises(ValueError):bins(np.array([[128.,0,0,1]]),64)
    def test_id_roles(self):
        with tempfile.TemporaryDirectory() as d:
            subject=np.arange(23).repeat(11)
            y=np.tile(np.arange(11),23)
            np.savez(Path(d)/'dvs-groups-v1.npz',train=subject,test=np.arange(23,29))
            args=SimpleNamespace(dataset='dvs',grouped=True,pilot=False,data=d)
            for w in ((60,10,15,15),(65,10,25)):
                roles=role_split(args,y,w)
                self.assertEqual(len(roles),len(w))
                self.assertEqual(sum(len(np.unique(subject[i])) for i in roles),23)
                np.testing.assert_array_equal(np.sort(np.concatenate(roles)),np.arange(len(y)))
    def test_image_channels(self):
        seed_all(17)
        x=torch.randint(0,12,(3,8,512)).float()
        x[0,0]=0
        for enc in ('local','linear','stationary','lag'):
            for local in (True,False):
                net=Packets(11,20,32,local=local,vision=True,encoding=enc)
                a,sp=net(x)
                self.assertEqual(tuple(sp.shape),(3,8,20))
                a.sum().backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
                self.assertTrue(bool((net.drive(x)[0,0]==0).all()))
                xx=x.clone()
                xx[:,2]=0
                same=net.drive(x)==net.drive(xx)
                same[:,2]=True
                if enc=='lag':same[:,3]=True
                self.assertTrue(same.all())
if __name__=='__main__':unittest.main()
