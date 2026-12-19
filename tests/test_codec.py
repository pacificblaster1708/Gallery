"""Byte-level checks including final-byte padding, malformed headers and simultaneous events."""
import itertools
import unittest
import numpy as np
from codec import (bits_for,pack,unpack,route,load_table,export_table,order_words,
                   counter_frame,request_word,decode_request,message)

class PackingTest(unittest.TestCase):
    def test_roundtrip(self):
        rng=np.random.default_rng(20)
        for n in (0,1,37,128,257):
            for width in (0,1,3,5,8,13,16,28,32):
                x=rng.integers(0,1<<width,n)
                data,bits=pack((x,width),(x[::-1],width))
                self.assertEqual(len(data),(2*n*width+7)//8)
                y,z=unpack(data,(n,width),(n,width))
                np.testing.assert_array_equal(x,y)
                np.testing.assert_array_equal(x[::-1],z)
        with self.assertRaises(ValueError):pack(([-1],1))
        with self.assertRaises(ValueError):pack(([2],1))
        with self.assertRaises(ValueError):unpack(b'\x82',(1,2))
    def test_causal_stream(self):
        rng=np.random.default_rng(414)
        for d in (1,13,128):
            T=8
            x=rng.integers(0,2,(T,15,d))
            x[:,0]=0
            ids=rng.permutation(d)
            lut=rng.integers(np.arange(T+2),T+2,size=(d,T+2))
            data,bits=export_table(ids,lut,T)
            self.assertEqual(bits,d*bits_for(d)+d*(T+1)*bits_for(T+1))
            i,m=load_table(data,d,T)
            ys=np.stack(list(route(x,i,m)))
            first=np.where(x.any(0),x.argmax(0)+1,T+1)
            q=lut[np.arange(d),first[:,ids]]
            np.testing.assert_array_equal(ys,q[None]==np.arange(1,T+1)[:,None,None])
            m[0,2]=1
            with self.assertRaises(ValueError):export_table(ids,m,T)
    def test_first_order(self):
        pairs=np.array([[0,1],[1,0]])
        for t in range(1,5):
            x=np.array(list(itertools.product([0,1],repeat=2*t))).reshape(-1,t,2)
            h=np.where(x.any(1),x.argmax(1),t)
            for n in (1,3,len(h)):
                payload,bits,m=counter_frame(x[:n],pairs)
                a,b=h[:n,0],h[:n,1]
                score=((a<b)+.5*(a==b)).mean()
                np.testing.assert_allclose(m,[score,1-score])
                self.assertEqual(bits,2*(2*n).bit_length())
    def test_feedback(self):
        rng=np.random.default_rng(444)
        for t,c in ((1,4),(16,70),(32,512)):
            for precision in (1,2,3):
                fine=rng.integers(0,16,(t,c),dtype=np.uint8)
                cap=(1<<precision)-1
                for fixed in (True,False):
                    lengths=[1] if t==1 else [1,2,4,8]
                    for L in lengths:
                        j=t-L
                        rebuilt,stats=message(fine,precision,[L] if fixed else lengths,(j,L),fixed)
                        expected=np.minimum(fine,cap)
                        expected[j:]=fine[j:]
                        np.testing.assert_array_equal(rebuilt,expected)
                        self.assertEqual(stats['reply_bytes'],c*L if fixed else int((fine[j:]>=cap).sum()))
                rebuilt,stats=message(fine,precision,lengths,None)
                self.assertEqual(stats['request_bits'],1)
                self.assertEqual(stats['reply_bytes'],0)
                np.testing.assert_array_equal(rebuilt,np.minimum(fine,cap))
        with self.assertRaises(ValueError):request_word(10,[3],(9,3))
        with self.assertRaises(ValueError):decode_request(b'\x1f',10,[1,2])
if __name__=='__main__':unittest.main()
