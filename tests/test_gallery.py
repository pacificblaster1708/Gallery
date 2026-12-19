"""Exhaustive checks against independent enumerations of rankings and valid interfaces."""
import itertools
import unittest
import numpy as np
from gallery import translator,prefix,apply,radius,quantile,rank,arrival
from retrieval_controls import (legacy_ids,required_slack,calibrate,Shortlist,
                                scale_from_anchors,live_search,transmission)

def maps(T,kind):
    for row in itertools.product(*[range(t,T+2) for t in range(1,T+2)]):
        if kind=='monotone' and sorted(row)!=list(row): continue
        if kind=='immediate' and any(a!=j for j,a in enumerate(row,1)):continue
        if kind=='drop' and any(a not in (j,T+1) for j,a in enumerate(row,1)):continue
        yield np.array([0,*row])

def brute(x,y,g,T,times,price,kind):
    best=np.inf
    d=x.shape[1]
    low,high=g.min(0),g.max(0)
    if kind=='unclipped':low,high=np.ones(d),np.full(d,T+1)
    candidates=list(maps(T,kind))
    orders=itertools.product(range(d),repeat=d) if kind=='reuse' else itertools.permutations(range(d))
    for source in orders:
        # The enumeration is over all products, so it does not use separability.
        for luts in itertools.product(candidates,repeat=d):
            p=np.column_stack([lut[x[:,i]] for i,lut in zip(source,luts)])
            actual=np.mean([np.abs(prefix(p,t,T).clip(low,high)-y.clip(low,high)).sum(1).mean()
                            for t in times])+price*(p<=T).sum(1).mean()
            best=min(best,actual)
    return best

class GalleryTest(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(425)
        for T,price in [(2,0),(2,.5),(3,.125)]:
            x=rng.integers(1,T+2,(13,2))
            y=rng.integers(1,T+2,(13,2))
            g=np.array([[1,2],[2,T+1],[1,T+1]])
            for kind in ('clock','immediate','drop','monotone','reuse','unclipped'):
                ids,lut,value=translator(x,y,g,T,[1,T],kind,price)
                optimum=brute(x,y,g,T,[1,T],price,kind)
                self.assertAlmostEqual(value,optimum,places=9,msg=kind)
                if kind!='reuse':self.assertEqual(sorted(ids),[0,1])
                if kind=='monotone':self.assertTrue((np.diff(lut[:,1:])>=0).all())
                if kind=='drop':
                    self.assertTrue(((lut[:,1:]==T+1)|(lut[:,1:]==np.arange(1,T+2))).all())
                self.assertTrue((lut[:,1:]>=np.arange(1,T+2)).all())
                self.assertTrue((lut[:,-1]==T+1).all())
                p=apply(x,(ids,lut,value))
                for t in range(1,T+1):
                    from_prefix=apply(prefix(x,t,T),(ids,lut,value))
                    self.assertTrue(np.array_equal(prefix(from_prefix,t,T),prefix(p,t,T)))
                if kind!='unclipped':
                    recovery=np.mean([radius(prefix(p,t,T),y,g).mean() for t in [1,T]])
                    self.assertAlmostEqual(value,recovery+price*(p<=T).sum(1).mean(),places=9)

    def test_silence_unseen_and_malformed(self):
        x=np.ones((7,4),dtype=int)
        g=x.copy()
        ids,lut,value=translator(x,x,g,6,[1,2,4,6])
        self.assertTrue((lut[:,1:]==7).all())
        self.assertEqual(value,0)
        with self.assertRaises(ValueError):translator(x*0,x,g,6,[6])
        with self.assertRaises(ValueError):translator(x,x,g,6,[7])
        with self.assertRaises(ValueError):translator(x,x,g,6,[3],emit=-.1)
        s=np.array([[[0,1,0],[1,1,0],[1,0,0]]])
        np.testing.assert_array_equal(arrival(s),[[2,1,4]])

    def test_sharpness(self):
        for l,h in [(1,5),(3,3),(2,4)]:
            g=np.array(list(itertools.product([l,h],[2,5],[1,1])))
            all_codes=np.asarray(list(itertools.product(range(1,6),repeat=3)))
            d=abs(all_codes[:,None,:]-g[None,:,:]).sum(-1)
            for y,dy in zip(all_codes,d):
                change=d-dy[None,:]
                largest=change.max(1)-change.min(1)
                np.testing.assert_array_equal(largest,2*radius(all_codes,y[None,:],g))

    def test_gap_strictness(self):
        g=np.array([[1],[3]])
        new=np.array([[3]])
        old=np.array([[2]])
        r,d=rank(new,g)
        self.assertEqual(d[0,0]-d[0,1],2*radius(new,old,g)[0])
        self.assertNotEqual(r[0,0],rank(old,g)[0][0,0])

    def test_price_path(self):
        rng=np.random.default_rng(83)
        for D in [2,7,17]:
            x,y,g=rng.integers(1,10,(3,57,D))
            events=[]
            for cost in (0,.125,.5,2,8):
                model=translator(x,y,g,8,[1,2,4,8],emit=cost)
                events.append((apply(x,model)<=8).sum())
            self.assertTrue((np.diff(events)<=0).all())
            self.assertEqual(events[-1],0)

    def test_dropout_only_affects_send(self):
        x=np.array([[1,2,9],[2,3,1]])
        rng=np.random.default_rng(176)
        for kind in ('loss','shared','delay','clock'):
            new=transmission(x,8,8,rng,kind,1)
            self.assertEqual(new[0,-1],9)
            if kind in ('loss','shared'):self.assertTrue((new==9).all())
        self.assertEqual(x[0,0],1)

class CandidateTest(unittest.TestCase):
    def test_calibration_rank(self):
        self.assertTrue(np.isinf(quantile(np.arange(3),.1)))
        self.assertEqual(quantile(np.arange(9),.1),8)
        for m in (3,8,12):
            scores=np.arange(m+1)
            for alpha in (.05,.1,.2,.4):
                failures=sum(v>quantile(np.delete(scores,i),alpha) for i,v in enumerate(scores))
                self.assertLessEqual(failures/(m+1),alpha)

    def test_nested_online_safety(self):
        rng=np.random.default_rng(32)
        for D in (2,3,10):
            x=rng.integers(1,9,(23,D))
            y=rng.integers(1,9,(23,D))
            g=rng.integers(1,9,(21,D))
            for k in [1,4,10,20]:
                target=legacy_ids(y,g,k)
                traces=[prefix(x,t,8) for t in (1,2,4,8)]
                for scale in (None,scale_from_anchors(traces,target,g,k)):
                    levels=calibrate(traces,target,g,k,scale)
                    for alpha,widths in levels.items():
                        state=Shortlist(target,len(g),widths,k)
                        direct=np.ones(len(x),bool)
                        for col,q in enumerate(traces):
                            d=abs(q[:,None]-g[None]).sum(2)
                            kth=np.sort(d,1)[:,k-1]
                            direct&=required_slack(d,target,k)<=widths[col]
                            state.update(d,kth)
                        n=0
                        for i in range(len(x)):
                            ids,r=live_search([q[i] for q in traces],g,k,widths)
                            n+=r
                            np.testing.assert_array_equal(ids[-1],np.flatnonzero(state.live[i]))
                            if direct[i]:self.assertTrue(set(target[i]).issubset(ids[-1]))
                            self.assertTrue(all(set(v).issubset(u) for u,v in zip(ids,ids[1:])))
                        out=state.result(alpha,"test")
                        self.assertEqual(out['simultaneous'],direct.mean())
                        self.assertEqual(n,state.reads)
                        self.assertLessEqual(out['live_read_fraction'],1)

if __name__=='__main__':unittest.main()
