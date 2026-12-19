import math
import tempfile
import unittest
from proof_report import summarize,typeset

class ProofReport(unittest.TestCase):
    def row(self,study,family,name,**fields):
        return dict(study=study,family=family,id=name,**fields)
    def test_trace(self):
        r=[self.row('gallery','wiring',name,abs_error=x)
           for name,x in [('a',0.),('b',1.e-7),('b',1.e-7)]]
        rows=summarize({'gallery-wiring':r})
        d=rows[0]
        self.assertEqual((d['cases'],d['records'],d['equal_maxima']),(2,3,2))
        self.assertEqual((d['case_id'],d['csv_line']),('b',3))
        self.assertAlmostEqual(d['maximum'],1.e-7,places=11)
        with tempfile.TemporaryDirectory() as path:
            src=typeset(path,rows,'gallery').read_text(encoding='utf8')
            self.assertIn('Optimal cost error',src)
            self.assertIn('diagnostics.csv',src)
    def test_violations(self):
        for v in (math.nan,math.inf,1.):
            r=self.row('refine','packet','p',limit=100,mismatches=v,max_payload=90)
            with self.assertRaises(ValueError):
                summarize({'refine-packet':[r]})
        with self.assertRaises(ValueError):
            summarize({'gallery-capacity':[self.row('gallery','capacity','e',cap=1,peak=2,active=2,error=0)]})
    def test_controls_are_descriptive(self):
        r=self.row('meter','crossing','m',rule='pointwise',probability=.2,alpha=.05)
        record=summarize({'meter-crossing':[r]})[0]
        self.assertEqual(record['interpretation'],'descriptive')
        self.assertAlmostEqual(record['maximum'],.15)
        r['rule']='mixture'
        with self.assertRaises(ValueError):summarize({'meter-crossing':[r]})
