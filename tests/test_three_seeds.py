"""Regressions for a single pass over the complete training and theory grids."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import config
from figure_report import panel
import manifest
import paired
import report
import suite
import theory

STUDY=(suite.HERE/'STUDY').read_text().strip()

class ThreeSeeds(unittest.TestCase):
    def test_all_tiers_and_direct_entrypoint(self):
        self.assertEqual(config.SEEDS,(0,1,2))
        for tier in suite.TIERS:
            rows=suite.jobs(STUDY,tier)
            self.assertEqual({j.seed for j in rows},{0,1,2})
            from dataclasses import replace
            self.assertEqual(len({replace(j,seed=0) for j in rows})*3,len(rows))
            self.assertEqual(len({j.name() for j in rows}),len(rows))
        full=suite.jobs(STUDY,'confirm')
        self.assertEqual(full,suite.jobs(STUDY,'full'))
        self.assertFalse(any(j.pilot for j in full))
        opt=suite.parse(['plan'])
        self.assertEqual(opt.tier,'confirm')
        args=full[0].args(opt)
        self.assertEqual(config.settings(args).seed,0)
        with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
            config.settings(args+['--seed','3'])

    def test_saved_plans_equal_code(self):
        for name,data in manifest.render().items():
            self.assertEqual((suite.HERE/'plans'/name).read_bytes(),data)
        items=list(theory.jobs(STUDY))
        self.assertEqual({c['seed'] for c in items if 'seed' in c},{0,1,2})
        def without_seed(c):
            return theory.canonical({k:v for k,v in c.items() if k!='seed'})
        from collections import defaultdict
        groups=defaultdict(list)
        for row in items:groups[without_seed(row)].append(row.get('seed'))
        for ids in groups.values():self.assertIn(ids,([None],[0,1,2]))

    def test_finished_job_does_not_start_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=suite.parse(['run','--out',tmp])
            job=suite.jobs(STUDY,'confirm')[0]
            with patch.object(suite,'state',return_value='done'),patch.object(suite.subprocess,'Popen') as p:
                self.assertTrue(suite.launch(job,a,0,0,1))
                p.assert_not_called()
            with patch.object(theory,'status',return_value='done'),patch.object(theory,'preflight') as gpu:
                with patch('sys.argv',['theory.py','run','--out',tmp]):
                    theory.main()
                gpu.assert_not_called()

    def test_three_observations(self):
        rows={('meter','m10'):{i:np.full(4,(i+1)/100) for i in (0,1,2)}}
        r=report.contrasts_from(rows,{})[0]
        self.assertAlmostEqual(r['mean_gain'],.02)
        self.assertAlmostEqual(r['seed_sd'],.01)
        self.assertEqual(r['paired_seed_p'],.25)
        self.assertEqual(r['holm_within_study'],.25)
        rec=paired.summary([r['seed'+str(i)] for i in range(3)])
        self.assertEqual(rec['seeds'],3)
        self.assertEqual(rec['positive'],3)
        self.assertAlmostEqual(rec['loo_min'],.015)
        self.assertAlmostEqual(rec['loo_max'],.025)
        tex=panel('Method','Unit','Contrast',[('control',rec)])
        self.assertIn('0.25',tex)
        self.assertIn(r'\pm',tex)
        del rows['meter','m10'][1]
        with self.assertRaises(ValueError):report.contrasts_from(rows,{})
        with self.assertRaises(ValueError):paired.summary([0.,0.])

if __name__=='__main__':
    unittest.main()
