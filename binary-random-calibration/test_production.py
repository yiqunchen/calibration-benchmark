"""Check durable checkpoint storage, corruption detection, and safe cleanup."""
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import numpy as np
import pandas as pd
import run_production as production

HERE=Path(__file__).resolve().parent


class ProductionChecks(unittest.TestCase):
    def setUp(self):
        self.payload=json.loads((HERE/'tests/checkpoint_fixture.json').read_text())

    def test_checkpoint_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder);db=production.connect(output)
            production.commit(db,self.payload)
            sid,encoded,sha=db.execute('SELECT * FROM datasets').fetchone()
            self.assertEqual(production.digest(encoded.encode()),sha)
            self.assertEqual(json.loads(encoded),production.pilot.clean(self.payload))
            with self.assertRaises(sqlite3.IntegrityError):production.commit(db,self.payload)
            production.export(db,output)
            self.assertEqual(len(pd.read_csv(output/'replicate_results.csv')),18)
            with db:db.execute('UPDATE datasets SET sha256=?',('corrupt',))
            with self.assertRaisesRegex(AssertionError,'checksum'):production.export(db,output)
            db.close()

    def test_cleanup_retains_flagged_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder);payload=copy.deepcopy(self.payload)
            attempt=output/'attempts'/payload['count']['sample_id']/('a'*32)
            payload['attempt_dir']=str(attempt)
            for d in payload['diagnostics']:
                method=attempt/'stan_draws'/payload['count']['sample_id']/d['method']
                method.mkdir(parents=True);(method/'draws.csv').write_text('test')
                d['raw_draws_retained']=d['method']=='E5'
            production.cleanup(payload,output)
            base=attempt/'stan_draws'/payload['count']['sample_id']
            self.assertFalse((base/'E4').exists())
            self.assertTrue((base/'E5/draws.csv').exists())

    def test_reopening_preserves_committed_results(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder);db=production.connect(output)
            production.commit(db,self.payload);db.close()
            db=production.connect(output)
            sid,encoded,sha=db.execute('SELECT * FROM datasets').fetchone()
            self.assertEqual(production.digest(encoded.encode()),sha)
            self.assertEqual(json.loads(encoded)['count']['sample_id'],sid)
            production.export(db,output);db.close()
            self.assertEqual(len(pd.read_csv(output/'replicate_results.csv')),18)


if __name__=='__main__':unittest.main()
