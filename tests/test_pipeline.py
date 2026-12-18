"""Run with python -m unittest discover -s tests from project root."""
import unittest
import tempfile
from pathlib import Path
import pandas as pd
from ids import synthetic, preprocess, run

class PipelineTests(unittest.TestCase):
    def test_preprocessing_unknown_protocol(self):
        tr,te=synthetic()
        te.loc[0,"protocol_type"]="unknown_fixture"
        a,b,y,z,le=preprocess(tr,te)
        self.assertEqual(a.shape,(350,41))
        self.assertEqual(b.loc[0,"protocol_type"],-1)
        self.assertEqual(len(le.classes_),5)
    def test_end_to_end(self):
        tr,te=synthetic()
        with tempfile.TemporaryDirectory() as directory:
            result,meta=run(tr,te,directory,smoke=True)
            self.assertEqual(len(result),15)
            self.assertEqual(meta["mode"],"synthetic smoke test")
            self.assertIn("num_outbound_cmds",meta["constant_removed"])
            self.assertEqual(set(result[result.model=="Linear Regression"].metric),{"R2"})
            self.assertEqual(set(result[result.model!="Linear Regression"].metric),{"Accuracy"})
            self.assertTrue((Path(directory)/"metrics.csv").exists())
            cm=pd.read_csv(Path(directory)/"cm_RandomForest.csv",index_col=0)
            self.assertEqual(cm.to_numpy().sum(),len(te))
if __name__=="__main__":
    unittest.main()
