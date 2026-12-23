import unittest
from classifier import load_data,split,fit_selected,classify,LABELS
class TestClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train,cls.test=split(load_data())
        cls.model,_,_=fit_selected(cls.train)
    def test_groups(self):
        self.assertTrue(set(self.train.scenario_id).isdisjoint(self.test.scenario_id))
        self.assertEqual(len(self.test),45)
        self.assertEqual(len(self.train),180)
    def test_shape(self):
        result=classify(self.model,"The courier never arrived in Pune.")
        self.assertIn(result["predicted_category"],LABELS)
        self.assertTrue(0<=result["model_score"]<=1)
    def test_short_input(self):
        with self.assertRaises(ValueError):classify(self.model," ")
    def test_unknown_review(self):
        self.assertEqual(classify(self.model,"☃☃☃")["suggested_queue"],"Manual review")
if __name__=="__main__":unittest.main()
