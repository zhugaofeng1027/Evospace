import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_selection_decision_status import execution_state
class Tests(unittest.TestCase):
 def sample(self):return {'repeat_executed':False,'safety_state':'REPEAT_ONCE','gain_corrected':{'lower':-.001},'zero_exposure_requirement_pass':True}
 def test_skip_failed_gain(self):self.assertEqual(execution_state(self.sample()),'SKIPPED_GAIN_GATE_FAILED')
 def test_missing_required_repeat_is_detected(self):
  d=self.sample();d['gain_corrected']['lower']=.001;self.assertEqual(execution_state(d),'INCONSISTENT_REQUIRED_REPEAT_NOT_EXECUTED')
 def test_actual_repeat(self):
  d=self.sample();d['repeat_executed']=True;self.assertEqual(execution_state(d),'REPEAT_EXECUTED')
if __name__=='__main__':unittest.main()
