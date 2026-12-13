"""Offline tests: no accelerator operations or real gateway requests."""
import ast
import json
import os
from pathlib import Path
import subprocess
import unittest

ROOT=Path(__file__).resolve().parents[1]
class GatewayTests(unittest.TestCase):
 def test_duration(self):
  tree=ast.parse((ROOT/'gateway/gateway.py').read_text())
  nodes=[n for n in tree.body if isinstance(n,(ast.Assign,ast.If,ast.FunctionDef)) and (isinstance(n,ast.FunctionDef) and n.name=='validate_creation' or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'MAX_DURATION_SECONDS','MIN_DURATION_SECONDS','REFUSED_TASKS'} for t in n.targets))]
  class Rejected(Exception):
   def __init__(self,*args):pass
  scope={'os':os,'json':json,'FastAPI':object,'HTTPException':Rejected}
  exec(compile(ast.Module(body=nodes,type_ignores=[]),'<validation>','exec'),scope)
  self.assertEqual(scope['MAX_DURATION_SECONDS'],10)
  for d in [4,10]:scope['validate_creation'](json.dumps({'target':{'duration_seconds':d}}).encode(),None)
  for d in [3.99,10.01,15,'nan','inf']:
   with self.assertRaises(Rejected):scope['validate_creation'](json.dumps({'target':{'duration_seconds':d}}).encode(),None)
class HBMTests(unittest.TestCase):
 def run_parser(self,s):return subprocess.run(['awk','-F|','-f',str(ROOT/'launch/hbm-busy.awk')],input=s,text=True,capture_output=True)
 def test_thresholds_and_pci(self):
  for used,busy in [(0,0),(1,0),(512,0),(513,1)]:
   r=self.run_parser(f'| 0 | 0000:C2:00.0 | 9876 / 15567 | {used} / 32768 |\n')
   self.assertEqual((r.returncode,r.stdout.strip()),(0,str(busy)))
 def test_multiple_cards(self):
  r=self.run_parser('| 0000:82:00.0 | 0 / 32768 |\n| 0000:02:00.0 | 1200 / 32768 |\n')
  self.assertEqual(r.stdout.strip(),'1')
 def test_unknown_fails_closed(self):self.assertEqual(self.run_parser('| PCI 1234 | 0 / 15567 |').returncode,2)
if __name__=='__main__':unittest.main()