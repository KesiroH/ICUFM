"""Synthetic regression for current release scope, model invariants, and pretraining input binding."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

class TestCurrentOnlyPackage(unittest.TestCase):
    def test_only_current_tasks_are_exposed(self):
        expected = {'mimiciii_mortality','mimiciv_mortality','eicu_mortality',
                    'renmin_mortality_time','renmin_crrt_time','renmin_delayed_weaning_time'}
        for entry in ('main_finetune_renmin.py','main_classicml_renmin.py'):
            result = subprocess.run([sys.executable,'-B',str(ROOT/entry),'--help'],
                                    cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            for task in expected:self.assertIn(task,result.stdout)
            for task in ('plasma_exchange','cardiology','readmission','--no_time','--no_global','stats7'):
                self.assertNotIn(task,result.stdout)
        for name in ('scripts/v2.6','scripts/release_v3','scripts/v3_preview',
                     'models/ehrfm_perstep.py','data/MIMIC-III','data/MIMIC-IV'):
            self.assertFalse((ROOT/name).exists(),name)

    def test_compact_cache_uses_only_explicit_patient_partitions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            import pickle
            data={'name':['a','b','c'],'x':[[[(0.,'lab',1.,'u')]*5],
                   [[(0.,'lab',2.,'u')]*5],[[(0.,'lab',3.,'u')]*5]],
                  'y':[[(72,0)],[(72,1)],[(72,0)]]}
            path=root/'data.pkl'
            path.write_bytes(pickle.dumps(data))
            parts={'schema_version':1,'database':'mimiciii','seed':67736,'n_patients':3,
                   'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                   'subject_order_sha256':hashlib.sha256('a\nb\nc'.encode()).hexdigest(),
                   'partitions':{'train':[0],'validation':[1],'test':[2]}}
            partition=root/'partitions.pkl';partition.write_bytes(pickle.dumps(parts))
            output=root/'cache.pth'
            result=subprocess.run([sys.executable,'-B',str(ROOT/'ehrfm_pretrain/build_split_cache_v30.py'),
                '--database','mimiciii','--data-path',str(path),'--patient-partitions',str(partition),
                '--window','336','--max-len','1024','--output',str(output)],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            metadata=json.loads(output.with_suffix('.json').read_text())
            self.assertEqual(metadata['seed'],67736)
            self.assertEqual([metadata['splits'][role]['patients'] for role in ('train','validation','test')],[1,1,1])
            self.assertEqual(metadata['cache_sha256'],hashlib.sha256(output.read_bytes()).hexdigest())
            saved=torch.load(output,map_location='cpu',weights_only=False)
            self.assertEqual([len(x['data']) for x in saved],[1,1,1])

    def test_grouped_and_matched_masks_keep_numeric_and_categorical_counts(self):
        from ehrfm_pretrain.dataset.dataloader import select_grouped_targets, select_matched_eventwise_targets, MASK_STRATEGIES
        times=np.asarray([0,0,0,1,1,2,2,2])
        categorical=np.asarray([False,True,False,True,False,True,False,True])
        for seed in range(10):
            grouped=select_grouped_targets(times,categorical,.25,np.random.default_rng(seed))
            eventwise=select_matched_eventwise_targets(times,categorical,.25,np.random.default_rng(seed))
            self.assertEqual([int(x.sum()) for x in grouped],[int(x.sum()) for x in eventwise])
        self.assertEqual(MASK_STRATEGIES,frozenset({'grouped','eventwise_matched'}))

if __name__=='__main__':unittest.main()

