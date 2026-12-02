#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""无需模型或网络：验证D配置、验收拒绝坏日志、报告不覆盖及差异披露。"""
import copy
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_d_final as runner
from src.metrics import build_summary
from src.run_eval import load_config, load_pool, load_subset
from src.prompts import build_prompt


class FinalRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cfgs = [load_config(str(ROOT / p), {}) for p in runner.CONFIGS]
        self.items, _ = load_subset(ROOT / self.cfgs[0]['subset'], None)
        self.pool = load_pool(ROOT / self.cfgs[0]['fewshot_pool'])
        self.patcher = patch.object(runner, 'ROOT', self.root)
        self.patcher.start()
        for cfg in self.cfgs:
            folder = self.root / 'logs' / cfg['exp_id']
            folder.mkdir(parents=True)
            rows = []
            for i, item in enumerate(self.items):
                user = build_prompt(item, 'fewshot', runner.shots_for(self.pool, item['subject'], 2))
                rows.append({
                    'subject': item['subject'], 'qid': item['qid'], 'gold': item['answer'],
                    'prompt': '<|im_start|>system\nsystem<|im_end|>\n<|im_start|>user\n' + user + '<|im_end|>\n<|im_start|>assistant\n',
                    'raw_output': 'A', 'extracted': 'A', 'rule': 'standalone_letter',
                    'correct': item['answer'] == 'A', 'format_valid': True, 'truncated': False,
                    'elapsed_s': 0.1, 'n_calls': 1, 'output_tokens': 1,
                    'git_commit': 'abcdef1', 'batch_index': i // cfg['batch_size'] + 1,
                    'batch_size': cfg['batch_size'],
                    'generations': [{'text_for_parsing': 'A', 'generated_token_ids': [1, 151645],
                                     'output_tokens': 1, 'truncated': False, 'extracted': 'A',
                                     'rule': 'standalone_letter'}],
                })
            meta = {k: cfg[k] for k in ('exp_id','model','model_revision','template','fewshot_k','batch_size','max_new_tokens','seed','do_sample')}
            meta.update(generations_per_question=1, model_resolved_revision=runner.REVISION,
                        env={'device': 'cpu', 'dtype': 'float32'}, generation_eos_token_id=[151645,151643],
                        subset_md5=runner.MD5S['data/ceval_subset_200.json'], git_commit='abcdef1')
            (folder/'summary.json').write_text(json.dumps(build_summary(rows,meta)),encoding='utf-8')
            (folder/(cfg['exp_id']+'.jsonl')).write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')

    def tearDown(self):
        self.patcher.stop()
        self.temp.cleanup()

    def verify(self):
        with redirect_stdout(StringIO()):
            return runner.verify(self.cfgs,self.items,self.pool)

    def test_strategy_only_configuration(self):
        differences={k for k in self.cfgs[0] if self.cfgs[0][k]!=self.cfgs[1][k]}
        self.assertEqual(differences, {'exp_id','batch_size','_config_path'})

    def test_valid_results_and_no_report_overwrite(self):
        results, counts, speedup = self.verify()
        self.assertEqual(counts, dict(same_raw_output=200,same_extracted=200,same_score=200))
        self.assertEqual(speedup,1)
        (self.root/'docs').mkdir()
        with redirect_stdout(StringIO()):
            runner.report(results,counts,speedup)
        with self.assertRaises(ValueError):
            runner.report(results,counts,speedup)

    def test_bad_summary_rejected(self):
        path=self.root/'logs'/self.cfgs[0]['exp_id']/'summary.json'
        s=json.loads(path.read_text(encoding='utf-8')); s['correct']+=1
        path.write_text(json.dumps(s),encoding='utf-8')
        with self.assertRaises(ValueError):
            self.verify()

    def test_different_commit_rejected(self):
        exp=self.cfgs[0]['exp_id']; folder=self.root/'logs'/exp
        s=json.loads((folder/'summary.json').read_text(encoding='utf-8')); s['git_commit']='bbbbbbb'
        (folder/'summary.json').write_text(json.dumps(s),encoding='utf-8')
        rows=[json.loads(line) for line in (folder/(exp+'.jsonl')).read_text(encoding='utf-8').splitlines()]
        for row in rows: row['git_commit']='bbbbbbb'
        (folder/(exp+'.jsonl')).write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
        with self.assertRaises(ValueError):
            self.verify()

    def test_real_output_difference_reported_not_rejected(self):
        exp=self.cfgs[0]['exp_id']; folder=self.root/'logs'/exp
        path=folder/(exp+'.jsonl')
        rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        rows[0].update(raw_output='B',extracted='B',correct=rows[0]['gold']=='B')
        rows[0]['generations'][0].update(text_for_parsing='B',extracted='B',generated_token_ids=[2,151645])
        s=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        s.update(build_summary(rows))
        path.write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
        (folder/'summary.json').write_text(json.dumps(s),encoding='utf-8')
        _, counts, _ = self.verify()
        self.assertEqual(counts['same_raw_output'],199)
        self.assertEqual(counts['same_extracted'],199)


if __name__ == '__main__':
    unittest.main()
