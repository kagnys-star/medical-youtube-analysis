"""Synthetic input validates implementation paths, not research performance."""
from pathlib import Path
import csv
import hashlib
import json
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

def load_functions():
    scope = {'Path': Path, 'json': json}
    notebook = json.loads((ROOT/'medical_youtube_analysis.ipynb').read_text())
    for cell in notebook['cells']:
        text = ''.join(cell['source'])
        if cell['cell_type']=='code' and text.startswith(('def run_representative(', 'def predict_new_comments(')):
            exec(compile(text,'notebook-function','exec'),scope)
    return scope

class PipelineTest(unittest.TestCase):
    def test_group_split_cleanup_metrics_and_saved_model(self):
        functions = load_functions()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'data/historical_other/BERT/KoBERT'
            data.mkdir(parents=True)
            phrases = {-1:'슬프고 괴로운 이야기',0:'영상의 설명을 듣습니다',1:'감사하고 좋은 설명'}
            for topic in range(8):
                rows = [dict(comment=f'{phrases[i%3-1]} 예시 {topic} 번호 {i}',videoId=f'v{topic}-{i}',fin_score=i%3-1) for i in range(90)]
                rows.extend([rows[0].copy(),dict(comment='상충하는 라벨 예시',videoId=f'c{topic}',fin_score=-1),dict(comment='상충하는 라벨 예시',videoId=f'd{topic}',fin_score=1),dict(comment='여러 영상의 반복 예시',videoId=f'e{topic}',fin_score=0)])
                with (data/f'final_topic{topic}.csv').open('w',newline='') as f:
                    writer = csv.DictWriter(f,fieldnames=['comment','videoId','fin_score'])
                    writer.writeheader();writer.writerows(rows)
            run, metrics = functions['run_representative'](root,feature_limit=1000)
            counts = run['counts']
            self.assertGreater(counts['conflicting_label_rows'],0)
            self.assertGreater(counts['cross_video_repeated_rows'],0)
            self.assertGreater(counts['same_comment_duplicate_rows'],0)
            self.assertEqual(counts['shared_video_groups'],0)
            for metric in metrics:
                self.assertGreaterEqual(metric['macro_f1'],0)
                self.assertLessEqual(metric['macro_f1'],1)
            model = root/run['model_path']
            self.assertEqual(hashlib.sha256(model.read_bytes()).hexdigest(),run['model_sha256'])
            prediction = functions['predict_new_comments'](root,['감사하고 좋은 설명'])
            self.assertEqual(len(prediction),1)
            self.assertIn('사전 라벨',prediction[0]['predicted_weak_label'])
            self.assertIn('NOT human ground truth',run['label_definition'])
            with (root/'results/representative/분할_목록.csv').open() as f:
                rows = list(csv.DictReader(f))
            groups = {s:{r['videoId'] for r in rows if r['split']==s} for s in ['train','validation','test']}
            self.assertFalse(groups['train'] & groups['test'])
            self.assertFalse(groups['train'] & groups['validation'])
            self.assertFalse(groups['test'] & groups['validation'])
            self.assertNotIn('comment',rows[0])
            with self.assertRaises(ValueError):
                functions['predict_new_comments'](root,[''])

if __name__=='__main__':
    unittest.main()
