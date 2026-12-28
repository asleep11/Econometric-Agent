"""Run from the project root. Keep keys and reference data private."""
from pathlib import Path
import json,shutil
root=Path("phase4_eval")
runs=root/'runs'
kit=runs/'scoring_kit'
kit.mkdir(parents=True,exist_ok=True)
def save(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
qs=read(root/'benchmark/econometrics_benchmark_100.json')['questions']
ids=[q['question_id'] for q in qs]
assert len(set(ids))==len(ids)==100
for name in ['评分与收卷说明.md']:
    src=Path(__file__).parent/name
    shutil.copyfile(src,kit/name)
shutil.copyfile(root/'benchmark/scoring_rubric.json',kit/'scoring_rubric.json')
save(kit/'questions_only.json',[{k:q[k] for k in ('question_id','prompt')} for q in qs])
(kit/'questions_only.md').write_text('# 金融计量独立答题卷\n\n'+'\n\n'.join('## '+q['question_id']+'\n\n'+q['prompt'] for q in qs),encoding='utf8')
save(kit/'answers_template.json',[dict(harness='',model='',question_id=k,answer='',code_executed=False,
    code_calls_total=0,code_pass_at_1=False,first_code_ok=False,last_code_ok=False,code_calls_ok=0,
    latency_sec=None,cost_cny=None,log_file='') for k in ids])
print('Questions',len(qs))

