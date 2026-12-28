"""Audit every path-bearing candidate, leaving the original grading untouched."""
from pathlib import Path
import sys, re, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path('phase4_eval').resolve()))
import eval_pipeline as ev
def read(p):return json.loads(p.read_text(encoding='utf8'))

def main():
    cfg=ev.load_env_config()
    questions={q['question_id']:q for q in read(ev.BENCHMARK_JSON)['questions']}
    rubric=read(ev.RUBRIC_JSON)
    def check(r):
        s=re.sub(r'(?i)[a-z]:[\\/][^"\n]+','<local path>',r['answer'])
        if s==r['answer']:return None
        assert not re.search("(?i)agent_full|agent_ablated|train_round3|Antigravity|EconometricAgent",s)
        j=ev.blind_judge_response(cfg,rubric,questions[r['question_id']],s,r['exec_stats'])
        return dict(question_id=r['question_id'],variant=r['variant'],original=r['final_score'],masked=j['final_score'],
                    changed_pass=r['strict_pass']!=j['strict_pass'],cost=j['judge_cost_cny'],masked_judge=j)
    files=[f for d in ['train_round3','ablation_Agent_Full','ablation_Agent_Ablated','ablation_Baseline_Raw'] for f in sorted((ev.RUNS_DIR/d/'items').glob('*.json'))]
    assert len(files)==200
    dest=ev.RUNS_DIR/'check_blinding.json'
    if not dest.exists():
        with ThreadPoolExecutor(max_workers=4) as pool:
            audit=[x for x in pool.map(check,map(read,files)) if x]
        dest.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    for row in read(dest):print(row['variant'],row['question_id'],row['original'],row['masked'],row['changed_pass'])
if __name__=='__main__':main()

