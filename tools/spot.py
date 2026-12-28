"""Run five preselected cases with frozen instructions. Invoke at the project root."""
from pathlib import Path
import sys, json, re
sys.path.insert(0, str(Path.cwd() / "phase4_eval"))
import eval_pipeline as ev
from econ_agent.agent.research_agent import missing_sections

def run():
    ids = ['G13_Q5', 'G16_Q4', 'G22_Q3', 'G23_Q1', 'G25_Q5']
    qs = {q['question_id']:q for q in json.loads(ev.BENCHMARK_JSON.read_text(encoding='utf8'))['questions'] if q['split']=='test'}
    rubric = json.loads(ev.RUBRIC_JSON.read_text(encoding='utf8'))
    dest = ev.RUNS_DIR / 'spot_expert'
    rows = ev.evaluate_batch([qs[k] for k in ids], ev.load_env_config(), rubric, dest,
                             variant='Spot_Expert', agent_mode='expert', workers=5)
    assert len(rows)==len(ids)
    details = []
    for r in rows:
        s = r['answer'].strip()
        last = s.splitlines()[-1].replace('*','') if s else ''
        m = re.match(r'^\s*结论等级\s*[:：]\s*([ABCD])',last)
        details.append({'question_id':r['question_id'],'status':r['run_status'],
                        'missing':missing_sections(s),'grade_last':m.group(1) if m else None,
                        'pending_tags':s.count('待核验'),'score':r['final_score'],
                        'latency_sec':r['latency_sec'],'cost_cny':r['cost_cny'],
                        'judge_cost_cny':r['judge']['judge_cost_cny']})
    (dest/'format_check.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf8')
    print(details)

if __name__=='__main__':
    run()

