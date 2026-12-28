"""Reconcile exported records against raw runs without invoking a model."""
from pathlib import Path
from collections import Counter
import hashlib, csv, json, sys
root=Path("phase4_eval")
runs=root/'runs'
sys.path.insert(0,str(root.resolve()))
import eval_pipeline as ev

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def freeze_check():
    f=runs/'freeze_round3.json'
    if not f.exists(): f=root/'freeze_round3.json'
    hashes=read(f)['sha256']
    hashes = dict(hashes)
    changes = read(root/'public_changes.json')['sha256']
    assert set(changes).issubset(hashes)
    hashes.update(changes)
    for path,key in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==key,path
    return dict(public_overrides=len(changes),frozen=read(f)['frozen'],files=len(hashes),manifest_sha256=hashlib.sha256(f.read_bytes()).hexdigest())

def verify():
    audit=freeze_check()
    qs=read(ev.BENCHMARK_JSON)['questions']
    ids=[q['question_id'] for q in qs]
    assert len(ids)==len(set(ids))==100
    groups=[{q['group_id'] for q in qs if q['split']==s} for s in ('train','test')]
    assert not groups[0].intersection(groups[1])
    merged=read(root/'all_100_scored.json')
    with (root/'all_100_scored.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    for items in [merged,rows]:
        assert [r['question_id'] for r in items]==ids
    variants=['Baseline_Raw','Agent_Ablated','Agent_Full']
    reports=read(root/'ablation_results.json')
    assert set(reports['variants'])==set(variants)
    audit['records']={}
    data={}
    for label in ['Train_round3']+variants:
        train=label=='Train_round3'
        raw=label=='Baseline_Raw'
        dest=runs/('train_round3' if train else 'ablation_'+label)
        subset=[q for q in qs if q['split']==('train' if train else 'test')]
        assert len(subset)==50 and {q['question_id'] for q in subset}=={p.stem for p in (dest/'items').glob('*.json')}
        batch={}
        traced=0
        for q in subset:
            k=q['question_id']
            r=read(dest/'items'/(k+'.json'))
            assert r['question_id']==k and r['variant']==label and r['agent_mode']=='daily' and r['split']==q['split']
            assert r['answer'].strip() and r['brief_rationale'].strip()
            j=r['judge']
            for mode in ['','_fair']:
                scores=[j['d1_accuracy'],j['d2_methodology'],j['d3_execution_or_rigor'],j['d4_format'+mode],j['d5_interpretation']]
                assert all(type(x)==int and 0<=x<=v for x,v in zip(scores,[40,25,15,10,10]))
                assert scores[3]==j['d4_prompt_format']+(j['d4_prompt_format'] if mode else j['d4_agent_template'])
                assert sum(scores)==j['raw_total'+mode]
                ff=j['fatal_flaw_code']
                assert ff is None or ff in ev.FATAL_CAPS
                val=min(sum(scores),ev.FATAL_CAPS.get(ff,100))
                assert val==j['final_score'+mode] and j['strict_pass'+mode]==(not ff and val>=80)
            assert r['final_score']==j['final_score_fair' if raw else 'final_score']
            if not raw and r['run_status'] not in ['timeout','error']:
                trace=read(dest/'agent_runs'/r['run_id']/'agent_run.json')
                assert trace['question']==q['prompt'] and trace['answer']==r['answer'],k
                assert trace['enable_caliber_guard']==(label!='Agent_Ablated') and trace['mode']=='daily'
                assert ev.compute_code_execution_stats(trace['tool_log'],r['question_category'])==r['exec_stats']
                traced+=1
            batch[k]=r
        if not train:
            assert json.loads(json.dumps(ev.summarize_records(list(batch.values()),use_fair_d4=raw)))==reports['variants'][label]['summary_primary']
        audit['records'][label]=dict(total=len(batch),matched_trace=traced,status=Counter(r['run_status'] for r in batch.values()))
        data[label]=batch
    full=data['Train_round3']|data['Agent_Full']
    for q,item,row in zip(qs,merged,rows):
        k=q['question_id']
        ref=full[k]
        for key,val in item.items():
            expected=q[key] if key in q else ref['answer'] if key=='agent_answer' else ref['judge'][key] if key in ref['judge'] else ref[key]
            assert val==expected,(key,k)
        for key,val in row.items():
            expected=item[key]
            assert val==('N/A' if key=='code_pass_at_1' and expected is None else '' if expected is None else str(expected)),(key,k)
    audit.update(exported=len(merged),split=Counter(q['split'] for q in qs),reference_truncation=[q['question_id'] for q in qs if max(len(str(q['ref_answer_1'])),len(str(q['ref_answer_2'])))>6000],candidate_truncation=[k for k,v in full.items() if len(v['answer'])>12000])
    (runs/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    return data,audit

if __name__=='__main__':
    print(verify()[1])

