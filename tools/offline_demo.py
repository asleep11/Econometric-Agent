"""Public, offline smoke test of the actual panel and IV estimators and the exported scores."""
from pathlib import Path
from statistics import mean
import argparse
import csv
import hashlib
import io
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT/'release/EconometricAgent'
DATA = ROOT/'phase4_eval'
sys.path.insert(0, str(APP))
from econ_agent import panel


def audit():
    original = json.loads((DATA/'freeze_round3.json').read_bytes())['sha256']
    changes = json.loads((DATA/'public_changes.json').read_bytes())['sha256']
    assert len(original) == 187 and set(changes) == {
        'release/EconometricAgent/econ_agent/agent/ima.py',
        'release/EconometricAgent/tests/test_expert_upgrade.py'}
    for f, expected in {**original, **changes}.items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest() == expected, f
    print(f"Integrity OK: {len(original)-len(changes)} unchanged + {len(changes)} public adaptations")
    with (DATA/'scores_ABC_100.csv').open(encoding='utf-8-sig', newline='') as f:
        all_rows = list(csv.DictReader(f))
    test = [r for r in all_rows if r['split']=='test']
    train = [r for r in all_rows if r['split']=='train']
    assert len(test) == len(train) == 50 and len(set(r['question_id'] for r in all_rows)) == 100
    assert {r['group_id'] for r in train}.isdisjoint(r['group_id'] for r in test)
    methods = [r for r in all_rows if r['question_category']=='方法论与计量推断']
    assert len(methods)==9
    for key in ['own', 'trae', 'workbuddy']:
        values = []
        for group in [all_rows,test,methods]:
            score = mean(float(x[key+'_score_fair']) for x in group)
            passed = sum(x[key+'_pass_fair']=='True' for x in group)
            values.append(f"{score:.2f} ({passed}/{len(group)})")
        print(f"{key:<10} all | test | methods: " + ' | '.join(values))


def did():
    with (APP/'examples/expert_did_demo.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    buf = io.StringIO()
    out = csv.writer(buf)
    out.writerow(panel.FIELDS)
    out.writerows((r['firm'],r['year'],r['first_year'],r['output']) for r in rows)
    for control in ('did_never','did_notyet'):
        result = panel.estimate(buf.getvalue().encode(),control,2)
        print(control, "units",result['units'],"cohorts",result['cohorts'])
        for row in result['path']:
            print("  t={:+d}  ATT={:.4f}  SE={:.4f}".format(row['event_time'],row['estimate'],row['se']))
        for warning in result['warnings']:
            print('  ',warning)


def iv():
    import numpy as np
    import pandas as pd
    from econ_agent.expert import methods
    rng = np.random.default_rng(11)
    n = 900
    u,z,e,v = rng.normal(size=(4,n))
    x = z + .6*u + .5*e
    df = pd.DataFrame(dict(group=np.arange(n)%60, y=2*x+.8*u+.5*v, x=x, z=z))
    spec = dict(endogenous='x', instruments=['z'], controls=[], outcome='y', cluster='group',
                exclusion='The simulated z is independent of u, e and v and enters y only via x.')
    result = methods.iv(df,spec)
    print("Synthetic 2SLS (true value 2):",round(result['main']['estimate'],4))
    print("First-stage F:",round(result['first_stage']['f'],3),
          "Wu-Hausman p:",format(result['wu_hausman']['p'],'.4g'))
    print("Weak-IV interval:",result['weak_iv_ci'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iv',action='store_true',help='Also run IV. Requires NumPy, pandas and SciPy.')
    args=p.parse_args()
    audit()
    did()
    if args.iv:
        iv()

