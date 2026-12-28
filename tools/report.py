"""Create the paired comparison and the student report after verify_results."""
from verify_results import verify, root, runs, read, ev
from collections import Counter
import json, math, csv

def pct(n,d):
    return f'{100*n/d:.1f}%' if d else '—'

def metrics(s, name):
    n=s['n']
    dims=' / '.join(f"{s['d'+str(i)+'_mean']:.2f}" for i in range(1,6))
    code=s['empirical_code_n']
    first=f"{s['empirical_code_pass_at_1']}/{code}" if code else '—'
    all_ok=f"{s['empirical_no_code_errors']}/{code}" if code else '—'
    return f"|{name}|{s['strict_pass_count']}/{n} ({s['strict_pass_rate_pct']:g}%)|{s['mean_score']:.2f}|{dims}|{first}|{all_ok}|{s['fatal_flaw_rate_pct']:g}%|{s['template_compliance_rate_pct']:g}%|{s['avg_latency_sec']:.1f}|{s['avg_cost_cny']:.4f}|"

def table(pairs):
    return '\n'.join(['|样本或版本|严格通过|均分|D1 / D2 / D3 / D4 / D5|首末成功|全程无错|红线|模板合规|秒/题|元/题|',
                     '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']+[metrics(s,k) for k,s in pairs])

def summarize(batch):
    return ev.summarize_records(list(batch.values()))

def compare(base,full):
    def pick(x,y):
        return [k for k in full if base[k]['strict_pass']==x and full[k]['strict_pass']==y]
    up=pick(False,True)
    down=pick(True,False)
    n=len(up)+len(down)
    p=min(1.0,2*sum(math.comb(n,k) for k in range(min(len(up),len(down))+1))/2**n)
    return dict(gained=up,lost=down,both_pass=pick(True,True),both_fail=pick(False,False),mcnemar_exact_p=round(p,6))

def radar(groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names={x.name for x in font_manager.fontManager.ttflist}
    plt.rcParams['font.family']=next((font for font in ('Microsoft YaHei','SimHei','Noto Sans CJK SC') if font in names),'DejaVu Sans')
    fig=plt.figure(figsize=(8.8,5),facecolor='white')
    ax=fig.add_axes([.105,.14,.48,.69],projection='polar')
    angles=[i*2*math.pi/5 for i in range(6)]
    ax.set_theta_offset(math.pi/2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0,100)
    ax.set_rlabel_position(46)
    ax.set_yticks([20,40,60,80,100],['20','40','60','80',''],color='#728296',size=8)
    ax.set_xticks(angles[:-1],['D1  结论','D2  方法','D3  执行','D4  格式','D5  解释'],size=10,color='#142b47')
    ax.tick_params(axis='x',pad=11)
    ax.grid(color='#d9e1ec')
    ax.spines['polar'].set_color('#d9e1ec')
    for (name,s),(c,ls) in zip(groups,[('#8794a8',':'),('#be6517','--'),('#007875','-')]):
        vals=[s[f'd{i}_mean']*100/m for i,m in enumerate([40,25,15,10,10],1)]
        ax.plot(angles,vals+vals[:1],lw=2,color=c,ls=ls,marker='o',markersize=4,label=name)
        ax.fill(angles,vals+vals[:1],alpha=.04,color=c)
    fig.text(.05,.921,'测试集五维得分率',fontsize=17,weight='bold',color='#142b47')
    ax.legend(loc='center left',bbox_to_anchor=(1.35,.6),frameon=False,fontsize=11)
    fig.text(.68,.32,'50 题  /  同一模型\n各维均分除以该维满分\n百分制，越靠外得分越高',fontsize=10,linespacing=1.7,color='#526178')
    fig.text(.05,.038,'纯模型的格式分只看题干，两组 Agent 同时检查日常模板。',fontsize=9,color='#526178')
    fig.savefig(runs/'radar.png',dpi=170)
    plt.close(fig)

def main():
    data,audit=verify()
    train,raw,off,full=data.values()
    all_rows=train|full
    pack=read(root/'ablation_results.json')
    v=pack['variants']
    spot=read(runs/'spot_expert/format_check.json')
    totals={'全量':summarize(all_rows),'训练':summarize(train),'测试':summarize(full)}
    pack['agent_summary']=totals
    pack['verification']=audit
    pack['expert_spot']=spot
    paired={k:compare(data[k],full) for k in ('Baseline_Raw','Agent_Ablated')}
    pack['paired']=paired
    vs=['纯模型','关闭检查','完整版']
    main_sets=[(name,g['summary_primary']) for name,g in zip(vs,v.values())]
    assert list(v)==['Baseline_Raw','Agent_Ablated','Agent_Full']
    fair=[(name,g['summary_fair_d4']['overall']) for name,g in zip(vs,v.values())]
    overall=[(name,s['overall']) for name,s in main_sets]
    radar(overall)
    with (runs/'paired_50.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','category','raw','ablated','full','delta_full_ablated','raw_pass','ablated_pass','full_pass','full_status'])
        for k in full:
            w.writerow([k,full[k]['question_category'],*[g[k]['final_score'] for g in (raw,off,full)],full[k]['final_score']-off[k]['final_score'],*[g[k]['strict_pass'] for g in (raw,off,full)],full[k]['run_status']])
    pack['review_ids']={label:[k for k,r in all_rows.items() if fn(r)] for label,fn in [
        ('suspect_ref',lambda r:r['suspect_ref']),('fatal',lambda r:r['fatal_flaw_code']),
        ('unverified',lambda r:r['run_status']=='unverified'),('timeout_or_error',lambda r:r['run_status'] in ('timeout','error'))]}
    masked=read(runs/'check_blinding.json')
    pack['path_check']=[{k:v for k,v in r.items() if k!='masked_judge'} for r in masked]
    pack['step4_estimated_cny']=round(sum(s['total_cost_cny']+s['judge_cost_cny'] for _,s in overall)+sum(r['cost_cny']+r['judge_cost_cny'] for r in spot)+sum(r['cost'] for r in masked),4)
    (root/'ablation_results.json').write_text(json.dumps(pack,ensure_ascii=False,indent=2),encoding='utf8')
    u=totals['全量']['overall']
    a,b,c=[s for _,s in overall]
    p=paired['Agent_Ablated']
    out=['# 金融计量 Agent 第四步评测',
        f"定稿版在独立测试集上通过 {c['strict_pass_count']}/50，均分 {c['mean_score']:.2f}。相对关闭口径检查，严格通过率变化 {c['strict_pass_rate_pct']-b['strict_pass_rate_pct']:+.1f} 个百分点，均分变化 {c['mean_score']-b['mean_score']:+.2f}。全量通过 {u['strict_pass_count']}/100，均分 {u['mean_score']:.2f}。训练题参与过三轮调试，泛化表现仅看测试集。",
        '## 评测设计',
        '训练集来自 train_round3，测试集来自 ablation_Agent_Full。按组分割，题号互斥。三组使用相同测试题和 deepseek-chat 请求名。纯模型直接作答，未接工具。另两组调用日常模式，数据离线，最多 16 步、270 秒、4000 个回答令牌。关闭检查组禁用 enable_caliber_guard，保留本地计算、工作区和基础核验。比较只衡量该开关及其关联行为。每题每组一次，未择优。',
        '裁判看题干、参考、执行摘要和匿名回答。温度 0，输出 JSON。D1 至 D5 分别衡量核心结论、方法、执行或推导、结构和解释，满分为 40、25、15、10、10。编数、严重前视或单位错误、概念硬伤分别封顶 20、45、50。封顶后至少 80 分且没有红线才通过。五维列为封顶前均分。',
        '表中代码分母仅含实证与内置计算。Code Pass@1 沿用原定义，首次和末次成功即记 1。全程无错还要求中间没有失败。二者都不保证样本或结论正确。模板由首段、要点、口径与题干格式共同判断。时间和费用列只计作答，费用按脚本单价估算。',
        '## 定稿版 100 题',
        table([(k,s['overall']) for k,s in totals.items()])]
    for key,heading in [('by_tier','分梯队'),('by_category','分题型')]:
        out+=['### '+heading,table([(k+' · '+name,s) for k,g in totals.items() for name,s in g[key].items()])]
    out+=['## 测试集消融','纯模型 D4 只看题干格式，按 5 分项折算至 10 分。两组 Agent 的 D4 同时考查题干格式和日常模板。',table(overall),'![测试集五维得分率](runs/radar.png)']
    for cat in totals['测试']['by_category']:
        out+=['### '+cat,table([(name,s['by_category'][cat]) for name,s in main_sets])]
    out+=['### 统一按题干格式计分',table(fair),'### 逐题变化']
    for label,name in zip(paired,vs):
        m=paired[label]
        out+=[f"与{name}相比，完整版新增通过 {len(m['gained'])} 题，失去通过 {len(m['lost'])} 题，均通过 {len(m['both_pass'])} 题，均未过 {len(m['both_fail'])} 题。新增为 { '、'.join(m['gained']) or '无'}。退步为 {'、'.join(m['lost']) or '无'}。"]
    out+=[f"开关对比的双侧精确 McNemar 检验 p = {p['mcnemar_exact_p']:.4f}。同组问题可能相关，单次生成存在随机性，检验仅作描述性参考。"]
    out+=['### 题目对照', (runs/'case_notes.md').read_text(encoding='utf8').strip()]
    out+=['## 专家模式抽查','选取跨市场检验、滚动回归、双重排序、非对称波动和外部工具识别五类题。专家模式另设 6000 个回答令牌。按原程序识别摘要和一至七节，另查末行结论等级。列出的评分仍使用原日常裁判，结构判断另列。要求输出 JSON 的题可能与论文结构有冲突。抽查不参与主榜。','|题号|日常分|专家分|八节缺项（0 为摘要）|末行等级|待核验标记数|状态|\n|---|---:|---:|---|---|---:|---|\n'+'\n'.join(f"|{r['question_id']}|{full[r['question_id']]['final_score']}|{r['score']}|{r['missing'] or '无'}|{r['grade_last'] or '未识别'}|{r['pending_tags']}|{r['status']}|" for r in spot)]
    out+=[f"按程序识别，{sum(not r['missing'] for r in spot)}/5 份具备八个结构位置，{sum(bool(r['grade_last']) for r in spot)}/5 份的末行具有结论等级。结构齐全不能证明标题语义、引用和统计量均已核实。"]
    out+=['## 复核与边界']
    internal=sum(r['strict_pass'] and r['run_status']=='unverified' for r in all_rows.values())
    out+=[f"全量中有 {internal} 题在内部核验未完成时仍获裁判通过。自动通过不保证已核实每个数字。"]
    out+=['裁判输入统一使用 Candidate Response，部分异常堆栈残留了路径或组名。对所有受影响的原文遮蔽路径后单独复评，未重跑作答，主表仍保留首次评分。','|答卷|首次|遮蔽后|通过判定改变|\n|---|---:|---:|---|\n'+'\n'.join(f"|{r['variant']} · {r['question_id']}|{r['original']}|{r['masked']}|{'是' if r['changed_pass'] else '否'}|" for r in masked)]
    offsets={label:sum(r["masked"]-r["original"] for r in masked if r["variant"]==label) for label in data}
    out+=[f"若仅用遮蔽后的复评分数代入，完整版测试均分为 {c['mean_score']+offsets['Agent_Full']/50:.2f}，关闭检查组为 {b['mean_score']+offsets['Agent_Ablated']/50:.2f}。这次复评仅用来检查泄露影响，重复打分本身也可能造成波动。"]
    for name,s in overall:
        out+=[f"{name}测试集中，编数红线 {s['fatal_flaw_breakdown'].get('HALLUCINATED_NUMBERS',0)} 题，疑似参考问题 {s['suspect_ref_count']} 题，内部未完全核验 {s['unverified']} 题。"]
    for label,name in zip(pack['review_ids'],['疑似参考问题','触发红线','内部未完全核验','超时或异常']):
        vals=pack['review_ids'][label]
        out+=[f"全量{name}共 {len(vals)} 题，{'、'.join(vals) or '无'}。"]
    out+=[f"100 条导出记录均逐项核对。超时保留失败说明和原分。裁判每份参考最多读 6000 字符，每份候选回答最多读 12000 字符。参考截断涉及 {'、'.join(audit['reference_truncation']) or '无'}，候选答卷截断 {len(audit['candidate_truncation'])} 份。完整文本以本地 JSON 为准。",
          f"本轮三组测试、专家抽查和路径遮蔽复评费用合计估算 {pack['step4_estimated_cny']:.4f} 元，实际以账单为准。训练集沿用前次记录，未重复计费。",
          '作答与裁判来自同一服务，匿名无法消除风格偏好和共同错误。执行摘要无法证明每个数字都来自正确脚本。红线和参考争议保留裁判原判。外部两套工具的答卷与评分尚未纳入。']
    (root/'ablation_summary.md').write_text('\n\n'.join(out)+'\n',encoding='utf8')
    print(out[1])

if __name__=='__main__':main()

