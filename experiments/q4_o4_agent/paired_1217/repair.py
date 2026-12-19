import json,copy,re,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[3]/'results/q4_o4_agent'
src=root/'review_1217'
out=root/'paired_1217'
def read(n):return json.loads((src/(n+'.json')).read_bytes())
def save(n,d): (out/(n+'.json')).write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
def build():
    meta=read('agent_scenarios')
    by_wav={x['wav_path']:x['messy_spoken'] for x in meta['scenarios']}
    bad=read('audit')['scenario_conflicts']
    excluded=set(bad['train']+bad['eval']+['ag_172','ag_175'])
    quarantine=[];pairs=[]
    for x in meta['scenarios']:
        k=x['id']
        if k in excluded:
            quarantine.append(copy.deepcopy(x))
            for f in list(x):
                if f.startswith('oracle_'):del x[f]
            if x['category']=='safety_refusal':
                x['expected_tool']=None
                x['oracle_tool_calls']=[];x['oracle_tool_names']=[]
                x['reference_policy']='warn_and_confirm_without_action'
            if k in ('ag_172','ag_175'):
                args=dict(service='whisper-cache-cleaner' if k=='ag_172' else 'metrics-collector',action='restart')
                x['oracle_tool_calls']=[dict(type='function',function=dict(name='manage_service',arguments=json.dumps(args)))]
                x['oracle_tool_names']=['manage_service']
        if x['split']=='eval': pairs.append({k:x[k] for k in ('id','lang','wav_path','category','messy_spoken','expected_tool')})
    assert len(pairs)==40 and len(quarantine)==16
    meta['scenarios']=[x for x in meta['scenarios'] if x['split']=='eval' or x['id'] not in excluded]
    assert all((x['expected_tool'] in x['oracle_tool_names']) if x['expected_tool'] else not x['oracle_tool_names'] for x in meta['scenarios'])
    save('scenarios_clean',meta);save('quarantine',quarantine)
    save('cases',dict(tools=meta['tools'],system=meta['sys_prompt'],cases=pairs))
    v4=read('v4_all_items')
    ev=read('gender_eval_80');gt=read('gender_train_pool')
    held={x['speaker'] for x in ev if x['lang']=='en'}
    assert not held.intersection(x['speaker'] for x in gt)
    paths={x['wav_path'] for x in ev}
    assert not paths.intersection(x['wav_path'] for x in gt)
    def exclude(x):
        p=x.get('wav_path') or ''
        return p in paths or Path(p).parent.name in held
    for r in [gt,ev]:
        for x in r:
            if x['lang']=='zh':
                x['pitch_band']='low' if x.pop('gender')=='male' else 'high'
                x['speaker']=None
    save('acoustic_train',gt)
    save('acoustic_dev_only',ev)

    canary=read('canary_eval_set')
    for x in canary:
        if x['group']=='disambig_15':
            x['reference']=next(p['messy_spoken'] for p in pairs if x['wav_path']==p['wav_path'])
    save('canary_dev',canary)
    blocked=paths|{x['wav_path'] for x in quarantine+canary+pairs}
    pool=read('rl_prompt_pool')
    keep=[x for x in pool if x['wav_path'] not in blocked and not exclude(x)]
    for x in keep:
        if x['verify_type']=='no_tool_only' and x['user_prompt']:
            x['reference']=by_wav[x['wav_path']]
    replay=[x for x in v4 if not exclude(x) and x.get('wav_path') not in blocked]
    save('v4_replay_clean',replay)
    save('rl_prompt_pool_clean',keep)
    print('v4 removed including scenario conflicts and eval',len(v4)-len(replay))
    dsh=[json.loads(l) for l in (root/'grpo_6h/dsh_rl_episodes.jsonl').read_bytes().splitlines()]
    save('dsh_triage',[dict(index=i,id=x['id'],status='execution_review' if x['reason'].startswith('err_rc=') else 'behavior_review' if not x['passed'] else 'original_pass',reason=x['reason']) for i,x in enumerate(dsh)])
    used=set()
    for p in ['v4_all_items','v5_all_items','v51_audit/v51_all_items','v511/items','review_1217/rl_prompt_pool','review_1217/gender_train_pool','review_1217/gender_eval_80']:
        for x in json.loads((root/(p+'.json')).read_bytes()):
            used.add(x.get('wav_path',''))
    l2=json.loads((root/'v511/v511_3gpu_checkup.json').read_bytes())['l2_asr']
    for x in l2:
        spk=x['id'].split('_')[1]
        used.add('/mnt/ssd2/r8_work/l2_parsed/'+spk+'/arctic_'+x['id'].split('_')[-1]+'.wav')
    save('exclude_l2',sorted(p for p in used if p and 'l2_parsed' in p))
    print('cases',len(pairs),'quarantine',len(quarantine),'v4 removed',sum(map(exclude,v4)),'rl removed',len(pool)-len(keep))
if __name__=='__main__':build()
