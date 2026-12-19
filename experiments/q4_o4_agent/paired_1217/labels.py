"""Check top-level tool argument labels. Only coerce unambiguous strings in the gold labels."""
import json,math,re
from collections import Counter
from repair import out
def typed(v,s):
    t=s.get('type')
    if not t or t=='any':return v
    if t=='string' and type(v)==int:v=str(v)
    if t in ('number','float','integer','int') and type(v)==str:
        if re.fullmatch(r'-?(?:0|[1-9]\d*)(?:\.\d+)?',v):v=json.loads(v)
    if t in ('boolean','bool') and type(v)==str and v.lower() in ('true','false'):v=v.lower()=='true'
    if t in ('array','list','object','dict') and type(v)==str:
        try:v=json.loads(v)
        except ValueError:pass
    types={'string':(str,),'integer':(int,),'int':(int,),'float':(int,float),'number':(int,float),'boolean':(bool,),'bool':(bool,),'array':(list,),'list':(list,),'object':(dict,),'dict':(dict,)}
    if not isinstance(t,str) or t not in types or type(v) not in types[t]:raise ValueError('type:'+str(t))
    if 'enum' in s and v not in s['enum']:raise ValueError('enum')
    if type(v)==float and not math.isfinite(v):raise ValueError('nonfinite')
    return v
def check(i):
    if i['verify_type']!='tool_strict':return
    opts=[t['function'] for t in i['tools'] if t['function']['name']==i['gt_tool']]
    if len(opts)!=1:raise ValueError('missing/duplicate function')
    s=opts[0]['parameters'];p=s.get('properties',{})
    a=i['gt_args']
    if not isinstance(a,dict):raise ValueError('bad label')
    if set(s.get('required') or [])-set(a):raise ValueError('missing arg')
    if set(a)-set(p):raise ValueError('unexpected arg')
    i['gt_args']={k:typed(v,p[k]) for k,v in a.items() if not (v=='' and k not in (s.get('required') or []) and p[k].get('type') in ('integer','boolean','number'))}
def run():
    for name in ['rl_prompt_pool_clean','canary_dev']:
        src=json.loads((out/(name+'.json')).read_bytes())
        good=[];bad=[];changed=[]
        for i in src:
            before=json.dumps(i.get('gt_args'),sort_keys=True)
            try:check(i)
            except ValueError as e:
                bad.append(dict(id=i['id'],reason=str(e)))
                continue
            if before!=json.dumps(i.get('gt_args'),sort_keys=True):changed.append(i['id'])
            good.append(i)
        print(name,len(src),len(good),len(changed),Counter(x['reason'] for x in bad))
        (out/(name+'_typed.json')).write_text(json.dumps(good,ensure_ascii=False,indent=1),encoding='utf8')
        (out/(name+'_repairs.json')).write_text(json.dumps(dict(coerced=changed,quarantine=bad),indent=1))
if __name__=='__main__':run()
