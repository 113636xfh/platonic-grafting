from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,'/home/xfh/o4_agent_pilot')
exec(Path('/home/xfh/o4_agent_pilot/o4_v511_cache.py').read_text().split("D=Path('v511')")[0])
rows=[]
for s in ['train','dev']:
 a=json.load(open(s+'_items.json'))
 assets={x['mix_path']:x for x in json.load(open(s+'_assets.json'))}
 assert len(a)==(504 if s=='train' else 152)
 for r in a:
  p=Path('..')/r['wav_path']
  assert r['split']==s and hashlib.sha256(p.read_bytes()).hexdigest()==assets[r['wav_path']]['mix_sha']
  rows.append(dict(wav_path=r['wav_path']))
import os
root=Path.cwd()
os.chdir(root.parent)
extract_audio_tower_cache(rows,root/'tower.pt')
