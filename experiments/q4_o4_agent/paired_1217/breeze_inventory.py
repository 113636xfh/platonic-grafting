import json,collections,os,sys
from pathlib import Path
sys.path.insert(0,'/home/xfh/o4_agent_pilot')
import o4_agent_build_data as old
sp,_=old.harvest_speakers_and_noises()
for k,v in sp.items():print(k,collections.Counter(x[2] for x in v),v[0][0])
D=json.load(open('/mnt/ssd2/r9_full/clean_full_items.json'))
print(collections.Counter(x.get('ds') for x in D).most_common(28))
for ds in ['ESD_Emo','KeSpeech_Dia','L2Arctic_Err','CREMA_Emo','KeSpeech_ASR']:
 x=next((x for x in D if x.get('ds')==ds),{})
 print(ds,x.get('wav_path'),x.get('speaker'),x.get('split'),str(x.get('transcript'))[:40])
print(D[0].keys())
print(next((p for p in json.load(open('/home/xfh/o4_agent_pilot/v511/audio.json')) if 'fsd' in p.lower()),None))
