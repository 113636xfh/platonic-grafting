import subprocess as sp,time,sys,hashlib
from pathlib import Path
d=Path(sys.argv[1]);remote='/mnt/ssd2/role_breeze_1217/pilot1/'
def pull(name):
 p=d/name
 sp.run(['scp','-q','e5:'+remote+name,str(p)+'.part'],check=True,timeout=80)
 Path(str(p)+'.part').replace(p)
while True:
 try:
  pull('train.log')
  log=(d/'train.log').read_text(errors='replace')
  for line in log.splitlines():
   if not line.startswith('READY '):continue
   _,name,h=line.split()
   ack=d/(name+'.ack')
   if ack.exists():continue
   pull(name)
   assert hashlib.sha256((d/name).read_bytes()).hexdigest()==h
   sp.run(['ssh','e5','echo '+h+' > '+remote+name+'.ack'],check=True,timeout=12)
   ack.write_text(h)
   print(name,h,flush=True)
  if 'FINISHED' in log or 'Traceback (most recent' in log:break
 except (sp.SubprocessError,OSError) as e:print(e,flush=True)
 time.sleep(5)
