import time,hashlib,subprocess,sys
from pathlib import Path
D=Path(__file__).resolve().parents[2]/'results/q4_o4_agent/v511'
remote='o4_agent_pilot/v511/'
acked=set()
def ack(name):
 if name in acked:return
 digest=(D/(name+'.sha256')).read_text()
 subprocess.run(['ssh','e5','cd '+remote+' && echo '+digest+' > '+name+'.ack'],check=True,timeout=30)
 acked.add(name)
def pull():
 listing=subprocess.check_output(['ssh','-o','ConnectTimeout=12','e5','cd '+remote+' && find . -maxdepth 1 -type f -printf "%f %s\\n"'],timeout=30).decode()
 for line in sorted(listing.splitlines(), key=lambda l: ('.npz ' not in l,'.pt ' not in l)):
  name,size=line.split(); size=int(size)
  f=D/name
  if not size or '.tmp' in name or not name.endswith(('.log','.json','.npz','.pt','.tar','.txt')):continue
  if f.exists() and f.stat().st_size==size and (name.endswith('.log') or (D/(name+'.sha256')).exists()):
   if name.endswith('.npz'):ack(name)
   continue
  tmp=f.with_suffix(f.suffix+'.partial')
  subprocess.run(['scp','-q','-o','ServerAliveInterval=10','e5:'+remote+name,str(tmp)],check=True,timeout=420)
  assert tmp.stat().st_size>=size
  if not name.endswith('.log'):
   h=hashlib.sha256()
   with tmp.open('rb') as src:
    for buf in iter(lambda:src.read(4194304),b''):h.update(buf)
   assert subprocess.check_output(['ssh','e5','sha256sum '+remote+name]).decode().split()[0]==h.hexdigest()
   (D/(name+'.sha256')).write_text(h.hexdigest())
  tmp.replace(f)
  if name.endswith('.npz'):ack(name)
  if not name.endswith('.log'):print(time.ctime(),name,size,flush=True)
if __name__=='__main__':
 end=time.time()+3600*36
 while True:
  try:
   pull()
   if len(sys.argv)>1 or ((D/'complete.json').exists() and (D/'stageB.npz').exists()) or time.time()>end:break
  except Exception as ex:
   print(time.ctime(),ex,flush=True)
   if len(sys.argv)>1:raise
  time.sleep(5)

