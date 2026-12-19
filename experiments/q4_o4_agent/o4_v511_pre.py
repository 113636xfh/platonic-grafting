from o4_v511_data import *
if __name__=='__main__':
 cache={p:range(round(x[-1]/640)) for p,x in read('audio.json').items()}
 a=short(cache);print('short',len(a))
 b,s=long(cache);print(s)

