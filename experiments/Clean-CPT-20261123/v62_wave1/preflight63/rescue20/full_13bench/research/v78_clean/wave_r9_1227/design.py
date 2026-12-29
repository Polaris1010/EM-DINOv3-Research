from record8 import *
from plan import timewait
s=(Y/'drive8.py').read_text()
s=s.replace('t.last8=stats8(t)','t.last8=stats8(t) if t.n%13==0 or t.n+1 in marks else None')
s=s.replace("scheduler=t.lr_scheduler.state_dict()","scheduler=dict(formula='0.005*(1+cos(pi*i/9999))',index=t.n,epoch_state=t.lr_scheduler.state_dict() if hasattr(t.lr_scheduler,'state_dict') else vars(t.lr_scheduler).get('ctr'))")
s=s.replace('spec=meta(jid)',"assert (Y/'status/release').exists()\nspec=meta(jid)")
(Y/'drive9.py').open('x').write(s)
s=(E/'dry8.py').read_text().replace('drive8','drive9').replace("('M4-15','P4-16')",'jobs').replace("'dry'+m","'dryfinal'+m")
s=s.replace(" print(m,len(ctx['generated']))",""" g=ctx['generated']
 assert 'snapshot9(self)' in g and 'dist=dist*0.' in g and 'seed='+str(meta(m)['seed']) in g
 print(m,len(g))""")
(Y/'dryfinal.py').open('x').write(s)
s=(E/'v8.py').read_text()
s=s[:s.index('owner=')]+"""assert i==3 and host()=='97' and 'EM_STAGE2_RMS_CAP' not in os.environ
owner='HM-15'
jobs=['HM-15','PH-15','PHM-15','H-16','HM-16','PH-16','PHM-16']
"""+s[s.index('def project'):]
s=s.replace("if device:return","if device:return").replace("if step==10000 and", "if step==10000 and read(path(m)/'paired10000.json')==read(E/'training'/('H-15' if m.endswith('15') else 'C4-16')/'paired10000.json') and")
(Y/'v9.py').open('x').write(s)

