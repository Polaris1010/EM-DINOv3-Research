from metrics2 import *
queue=[(m,k,j) for j in phases for k in valorder() for m in ['15','16','P']]
while mem()>230:
 keys=[(m,k,j) for m,k,j in queue if (root(m,k,j)/'ready').is_file() and not result(m,k,j).exists() and not (U/'locks'/('score2_'+key(m,k,j))).exists()]
 if len(keys)<4:break
 m,k,j=keys[0 if host()=='97' else -1]
 try:guard('score2_'+key(m,k,j))
 except FileExistsError:continue
 try:calc(m,k,j)
 except Exception:
  dump(U/'status'/('score2_'+key(m,k,j)+'.fail'),dict(error=traceback.format_exc()))
  raise
