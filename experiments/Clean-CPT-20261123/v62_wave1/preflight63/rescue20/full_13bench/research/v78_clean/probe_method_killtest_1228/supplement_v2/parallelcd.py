from cd_cpu import *
import inspect
s=inspect.getsource(one).replace('def one(c):','def selected(mode):\n c=V[4]').replace("for mode in ['O00','O10_contact','O10_outer','O10_all','O01','O11']:","for mode in [mode]:")
assert 'for mode in [mode]:' in s
exec(s)
if not (W/(V[4]+'.O10_outer.csv')).exists():
 with ProcessPoolExecutor(2) as pool:list(pool.map(selected,['O01','O11']))

