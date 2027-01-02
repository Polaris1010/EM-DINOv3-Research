from m2check import *
assert node=='98'
assert (X/'locks/M2_test_me2-stem_test01/FAILED').exists() and 'could not get source code' in read(X/'locks/M2_test_me2-stem_test01/FAILED')['error']
while not any((X/'locks/dec_IB-15'/flag).exists() for flag in ('DONE','FAILED')):time.sleep(40)
import m2check
def only():
 k='me2-stem_test01'
 for folder in [X/'resources'/('m2_'+k),Path('/opt')/(X.name+'_eq_'+k)]:
  assert not any(folder.iterdir())
  folder.rename(folder.with_name(folder.name+'_preflight'))
 test(k)
acquire('1')
execute('M2_isolated_stem',28,only)
