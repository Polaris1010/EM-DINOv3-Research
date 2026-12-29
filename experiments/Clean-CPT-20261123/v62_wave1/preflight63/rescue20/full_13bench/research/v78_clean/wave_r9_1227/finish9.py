from report9 import *
from record8 import add
def audit():
 assert len(rows(Y/'audit/checkpoints.csv'))==28
 assert len(rows(Y/'audit/balance.csv'))==330
 assert len(rows(Y/'registry.csv'))==88
 assert len(rows(L/'background_only.csv'))==88
 assert len(rows(A/'bcd_stages.csv'))==66940
 for stage,hyp,src,t,alt,c,s,n in [
 ('D1','Mask removes candidates','attribution/gt_transitions.csv','H16 37/39 lost retain a seed; only 1 BC→D loss','seeds need not determine final match; connectivity not causation','Lost vs Gained; V0 prefilter, V15 post','high descriptive, insufficient single cause','revise if counts change under raw ID validation'),
 ('D2','low peak risks','attribution/small_profile.csv','407 complete/894 small. H peak lost vs gained nm 66/87,95/81','composition and censoring, sign reversed','within source, size and completeness in strata','inconclusive morphology','require stable independent directions'),
 ('V','full coverage','validation/per_case.csv','176 views 88 keys 11 cases. 330 balance checks','historical HEAD unknown; original rows background','R8 aligned H reuse; paired masks','internal exact to registered inputs','invalidate cross-version changes'),
 ('F','CPT and Mask','factorial/effects.csv','608 interaction identities. PQ K +6.39 M +6.01 pp; I -2.16/+1.40','Mask inconclusive, source heterogeneity; two seeds','H/PH, HM/PHM; LOO','descriptive internal; not general zero shot','another seed needed for stability'),
 ('R','half as reference','training/dynamics.csv','H worst +0.31pp vs C4; spread 1.85 vs 0.21pp, amplitude mean lower late','partial bgFP explanation; H15 V15 declines','same match PQ_no_bg; prior scaling precedent','internal provisional, two seeds inadequate for variance','future H vs PH only; no launch')]:
  add(stage,'PASS' if stage in ['V','F'] else 'INCONCLUSIVE',hyp,src+' '+sha(Y/src)+' '+t,alt,c,s,n)
 print('audit ok')
if __name__=='__main__':audit()
