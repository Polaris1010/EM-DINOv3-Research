from agg import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
mpl.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#24364A','text.color':'#24364A'})
def emit(fig,name):
 for ext,meta in [('png',{'Software':'Research figures'}),('svg',{'Creator':'Research figures','Date':None}),('pdf',{'Creator':None,'Producer':None,'CreationDate':None})]:
  fig.savefig(P/(name+'.'+ext),bbox_inches='tight',dpi=320,metadata=meta,facecolor='white')
 plt.close(fig)
def diagram():
 config=(Y/'source/loss10.py').read_text()
 assert 't>=.50' in config and 'F.relu(.55-d[core])' in config and 'F.relu(d-.10)' in config
 fig,ax=plt.subplots(figsize=(12.5,4.4));ax.axis('off');ax.set(xlim=(0,13),ylim=(0,5))
 def box(x,y,w,h,a,b,c):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=0.09',ec='none',fc=c))
  ax.text(x+.13,y+.67*h,a,weight='bold',va='center',fontsize=9)
  ax.text(x+.13,y+.30*h,b,va='center',fontsize=8)
 def arrow(a,b):
  ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'-|>','color':'#415767','lw':1.25})
 for x,s in [(0,'a   Frozen features and decoder'),(6.2,'b   Identity assignment at inference'),(0,'')]:
  if s:ax.text(x,4.6,s,weight='bold',fontsize=12)
 green='#D6F3E9';blue='#DFEBF8';sand='#F9EBD4'
 box(0,3,2.65,1.13,'Clean-C0  ·  frozen ViT','EM continued pretraining',blue)
 box(0,1.55,2.65,1.13,'Volume  ·  3D CNN','Aligned slice features',blue)
 box(3.12,2.28,2.58,1.12,'Feature fusion','Stage 2   x + ½r   ·   Stage 3   x + r',green)
 arrow((2.66,3.55),(3.12,3.02));arrow((2.66,2.1),(3.12,2.58));arrow((5.71,2.85),(6.18,2.85))
 box(6.2,2.28,1.32,1.12,'B / C / D','3D maps',green)
 box(7.95,3.0,2.5,1.13,'Strong markers ≥20','B>.85   C<.50   D>.25',blue)
 box(7.95,1.55,2.5,1.13,'Weak connections','B>.90   C<.20   D>.20',blue)
 arrow((7.53,3),(7.95,3.55));arrow((7.53,2.58),(7.95,2.1))
 box(10.94,2.28,2.04,1.12,'R7  ·  unify IDs','Keep marker support',green)
 arrow((10.46,3.55),(10.94,3));arrow((10.46,2.1),(10.94,2.58))
 box(0,.07,7.52,1.07,'Training only   ·   distance supervision added to IB’s base objective','Contact and hard background above .10   /   equal-weight instance cores below .55 (× ½, 3D)',sand)
 box(7.95,.07,5.03,1.07,'Watershed on −D   ·   B > .50','Six-connected components per ID   /   no final volume filter',green)
 arrow((11.97,2.27),(11.97,1.15))
 emit(fig,'fig1')
if __name__=='__main__':diagram()
