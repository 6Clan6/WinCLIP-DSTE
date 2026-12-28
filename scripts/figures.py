"""Generate visual comparisons from saved scores and original 240 px arrays."""
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from replay import CATS,ROOT,load,base
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--records',type=Path,default=ROOT/'records')
parser.add_argument('--out',type=Path,default=ROOT/'figures')
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
mp=args.records
mpl.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#94a3b8','axes.labelcolor':'#17304a','text.color':'#122c43','xtick.color':'#253c52','ytick.color':'#253c52','pdf.fonttype':42})
c='#006c72';red='#b34b21';navy='#17395b'
def save(fig,name):
    fig.savefig(args.out/(name+'.png'),dpi=340,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
s=pd.read_csv(mp/'scores.csv')
m=pd.read_csv(mp/'by_category.csv').set_index(['variant','category'])
b=pd.read_csv(mp/'diagnostics.csv')
a=s[s.label==1].copy()
a['delta']=a.ap_Guided_Combined-a.ap_WinCLIP
def examples(rows,name):
    fig,axs=plt.subplots(len(rows),6,figsize=(9.3,len(rows)*1.52),squeeze=False,gridspec_kw={'hspace':.075,'wspace':.042})
    for i,(cat,dtype,file) in enumerate(rows):
        df,w,l,t,d,y=load(cat)
        k=df.index[(df.defect_type==dtype)&(df.image==file+'.png')][0]
        W,D,Y=w[k],d[k],y[k]
        G=base.winclip_candidate_gate(W)[0]
        F=np.clip(W+.1*G*D*(1-W),0,1)
        for j,(Z,cm,vmin,vmax) in enumerate([(Y,'gray',0,1),(W,'viridis',.16,.33),(D,'magma',0,1),(G,'magma',0,1),(F-W,'magma',0,.08),(F,'viridis',.16,.33)]):
            ax=axs[i,j]
            ax.imshow(Z,cmap=cm,vmin=vmin,vmax=vmax,interpolation='nearest')
            ax.set_xticks([]);ax.set_yticks([])
            for p in ax.spines.values():p.set_visible(False)
            if j==0:ax.set_ylabel(cat.title()+'\n'+dtype.replace('_',' ')+' '+file,rotation=0,ha='right',va='center',labelpad=7,fontsize=10)
            if i==0:ax.set_title(['Mask','WinCLIP','Texture','Gate','Added','Fused'][j],size=12,weight='bold')
            if j in [1,4,5] and Y.any():ax.contour(Y,levels=[.5],linewidths=.6,colors='white')
    save(fig,name)
examples([('tile','gray_stroke','000'),('leather','poke','003'),('grid','good','020')],'cases')
examples([('carpet','cut','011'),('grid','bent','001'),('leather','fold','006'),('tile','glue_strip','003'),('wood','combined','004')],'median')
examples([('carpet','hole','015'),('grid','glue','006'),('leather','color','017'),('tile','gray_stroke','000'),('wood','hole','003')],'best')
examples([('carpet','metal_contamination','000'),('grid','glue','003'),('leather','poke','003'),('tile','glue_strip','013'),('wood','color','000')],'worst')
fig,ax=plt.subplots(figsize=(5,2.45))
grid=s[s.category=='grid']
for lab,col,mark,tag in [(1,c,'o','Defect'),(0,red,'^','Normal')]:
    z=grid[grid.label==lab]
    ax.scatter(z.WinCLIP,z.Guided_Combined,c=col,s=24,marker=mark,edgecolor='white',linewidth=.4,label=tag,alpha=.86)
ax.plot([.19,.28],[.19,.28],ls='--',lw=.9,c=navy,zorder=0)
ax.annotate('good/020',(0.216879,0.239643),(.191,.252),fontsize=10,arrowprops=dict(arrowstyle='->',color=red),color=red)
ax.set(xlabel='WinCLIP score',ylabel='Fused score',xlim=(.19,.28),ylim=(.19,.28))
ax.legend(loc='lower right',frameon=False,fontsize=9)
ax.grid(alpha=.15)
save(fig,'grid')
fig,ax=plt.subplots(figsize=(5.4,2.45))
for i,(cat,g) in enumerate(a.groupby('category')):
    rng=np.random.default_rng(i)
    ax.scatter(g.delta,i+rng.uniform(-.22,.22,len(g)),c=np.where(g.delta>=0,c,red),s=12,alpha=.55,lw=0)
    ax.plot([b.ci025.iloc[i],b.ci975.iloc[i]],[i,i],lw=2,color='black')
    ax.scatter(g.delta.mean(),i,marker='D',c='black',edgecolors='white',linewidths=.6,s=36,zorder=6)
ax.axvline(0,ls=':',color=navy,lw=.9)
ax.set_yticks(range(5),[x.title() for x in CATS])
ax.invert_yaxis();ax.set_xlabel('Change in per-image pixel AP')
ax.tick_params(axis='y',length=0)
ax.set_xlim(-.49,.36)
save(fig,'spread')
fig,ax=plt.subplots(figsize=(5.3,2.65))
for i,cat in enumerate(CATS):
    vals=[m.loc[(variant,cat),'pixel_AP'] for variant in ['WinCLIP','Guided_Combined']]
    ax.plot(vals,[i,i],lw=3,c='#b9cbd5')
    for j,(x,col,mark) in enumerate(zip(vals,[navy,c],['o','D'])):
        ax.scatter(x,i,c=col,s=42,marker=mark,zorder=3,label=None if i else ['WinCLIP','Guided'][j])
        ax.text(x+(-.022 if j==0 else .022),i,f'{x:.3f}',ha='right' if j==0 else 'left',va='center',fontsize=10,color=col)
ax.set_yticks(range(5),[x.title() for x in CATS])
ax.set_xlim(.06,.85);ax.set_ylim(4.5,-.5);ax.tick_params(axis='y',length=0)
ax.grid(axis='x',alpha=.2);ax.set_xlabel('Pooled pixel AP')
ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.97),frameon=False)
save(fig,'pooled')
fig,ax=plt.subplots(figsize=(5.2,2.65))
for i,(key,label,col) in enumerate([('gate_recall','Defect pixels inside gate',navy),('gain_share','Added score on defects',c)]):
    y=np.arange(5)+.18*(2*i-1)
    ax.barh(y,b[key]*100,height=.32,color=col,label=label)
    for y0,val in zip(y,b[key]):ax.text(val*100+1,y0,f'{val*100:.1f}',va='center',fontsize=9)
ax.set_yticks(range(5),[x.title() for x in CATS])
ax.tick_params(axis='y',length=0);ax.invert_yaxis();ax.set_xlim(0,112)
ax.set_xlabel('Share (%)')
ax.legend(fontsize=9,ncol=2,bbox_to_anchor=(.5,.97),loc='lower center',frameon=False)
save(fig,'coverage')
