import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
plt.rcParams.update({'font.size':9.5,'font.family':'DejaVu Sans','axes.titlesize':10,'legend.fontsize':9})
GREY='#b9b9b0'; BLUE='#2a6fd6'; INK='#222'; Q='#555'

def box(ax,x,y,w,h,title,lines,hl=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.08',fc='#e8f0fc' if hl else 'white',ec=BLUE if hl else '#888',lw=1.6 if hl else 1))
    ax.text(x+0.12,y+h-0.25,title,weight='bold',va='top',color=INK)
    for i,l in enumerate(lines): ax.text(x+0.12,y+h-0.62-0.3*i,l,va='top',color=INK if hl else Q,fontsize=8.8)
def arrow(ax,pts,dash=False):
    xs,ys=zip(*pts); ax.plot(xs[:-1]+(xs[-1],),ys,color='#888',lw=1,ls='--' if dash else '-')
    ax.annotate('',xy=pts[-1],xytext=pts[-2],arrowprops=dict(arrowstyle='-|>',color='#888',lw=1))

# Fig 3.1 pipeline
fig,ax=plt.subplots(figsize=(6.3,3.4)); ax.set_xlim(0,10); ax.set_ylim(0,5.4); ax.axis('off')
W,H=2.9,1.25; xs=[0.1,3.55,7.0]; yA,yB=3.9,2.1
box(ax,xs[0],yA,W,H,'1  Workload',['3 real traces','battlefield v1, v4'])
box(ax,xs[1],yA,W,H,'2  Aggregate',['reads, writes per','bucket and window'])
box(ax,xs[2],yA,W,H,'3  Predict',['only step that differs','data up to t-H only'],hl=True)
box(ax,xs[0],yB,W,H,'4  Replicate',['k = N/2 per window','top predicted buckets'])
box(ax,xs[1],yB,W,H,'5  Score',['busiest node = time','replicas take writes'])
box(ax,xs[2],yB,W,H,'6  Verdict',['pre-registered rule','eval set opened once'])
box(ax,xs[1],0.15,W,1.0,'Cloud eRDMA test',['copies ~20% faster'])
for y in (yA,yB):
    arrow(ax,[(xs[0]+W,y+H/2),(xs[1],y+H/2)]); arrow(ax,[(xs[1]+W,y+H/2),(xs[2],y+H/2)])
arrow(ax,[(xs[2]+W/2,yA),(xs[2]+W/2,3.6),(xs[0]+W/2,3.6),(xs[0]+W/2,yB+H)])
arrow(ax,[(xs[1]+W/2,1.15),(xs[1]+W/2,yB)],dash=True); ax.text(xs[1]+W/2+0.12,1.55,'supports cost model',fontsize=8.5,color=Q)
fig.savefig('fig_3_1_pipeline.png',dpi=300,bbox_inches='tight'); plt.close()

# Fig 4.1 architecture
fig,ax=plt.subplots(figsize=(6.3,3.2)); ax.set_xlim(0,10); ax.set_ylim(0,4.8); ax.axis('off')
box(ax,0.1,1.75,3.0,1.7,'Coordinator',['replays requests','decides replication','logs all operations'],hl=True)
for i,(n,port) in enumerate([('Memory node 0','17800'),('Memory node 1','17801'),('Memory node 2','17802')]):
    y=3.35-1.45*i; box(ax,6.6,y,3.3,1.25,n,[f'primaries, port {port}','temporary replicas'])
    arrow(ax,[(3.1,2.6),(4.9,2.6),(4.9,y+0.62),(6.6,y+0.62)])
ax.text(3.2,2.75,'eRDMA (private)',fontsize=8.5,color=Q)
ax.text(0.1,1.3,'remote CRUD, replica copy,',fontsize=8.5,color=Q); ax.text(0.1,1.0,'invalidate before write',fontsize=8.5,color=Q)
ax.text(0.1,0.25,'4 x Alibaba Cloud ecs.c9i.xlarge, C++ prototype',fontsize=8.5,color=Q)
fig.savefig('fig_4_1_architecture.png',dpi=300,bbox_inches='tight'); plt.close()

# Fig 5.1 cloud policies
wl=['Persistent hotspot','Transient hotspot','Uniform reads']; pol=['No replication','Reactive','Recent-window','LSTM']
d=np.array([[803.13,640.02,645.36,648.92],[815.58,822.67,818.65,823.07],[472.66,475.60,475.38,476.14]])
fig,ax=plt.subplots(figsize=(6.3,2.9)); x=np.arange(3); w=0.2
cols=['#9a9a92','#c9c9c2','#7fa7e6',BLUE]
for j in range(4):
    b=ax.bar(x+(j-1.5)*w,d[:,j],w,color=cols[j],label=pol[j])
ax.set_xticks(x,wl); ax.set_ylabel('Total time (ms)'); ax.spines[['top','right']].set_visible(False)
ax.text(0-1.5*w,d[0,0]+12,'803',ha='center',fontsize=8.5); ax.text(0+1.5*w,d[0,3]+12,'649',ha='center',fontsize=8.5,color=BLUE)
ax.set_title('Replication cuts a persistent hotspot by about 20%; LSTM and Recent-window tie',loc='left')
ax.legend(ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(0.5,-0.13)); ax.set_ylim(0,950)
fig.savefig('fig_5_1_cloud.png',dpi=300,bbox_inches='tight'); plt.close()

# Fig 5.2 headroom vs lead
v1=[(0.5,0.20,0.03),(2.5,1.53,0.82),(5,4.73,2.81),(10,11.75,5.72)]
v4=[(0.5,0.08,0.01),(2.5,0.19,0.01),(5,0.31,0.02),(10,0.57,0.03),(30,1.69,0.15),(60,3.32,0.48)]
fig,axs=plt.subplots(1,2,figsize=(6.3,3.1),sharey=True,gridspec_kw={'width_ratios':[4,6]})
for ax,data,t in ((axs[0],v1,'(a) v1, high intensity (5 h)'),(axs[1],v4,'(b) v4, historically calibrated (72 h)')):
    xx=np.arange(len(data)); h=[r[1] for r in data]; g=[r[2] for r in data]
    ax.bar(xx,h,0.55,color=GREY,label='Headroom: oracle minus copy-last'); ax.bar(xx,g,0.55,color=BLUE,label='Gained by LSTM over copy-last')
    for i,r in enumerate(data):
        ax.text(i,r[1]+0.2,f'{r[1]:g}',ha='center',fontsize=8.5,color=Q)
        if r[1]>=1: ax.text(i,r[1]+1.0,f'LSTM {round(100*r[2]/r[1])}%',ha='center',fontsize=8.5,color=BLUE)
    ax.set_xticks(xx,[f'{r[0]:g}' for r in data]); ax.set_title(t,loc='left'); ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Lead time (min)')
axs[0].set_ylabel('Percentage points'); axs[0].set_ylim(0,14)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(0.5,-0.06))
fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig('fig_5_2_headroom.png',dpi=300,bbox_inches='tight'); plt.close()
print('ok')
