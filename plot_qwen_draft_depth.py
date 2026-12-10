"""Plot actual input depths with pooled native timing intervals."""
import math
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from qwen_draft_depth import results,bands,prefill,decode

COLORS={'off':'#4c5457','d5-first':'#15645e','d5-last':'#15645e','d1':'#a44514','d2':'#5945a4',
    'd3':'#276aa2','d4':'#00796d','d6':'#5d4fa3','d7':'#9c385c'}
def line(name):return { 'off':':','d5-last':'--' }.get(name,'-')
def label(name):return {'off':'Drafter off','d5-first':'Depth 5 · first','d5-last':'Depth 5 · repeat'}.get(name,'Depth '+name[1])
def grid(ax):
    ax.spines[['right','top','left']].set_visible(False)
    ax.spines['bottom'].set_color('#becbc9')
    ax.tick_params(length=0,pad=5)
    ax.grid(axis='y',color='#dbe3e2',lw=.7);ax.set_axisbelow(True)
def make(data,out):
    trials,groups,metrics=results(data)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':'#293b42','text.color':'#192f35','xtick.color':'#44565d','ytick.color':'#44565d'})
    sections=[('Depths 1–4',['off','d1','d2','d3','d4']),('Depths 5–7',['off','d5-first','d5-last','d6','d7'])]
    fig,axs=plt.subplots(2,1,figsize=(8,7.4),sharex=True,sharey=True)
    fig.subplots_adjust(left=.12,right=.955,bottom=.13,top=.81,hspace=.66)
    fig.text(.08,.95,'Qwen decode as the conversation fills',fontsize=21,fontweight='bold')
    fig.text(.08,.905,'Three RTX 3090s  ·  250 W per card  ·  262,144-token window',fontsize=12)
    for ax,(subtitle,names) in zip(axs,sections):
        grid(ax);ax.set_title(subtitle,loc='left',fontweight='bold',fontsize=12,pad=20)
        for name in names:
            if name not in groups:continue
            by=bands(groups[name])
            x=[mean(int(r['context_tokens']) for r in group) for group in by.values()]
            y=[decode(group) for group in by.values()]
            ax.plot(x,y,label=label(name),color=COLORS[name],linestyle=line(name),lw=1.8,marker={'off':'.','d1':'o','d2':'s','d3':'^','d4':'D','d5-first':'o','d5-last':'x','d6':'s','d7':'^'}[name],markersize=3.5)
        ax.set_ylabel('Decode (tokens/s)');ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1.0),fontsize=8.5,ncol=5)
        ax.set_xlim(0,266000)
    peak=max(decode(band) for group in groups.values() for band in bands(group).values())
    axs[0].set_ylim(0,10*math.ceil(peak*1.05/10))
    axs[-1].set_xticks([0,65536,131072,196608,262144],['0','65.5k','131k','197k','262k'])
    axs[-1].set_xlabel('Input tokens already in the conversation')
    fig.text(.08,.035,'Three equal-budget probes per band. The 261,873-token boundary has one 255-token output per run.',fontsize=9,color='#536166')
    fig.savefig(out/'qwen-original-depth-decode.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8.4,5.6),sharey=True)
    fig.subplots_adjust(left=.20,right=.95,bottom=.20,top=.76,wspace=.20)
    fig.text(.075,.93,'Qwen prefill with and without a cached prefix',fontsize=20,fontweight='bold')
    fig.text(.075,.86,'Fresh tokens per second  ·  same model and placements at every draft depth',fontsize=11)
    names=[n for n in ['off','d1','d2','d3','d4','d5-first','d5-last','d6','d7'] if n in metrics]
    vals=[metrics[n][k] for n in names for k in ['pp','cold_pp']]
    lim=50*math.ceil(max(vals)/50)
    for ax,key,title in zip(axs,['pp','cold_pp'],['Growing conversation','Cold 261,872-token read']):
        grid(ax);ax.set_title(title,loc='left',fontsize=12,fontweight='bold')
        for y,name in enumerate(names):
            v=metrics[name][key]
            ax.hlines(y,0,v,lw=1.5,color='#cad9d6');ax.plot(v,y,'o',color=COLORS[name],ms=6)
            ax.annotate(f'{v:.0f}',(v,y),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
        ax.set_xlim(0,lim*1.14);ax.xaxis.set_major_locator(MaxNLocator(4));ax.grid(axis='y',visible=False);ax.grid(axis='x',color='#e0e7e5',lw=.7)
        ax.set_xlabel('Fresh tokens/s');ax.set_yticks(range(len(names)),[label(n) for n in names])
    axs[0].invert_yaxis()
    fig.text(.075,.06,'Left: pooled newly processed input across 25 fixed-output probes. Right: one uncached input per run.',fontsize=9,color='#536166')
    fig.savefig(out/'qwen-original-depth-prefill.png',dpi=170);plt.close(fig)
if __name__=='__main__':
    import sys
    base=Path(__file__).resolve().parent
    data=Path(sys.argv[1]) if len(sys.argv)>1 else base/'data'
    out=Path(sys.argv[2]) if len(sys.argv)>2 else base/'figures'
    out.mkdir(exist_ok=True)
    make(data,out)
