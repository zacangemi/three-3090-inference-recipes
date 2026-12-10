"""Render the publication figures with Matplotlib, using only the public timing extracts."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from analyze import ROOT, decode, prefill, power_cap_rates, throughput_loss, qwen_bands, read, session_hours, subset

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':'#283b41',
                     'text.color':'#192b32','xtick.color':'#445960','ytick.color':'#445960',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#bbc9c9','figure.facecolor':'white','savefig.facecolor':'white'})
gray, teal, amber = '#566777', '#00786c', '#ae5928'
series = [('raw','Raw control',gray,'o'),('d5_old','DFlash depth 5 · first',amber,'s'),
          ('d5','DFlash depth 5 · repeat',teal,'^')]
def setup(title,subtitle):
    fig,axes=plt.subplots(2,1,figsize=(8.4,8.5))
    fig.subplots_adjust(left=.12,right=.97,top=.81,bottom=.12,hspace=.50)
    fig.text(.08,.95,title,fontsize=20,fontweight='bold')
    fig.text(.08,.91,subtitle,fontsize=11)
    for ax in axes:
        ax.grid(axis='y',color='#dce5e5',linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    return fig, axes
def depth(ax):
    ax.set_xlim(0,267000)
    ax.set_xticks([0,65536,131072,196608,262144])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: '0' if not x else f'{x/1000:.0f}k'))
    ax.set_xlabel('Tokens already in the input')
def save(fig,ax,name,foot):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.065,.89),frameon=False,ncol=3,
               fontsize=9.3,handlelength=1.9,columnspacing=1.2)
    fig.text(.08,.035,foot,fontsize=9,color='#425760')
    fig.savefig(ROOT/'figures'/name,dpi=170)
    plt.close(fig)

def plot_power_loss(rates, phase, color, workload):
    reference = rates[350][phase]
    fig = plt.figure(figsize=(8, 4.1))
    ax = fig.add_axes([.16, .28, .49, .47])
    fig.text(.045, .90, f'Qwen {phase} at four power caps', fontsize=22, fontweight='bold')
    fig.text(.045, .82, 'Three RTX 3090s  ·  one replay per cap  ·  speculative decoding off', fontsize=12)
    ax.set_xlim(-.4, 5)
    ax.set_ylim(3.5, -.5)
    ax.set_xticks(range(6), labels=[f'{n}%' for n in range(6)])
    ax.set_yticks(range(len(rates)), labels=[f'{cap} W' for cap in rates])
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#dce5e5')
    ax.axvline(0, color=gray, linewidth=1)
    ax.tick_params(length=0, pad=6, labelsize=12)
    ax.set_xlabel('Throughput loss vs 350 W per GPU', labelpad=8)
    ax.spines['bottom'].set_visible(False)
    fig.text(.115, .745, 'Per GPU', ha='right', fontsize=10, color=gray)
    fig.text(.80, .745, 'Loss', ha='right', fontsize=11, color=gray)
    fig.text(.95, .745, 'Tokens/s', ha='right', fontsize=11, color=gray)
    for y, (cap, row) in enumerate(rates.items()):
        rate = row[phase]
        loss = throughput_loss(rate, reference)
        ax.hlines(y, min(loss, 0), max(loss, 0), color=color, linewidth=4)
        ax.plot(loss, y, 'o', color=gray if cap == 350 else color, markersize=6)
        text_y = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
        loss_label = f'{loss:.2f}%'.replace('-', '−')
        fig.text(.80, text_y, loss_label, ha='right', va='center', fontsize=13)
        precision = 3 if phase == 'decode' else 1
        fig.text(.95, text_y, f'{rate:.{precision}f}', ha='right', va='center', fontsize=13)
    fig.text(.045, .093, workload, fontsize=10)
    fig.text(.045, .039, 'Both charts use the same scale. A negative loss means the measured rate was faster.', fontsize=10)
    fig.savefig(ROOT / 'figures' / f'qwen-power-{phase}.png', dpi=170)
    plt.close(fig)


def main():
    fig,(a,b)=setup('Qwen generation through a long conversation',
                    'Three RTX 3090s at 250 W each  ·  same placement, prompts and cache reuse')
    q=read('qwen-requests.csv')
    rates = power_cap_rates(q)
    plot_power_loss(rates, 'decode', teal, '25 matched probes per cap · 9,446 timed output-token intervals per replay.')
    plot_power_loss(rates, 'prefill', amber, '25 matched probes per cap · 247,904 freshly evaluated input tokens per replay.')
    for run,label,color,marker in series:
        rows=subset(q,run)
        x,y=zip(*qwen_bands(rows))
        a.plot(x,y,label=label,color=color,marker=marker,markersize=5,linewidth=2)
        fixed=[r for r in rows if 'vision' not in r['case']]
        b.scatter([float(r['replay_elapsed_s'])/60 for r in fixed],[decode([r]) for r in fixed],
                  color=color,marker=marker,s=24,alpha=.84)
    for ax in (a,b):
        ax.set_ylabel('Decode (tokens/s)');ax.set_ylim(0,100);ax.yaxis.set_major_locator(MultipleLocator(20))
    depth(a);b.set_xlabel('Minutes since the first request started');b.set_xlim(0,14)
    save(fig,a,'qwen-decode.png','Three 384-token probes per band. The endpoint is one 255-token answer.\nIndividual answers appear at their completion times below. The clock starts after model loading.')
    fig,(a,b)=setup('DeepSeek across a 262K-token window',
                    'Five growing requests per recipe  ·  one slot  ·  256 generated tokens per request')
    ds=read('deepseek-window.csv')
    for run,label,color,marker in [('original','Original',gray,'o'),('prefill','Prefill optimized',amber,'s'),
                                  ('performance','Performance Lab',teal,'^')]:
        rows=[r for r in subset(ds,run) if r['case'].startswith('step-')]
        x=[int(r['context_tokens']) for r in rows]
        for ax,fn in [(a,prefill),(b,decode)]:
            ax.plot(x,[fn([r]) for r in rows],label=label,color=color,marker=marker,linewidth=2,markersize=5)
    a.set_ylabel('Fresh prompt tokens/s');a.set_ylim(0,500)
    b.set_ylabel('Decode (tokens/s)');b.set_ylim(0,42)
    for ax in (a,b):depth(ax)
    save(fig,a,'deepseek-window.png','Prefill counts only newly evaluated tokens. The last extension reuses part of the prompt.\nThe separate fully cold 261,872-token test is reported in the results table.')
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    fig.subplots_adjust(left=.12, right=.97, top=.69, bottom=.26)
    fig.text(.08,.91,'Decode over hours of actual project work',fontsize=20,fontweight='bold')
    fig.text(.08,.83,'Two separate single-user runs on the same machine, before DeepSeek tuning',fontsize=11)
    sessions = read('production-sessions.csv')
    for family, color, marker in [('Qwen',teal,'o'), ('DeepSeek',gray,'s')]:
        bins = session_hours(sessions, family)
        ax.plot([h for h, _, _ in bins], [rate for _, _, rate in bins], color=color, marker=marker,
                label=family, linewidth=2)
    ax.set(xlabel='Hour of the session', ylabel='Pooled decode (tokens/s)', ylim=(0,60), xticks=range(1,11))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dce5e5',linewidth=.8)
    ax.legend(loc='lower right', frameon=False, ncol=2)
    fig.text(.08,.065,'Each point pools completed requests in that hour. Each final bin is a partial hour.\nOutput content, context and cache reuse varied during these sessions.',fontsize=9,color='#425760')
    fig.savefig(ROOT/'figures'/'production-decode.png',dpi=170)
    plt.close(fig)

if __name__ == '__main__':
    from plot_qwen_draft_depth import make
    main()
    make(ROOT/'data', ROOT/'figures')
