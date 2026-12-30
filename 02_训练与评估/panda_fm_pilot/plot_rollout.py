"""Draw median TCP errors and separate input-swap diagnostics after both runs."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from analyze import ROOT,SOURCE,reference,lines,path_gap_mm

reg=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
def read(p):
    return json.loads((ROOT/p).read_text())
manifest={r['plan_id']:r for r in lines(SOURCE/'manifest.jsonl')}
split=read('split.json')
test=read('test.json')
colors=['#146d91','#c65529']
ink='#132e3d'
sec='#455c6c'
fig,axes=plt.subplots(2,2,figsize=(13,8.8),dpi=145)
fig.subplots_adjust(left=.074,right=.968,bottom=.158,top=.795,wspace=.195,hspace=.57)
fig.text(.044,.93,'V-JEPA   /   机械臂从哪一拍开始偏离？',size=19,fontproperties=bold,color=ink)
fig.text(.044,.874,'上排看真实运动，按每 96 毫秒取样。下排只重算第 5 拍的模型输出，不把替换后的指令发给机械臂。',size=11,fontproperties=reg,color=sec)
for j,n in enumerate([8,32]):
    fig.text(.765+.11*j,.932,'●  '+str(n)+' 条',size=13,fontproperties=bold,color=colors[j])
for col,(ids,label) in enumerate(((split['train8'],'共同训练布局'),(test['test'],'独立测试布局'))):
    ax=axes[0,col]
    ax.set_title(label+'    /    距专家接近路径的中位数（毫米）',loc='left',size=12,fontproperties=bold,pad=10,color=ink)
    for j,n in enumerate([8,32]):
        subset='test' if col else f'train{n}'
        values=[]
        for pid in ids:
            ref=reference(pid,manifest)
            with np.load(ROOT/f'eval{n}'/subset/f'ep_{pid:05d}.npz') as f:
                values.append([path_gap_mm(p,ref['tcp'][:ref['dual']+1]) for p in f['tcp'][:11]])
        y=np.median(values,axis=0)
        ax.plot(np.arange(11),y,marker='o',ms=4.5,linewidth=2.1,color=colors[j])
        ax.text(10.21,y[-1],f'{y[-1]:.1f}',ha='left',va='center',color=colors[j],size=10,weight='bold')
    ax.set_xlim(0,11.6)
    ax.set_ylim(0,ax.get_ylim()[1]*1.045)
    ax.set_xticks(np.arange(11))
    ax.set_xlabel('从起点开始的决策拍数',fontproperties=reg,color=sec,size=10)
    ax=axes[1,col]
    anchor='val' if col else 'train8'
    label='共同验证布局' if col else '共同训练布局'
    ax.set_title(label+'    /    第 5 拍关节增量平均绝对误差（度）',loc='left',size=12,fontproperties=bold,pad=10,color=ink)
    for j,n in enumerate([8,32]):
        x=np.arange(4)+(j-.5)*.36
        data=read(f'train{n}/history_probe.json')[anchor]['mean_by_tick']
        y=[data[k][4] for k in ('AA','EA','AE','EE')]
        bars=ax.bar(x,y,.33,color=colors[j])
        ax.bar_label(bars,fmt='%.3f',padding=4,size=9,color=colors[j],weight='bold')
    ax.set_xticks(np.arange(4),['自主输入','只换画面','只换本体历史','两者都换'],fontproperties=reg)
    ax.set_ylim(0,ax.get_ylim()[1]*1.135)
for ax in axes.flat:
    ax.tick_params(axis='both',which='both',length=0,labelsize=10,pad=6,colors=sec)
    ax.grid(axis='y',lw=.62,color='#d6e1e3')
    ax.set_axisbelow(True)
    ax.spines[['right','left','top']].set_visible(False)
    ax.spines['bottom'].set_color('#b0c1c8')
fig.text(.048,.075,'上排每组 8 场，按三维最近点计算，允许两条轨迹进度不同。左右纵轴量程不同。',size=10,fontproperties=reg,color=sec)
fig.text(.048,.038,'下排每组 8 场。替换用同一时刻的专家记录，本体历史包括关节、开度、压力和上次指令。交叉输入用于分析敏感性。',size=10,fontproperties=reg,color=sec)
fig.savefig(ROOT/'早期偏移与输入对照.png')
