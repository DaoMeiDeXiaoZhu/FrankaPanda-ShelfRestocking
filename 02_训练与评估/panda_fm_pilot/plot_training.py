"""Rebuild the small-run diagnostic chart from the two metric logs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.font_manager import FontProperties

out=Path(__file__).resolve().parents[2]/'04_训练结果/FM小样本_20261230'
reg=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
fig,axes=plt.subplots(2,2,figsize=(13,8.2),dpi=150)
ink='#132e3d'
fig.subplots_adjust(left=.08,right=.97,bottom=.135,top=.815,wspace=.19,hspace=.42)
fig.text(.05,.935,'V-JEPA 小样本训练   /   专家状态下的验证表现',size=19,fontproperties=bold,color=ink)
fig.text(.05,.875,'冻结 ViT-g     ·     56.06M Flow Matching     ·     共同验证 8 场     ·     指标不代表自主取放成功率',size=11,fontproperties=reg,color='#425769')
colors=['#146d91','#c65529']
for j,n in enumerate([8,32]):
    dest=out/f'train{n}'
    cfg=json.loads((dest/'config.json').read_text())
    hist=[json.loads(r) for r in (dest/'metrics.jsonl').read_text().splitlines()]
    assert hist[-1]['step']==cfg['steps']
    best=hist[-1]['best_step']
    fig.text(.765+.11*j,.937,'●  '+str(n)+' 条',size=13,fontproperties=bold,color=colors[j])
    for k,(ax,key,title) in enumerate(zip(axes.flat,
                    ['fm','val_q_deg','val_contact_xy_mm','val_contact_g'],
                    ['训练流速度损失','验证集关节平均绝对误差（度）','接触及复握窗口的末端目标水平误差（毫米）','接触及复握窗口的夹爪命令绝对误差（0–1）'])):
        pts=np.array([(r['step']*cfg['bs']/cfg['train_blocks'],r[key],r['step']) for r in hist if key in r])
        pts=pts[pts[:,2]>1]
        x,y,steps=pts.T
        ax.plot(x,y,lw=1.85,marker='.' if k else None,ms=7,color=colors[j])
        if k and np.any(steps==best):
            ax.scatter(x[steps==best],y[steps==best],s=49,marker='D',edgecolor='white',linewidth=1,color=colors[j],zorder=4)
        if j:
            ax.set_title(title,fontproperties=bold,fontsize=12,loc='left',color=ink,pad=9)
            ax.set_yscale('log')
            ax.set_xlim(-.3,27.5)
            ax.set_xticks(range(0,26,5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.4g}'))
            lo,hi=ax.get_ylim()
            if hi/lo<12:
                ax.set_yticks([coef*10**p for p in range(-5,3) for coef in (1,2,3,5,7) if lo<coef*10**p<hi])
            ax.tick_params(axis='both',which='both',length=0,labelsize=9,pad=6,colors='#43596d')
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.grid(axis='y',which='both',lw=.5,color='#d6e1e3')
            ax.set_axisbelow(True)
            ax.spines[['right','left','top']].set_visible(False)
            ax.spines['bottom'].set_color('#b0c1c8')
fig.text(.05,.048,'横轴为累计抽样量除以训练块总数。纵轴使用对数刻度，越低越好。菱形标出验证综合分数最佳的权重。',size=10.5,fontproperties=reg,color='#425769')
fig.savefig(out/'两组训练曲线.png')
