"""Render only measured, same-shape attention main-kernel MFUs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from cases import MODEL_K, PREFILL_Q, historical, near

INK = '#1b303d'
MUTED = '#496171'
GRID = '#dce4e7'
TEAL = '#006d78'
RUST = '#ae472b'
PAPER = '#ffffff'
IMPL = {'qsfa': ('QSFA', TEAL, '-'), 'ascendc': ('CANN AscendC', RUST, (0, (4, 2)))}
CMP = LinearSegmentedColormap.from_list('mfu', ['#f4f4f0','#deeadc','#aed3c0','#71b4a2','#318885','#175f70','#143c52'])
NORM = Normalize(0, 100)
K = 1024


def setup():
    for font in ('msyh.ttc', 'msyhbd.ttc'):
        path = Path('C:/Windows/Fonts') / font
        if path.is_file():
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
                         'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,
                         'axes.spines.left':False, 'axes.edgecolor':'#a7b6bc','text.color':INK,'axes.labelcolor':MUTED,
                         'xtick.color':MUTED,'ytick.color':MUTED,'axes.titlesize':11,'font.size':10,
                         'figure.facecolor':PAPER,'axes.facecolor':PAPER,'savefig.facecolor':PAPER})


def load(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    data = {}
    for row in rows:
        if row.get('original_grid') == '0':
            continue
        key = tuple(int(row[k]) for k in ('B','S1','S2'))
        pair = {impl: float(row[f'{impl}_main_mfu_pct']) for impl in IMPL}
        assert all(0 < val <= 100 for val in pair.values())
        pair['variable'] = {impl for impl in IMPL if float(row[f'{impl}_main_iqr_pct']) > 10}
        data[key] = pair
    assert len(data) == 921 and set(data) == set.union(*historical()) | near()
    return data


def length(tokens):
    return '1M' if tokens == 1048576 else f'{tokens // K}K'


def header(fig, phase, count):
    fig.text(.060,.972,f'{phase}  |  Attention 主核 MFU',va='top',fontsize=24,weight='bold')
    fig.text(.061,.927,f'Ascend 950DT    /    {count} 个不同形状    /    同卡、同输入配对    /    按形状取热测中位数',
             va='top',fontsize=10.5,color=MUTED)
    handles = [Line2D([], [], color=color, linewidth=2.4, ls=style, label=label) for label,color,style in IMPL.values()]
    handles.append(Line2D([], [], color='#788b92', linewidth=1.25, ls=':',label='90% MFU'))
    if phase in ('Prefill','Decode'):
        handles.append(Line2D([], [], ls='none', marker='D', markersize=4.7, markerfacecolor='none',
                              markeredgecolor=INK, label='相对 IQR > 10%'))
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.973,.966),ncol=len(handles),frameon=False,
               fontsize=9.7,columnspacing=1.25,handlelength=2.4,handletextpad=.45)


def section(fig,y,title,note,note_x):
    fig.text(.060,y,title,fontsize=13.7,weight='bold',va='center')
    fig.text(note_x,y,note,fontsize=9.7,color=MUTED,va='center')


def curve_axes(ax,data,shapes,scale,title,left=False):
    x=[s[2]//K for s in shapes]
    for impl, (_,color,style) in IMPL.items():
        ax.plot(x,[data[s][impl] for s in shapes],color=color,ls=style,lw=1.7,marker='o',
                markersize=2 if scale=='dense' else 3.5,markeredgewidth=0,zorder=4)
        flagged = [s for s in shapes if impl in data[s]['variable']]
        if flagged:
            ax.scatter([s[2]//K for s in flagged],[data[s][impl] for s in flagged],marker='D',
                       s=22,facecolors=PAPER,edgecolors=color,linewidths=1.2,zorder=5)
    ax.set_title(title,fontsize=10.6,weight='bold',pad=5)
    ax.set_ylim(0,100)
    ax.set_yticks([0,25,50,75,100]); ax.set_axisbelow(True)
    ax.grid(axis='y',linewidth=.7,color=GRID)
    ax.axhline(90,ls=':',lw=1.12,color='#788b92',zorder=2)
    ax.tick_params(length=0,pad=3,labelsize=8.6)
    if left:
        ax.set_ylabel('主核 MFU (%)',fontsize=9.2,labelpad=5)
    if scale=='dense':
        ticks=[1,32,64,96,128]; ax.set_xlim(-2,131)
    elif scale=='near':
        ticks=[512,640,768,896,1024]; ax.set_xlim(496,1040)
    else:
        ticks=[1,4,16,64,256,1024]; ax.set_xscale('log',base=2); ax.set_xlim(.89,1170)
    ax.set_xticks(ticks,[length(t*K) for t in ticks])


def heat(ax, values):
    ax.imshow(values,cmap=CMP,norm=NORM,origin='upper',aspect='auto',interpolation='nearest')
    ny,nx=values.shape
    ax.set_xticks(np.arange(nx+1)-.5,minor=True)
    ax.set_yticks(np.arange(ny+1)-.5,minor=True)
    ax.grid(which='minor',color='white',alpha=.6,lw=.4)
    ax.tick_params(which='both',length=0,labelsize=8.4,pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)


def footer(fig):
    fig.text(.06,.041,'热图色标  ·  主核 MFU (%)',va='center',fontsize=9.2,weight='bold')
    bar=fig.colorbar(ScalarMappable(norm=NORM,cmap=CMP),cax=fig.add_axes([.220,.035,.19,.011]),
                     orientation='horizontal',ticks=[0,25,50,75,100])
    bar.outline.set_visible(False); bar.ax.tick_params(length=0,labelsize=7.7,pad=2)
    fig.text(.97,.040,'1K = 1,024 tokens     /     1M = 1,048,576 tokens     /     BF16 峰值 432 TFLOP/s',
             ha='right',va='center',fontsize=9,color=MUTED)


def focused_panel(fig, csv_path):
    with csv_path.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    cases={(int(r['B']),int(r['S1']),int(r['S2'])):r for r in rows}
    assert len(cases)==len(rows)==35
    physical={r['physical_card'] for r in rows}
    assert len(physical)==1
    section(fig,.887,'长 Prefill 的页表边界',f'卡 {physical.pop()} 同卡采样  ·  B = 20，横轴等距展示 14 个 S2 长度',.267)
    for j, span in enumerate((4096,8192)):
        lengths=sorted(k for b,s,k in cases if b==20 and s==span)
        ax=fig.add_axes([[.078,.552][j],.274,.416,.465]); xs=list(range(len(lengths)))
        for impl,(_,color,style) in IMPL.items():
            ys=[float(cases[20,span,k][f'{impl}_main_mfu_pct']) for k in lengths]
            ax.plot(xs,ys,color=color,ls=style,lw=1.8,marker='o',markersize=3,markeredgewidth=0)
            flagged=[i for i,k in enumerate(lengths) if float(cases[20,span,k][f'{impl}_main_iqr_pct'])>10]
            ax.scatter(flagged,[ys[i] for i in flagged],marker='D',s=24,facecolors='white',edgecolors=color,zorder=5)
        def label(k):
            return f'{k//1024}K\n+{k%1024}' if k%1024 else length(k)
        ax.set_xticks(xs,[label(k) for k in lengths],fontsize=7.5)
        ax.set_xticks([],minor=True); ax.set_xlim(-.35,len(xs)-.65)
        ax.set_ylim(30,96);ax.set_yticks([30,50,70,90]);ax.axhline(90,ls=':',lw=1.1,color='#788b92')
        ax.set_title(f'B = 20   ·   S1 = {length(span)}',fontsize=10.6,weight='bold',pad=6)
        ax.grid(axis='y',linewidth=.7,color=GRID);ax.tick_params(length=0,pad=3,labelsize=7.9)
        if j==0:ax.set_ylabel('主核 MFU (%)',fontsize=9.2)
        b=15 if span==4096 else 8
        item=cases[b,span,131072]
        fig.text([.078,.552][j],.091,
                 f'128K 补充点   ·   B={b}   QSFA {float(item["qsfa_main_mfu_pct"]):.2f}%   /   AscendC {float(item["ascendc_main_mfu_pct"]):.2f}%',
                 fontsize=8.8,color=MUTED)


def prefill(data,dest,context):
    dense,_,_=historical()
    canvas=plt.figure(figsize=(14.6,14.8))
    layout=canvas.add_gridspec(2,1,height_ratios=(11.5,3.3),hspace=0,left=0,right=1,top=1,bottom=0)
    fig=canvas.add_subfigure(layout[0])
    detail=canvas.add_subfigure(layout[1])
    header(fig,'Prefill',sum(q!=6 for _,q,_ in data)+18)
    section(fig,.874,'B = 1 的 S2 扫描','384 个形状  ·  横轴为 S2，1K 至 128K，步长 1K',.241)
    lefts=(.078,.389,.700); width=.269
    for j,q in enumerate(PREFILL_Q):
        ax=fig.add_axes([lefts[j],.676,width,.146])
        curve_axes(ax,data,sorted((s for s in dense if s[1]==q),key=lambda s:s[2]),'dense',f'S1 = {length(q)}',j==0)
    section(fig,.612,'多 batch 模型场景','240 个形状  ·  横轴为 batch，纵轴为 S2  ·  白点表示主核 MFU ≥ 90%',.253)
    for j,q in enumerate(PREFILL_Q):
        for i,(impl,(label,_,_)) in enumerate(IMPL.items()):
            ax=fig.add_axes([lefts[j],(.489,.382)[i],width,.068])
            values=np.array([[data[b,q,k][impl] for b in range(1,21)] for k in MODEL_K]); heat(ax,values)
            ij=np.argwhere(values>=90)
            if len(ij):
                ax.scatter(ij[:,1],ij[:,0],c='white',s=10,edgecolors='none')
            unstable = [(b-1,iy) for iy,k in enumerate(MODEL_K) for b in range(1,21) if impl in data[b,q,k]['variable']]
            if unstable:
                xs,ys=zip(*unstable)
                ax.scatter(xs,ys,marker='D',s=17,facecolors='none',edgecolors='white',linewidths=2.2)
                ax.scatter(xs,ys,marker='D',s=17,facecolors='none',edgecolors=INK,linewidths=.8)
            ax.set_yticks(range(4),[length(k) for k in MODEL_K]); ax.set_xticks([0,4,9,14,19],['1','5','10','15','20'])
            ax.tick_params(axis='x',labelbottom=(i==1))
            ax.set_title(f'{label}   ·   S1 = {length(q)}',fontsize=10.3,pad=3.2)
    section(fig,.316,'512K 至 1M 的长 S2','36 个形状  ·  横轴为 S2，步长 64K  ·  每条曲线 9 个实测点',.267)
    for j,(b,q) in enumerate(((1,8192),(8,8192),(20,8192),(20,4096))):
        shapes=sorted((s for s in near() if s[:2]==(b,q)),key=lambda s:s[2]); assert len(shapes)==9
        ax=fig.add_axes([[.078,.312,.546,.780][j],.109,.187,.146])
        curve_axes(ax,data,shapes,'near',f'B = {b}   ·   S1 = {length(q)}',j==0)
    footer(fig)
    focused_panel(detail,context)
    canvas.savefig(dest/'prefill-mfu.png',dpi=155,metadata={'Title':'Prefill – Attention 主核 MFU'})
    plt.close(canvas)


def decode(data,dest):
    _,base,model=historical()
    cases=base | {s for s in model if s[1]==6}
    lengths=sorted({s[2] for s in cases})
    assert len(lengths)==13 and len(cases)==260
    assert set(cases)=={(b,6,k) for b in range(1,21) for k in lengths}
    fig=plt.figure(figsize=(14.6,11.5))
    header(fig,'Decode',sum(q==6 for _,q,_ in data))
    section(fig,.874,'代表 batch 的 S2 扫描','S1 = 6  ·  每条曲线 13 个实测长度  ·  横轴为 S2，采用对数刻度',.274)
    for j,b in enumerate((1,8,20)):
        ax=fig.add_axes([[.078,.389,.700][j],.681,.269,.141])
        curve_axes(ax,data,[(b,6,k) for k in lengths],'log',f'B = {b}',j==0)
    section(fig,.622,'B = 1 至 20 的模型与 S2 扫描','260 个形状  ·  横轴为 S2，纵轴为 batch  ·  两种实现共用色标',.338)
    for j,(impl,(label,_,_)) in enumerate(IMPL.items()):
        ax=fig.add_axes([[.078,.551][j],.365,.418,.200])
        values=np.array([[data[b,6,k][impl] for k in lengths] for b in range(1,21)]); heat(ax,values)
        flagged=[(x,b-1) for b in range(1,21) for x,k in enumerate(lengths) if impl in data[b,6,k]['variable']]
        if flagged:
            xx,yy=zip(*flagged);ax.scatter(xx,yy,marker='D',s=18,facecolors='none',edgecolors='white',linewidths=2.2)
            ax.scatter(xx,yy,marker='D',s=18,facecolors='none',edgecolors=INK,linewidths=.85)
        ax.set_xticks(range(len(lengths)),[length(k) for k in lengths]); ax.tick_params(axis='x',labelsize=8.1)
        ax.set_yticks([0,4,9,14,19],['1','5','10','15','20']); ax.set_ylabel('Batch (B)',fontsize=9.2,labelpad=6)
        ax.set_title(label,fontsize=11,pad=4,weight='bold')
    section(fig,.307,'512K 至 1M 的长 S2','18 个形状  ·  B = 1、16  ·  横轴为 S2，步长 64K',.267)
    for j,b in enumerate((1,16)):
        shapes=sorted((s for s in near() if s[:2]==(b,6)),key=lambda s:s[2]); assert len(shapes)==9
        ax=fig.add_axes([[.078,.551][j],.109,.418,.140]); curve_axes(ax,data,shapes,'near',f'B = {b}   ·   S1 = 6',j==0)
    footer(fig)
    fig.savefig(dest/'decode-mfu.png',dpi=155,metadata={'Title':'Decode – Attention 主核 MFU'})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--context',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    setup(); data=load(args.csv); prefill(data,args.output,args.context); decode(data,args.output)
