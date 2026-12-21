"""Reproduce WMS figures and tables from the archived five-seed evaluation."""
from pathlib import Path
import argparse, hashlib, itertools, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from figure_style import STYLE, NEUTRAL

ROOT = Path(__file__).resolve().parents[1]
WMS_DATA = ROOT / 'footwear' / 'results' / 'five_seed_archive'
METHODS = ['chord_mappo','entity_mappo','graph_mappo','plato_faithful','rolling_horizon']
SEEDS = [1,45,789,2027,4096]
NAMES = ['CHORD–CAHR','Entity-MAPPO','Graph-MAPPO','PLATO-faithful','Rolling-horizon MILP']
METRICS = {
 'reward': ('Episode return','回合回报',True,1.,3),
 'completion_fraction': ('Task completion (\\%)','任务完成比例（\\%）',True,100.,3),
 'all_completed': ('Complete waves (\\%)','完整波次完成率（\\%）',True,100.,3),
 'capped_makespan_steps': ('Capped wave time (steps)','截断波次结束时间（步）',False,1.,2),
 'throughput_per_100_steps': ('Throughput (units/100 steps)','吞吐量（件/100步）',True,1.,3),
 'restricted_mean_flow_steps': ('Restricted mean flow time (steps)','截断平均单件流程时间（步）',False,1.,2),
 'travel_grid_steps': ('Travel (cells/wave)','总行走距离（格/波次）',False,1.,2),
 'contentions': ('Rejected duplicate proposals/wave','派单冲突（次/波次）',False,1.,2),
}

REPORTED_METRICS = {k: v for k, v in METRICS.items() if k not in {'restricted_mean_flow_steps', 'travel_grid_steps'}}

def exact_ci(values):
    a=np.asarray(values,float)
    ix=np.array(list(itertools.product(range(len(a)),repeat=len(a))))
    return np.quantile(a[ix].mean(axis=1),[.025,.975])

def aggregate(tables_output=None):
    df=pd.read_csv(WMS_DATA/'episodes_5seeds.csv',dtype={'wave_number':str})
    features=pd.read_csv(WMS_DATA/'wave_input_strata.csv',dtype={'wave_number':str})
    assert len(df)==23688 and df.wave_number.nunique()==1128
    assert set(df.method)==set(METHODS)
    assert set(df.loc[df.method!='rolling_horizon','training_seed'])==set(SEEDS)
    features=features.drop_duplicates('wave_number').set_index('wave_number')
    joined=df.join(features[['month','task_size_group','depot_distance_group']],on='wave_number',validate='many_to_one')
    assert not joined[['month','task_size_group','depot_distance_group']].isna().any().any()
    results=[]; seed_rows=[]
    for dim in ['all','month','task_size_group','depot_distance_group']:
        groups=[('all',joined)] if dim=='all' else joined.groupby(dim,sort=True)
        for level,part in groups:
            for method in METHODS:
                a=part.loc[part.method==method]
                if method=='rolling_horizon':
                    samples=[(None,a)]
                else:
                    samples=list(a.groupby('training_seed',sort=True))
                    assert [int(s) for s,_ in samples]==sorted(SEEDS)
                for metric in METRICS:
                    values=[]
                    for seed,g in samples:
                        v=float(g[metric].mean()); values.append(v)
                        seed_rows.append(dict(dimension=dim,stratum=level,method=method,training_seed=seed,metric=metric,mean=v,waves=len(g)))
                    ci=exact_ci(values) if len(values)>1 else [np.nan,np.nan]
                    results.append(dict(dimension=dim,stratum=level,method=method,metric=metric,mean=float(np.mean(values)),seed_sd=float(np.std(values,ddof=1)) if len(values)>1 else np.nan,ci95_low=ci[0],ci95_high=ci[1],waves=a.wave_number.nunique()))
    summary=pd.DataFrame(results); seed=pd.DataFrame(seed_rows)
    archived=pd.read_csv(WMS_DATA/'stratified_summary.csv')
    merged=summary.merge(archived,on=['dimension','stratum','method','metric'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(merged)==len(summary)==360
    for c in ['mean','seed_sd','ci95_low','ci95_high']:
        assert np.allclose(merged[c+'_new'],merged[c+'_old'],rtol=1e-10,atol=1e-10,equal_nan=True),c
    out=Path(tables_output) if tables_output is not None else ROOT/'figs/wms/tables';out.mkdir(parents=True,exist_ok=True)
    summary.to_csv(out/'verified_summary.csv',index=False)
    seed.to_csv(out/'verified_seed_means.csv',index=False)
    return summary,seed,out

def cell_ranking(values,higher):
    unique=sorted(set(values),reverse=higher)
    return [unique.index(x)+1 for x in values]

def tex_tables(summary,seed,out,lang):
    zh=lang=='zh'
    lookup=summary.set_index(['dimension','stratum','method','metric']).sort_index()
    header='指标' if zh else 'Metric'
    cols=['CHORD--CAHR','Entity-MAPPO','Graph-MAPPO','PLATO-faithful','MILP']
    lines=[r'\begin{tabular}{lrrrrr}',r'\toprule',header+' & '+' & '.join(cols)+r' \\',r'\midrule']
    for metric,(en,cn,high,mult,digits) in REPORTED_METRICS.items():
        rs=[lookup.loc[('all','all',m,metric)] for m in METHODS]
        ranks=cell_ranking([float(r['mean']) for r in rs],high)
        cells=[]
        for r,rank,m in zip(rs,ranks,METHODS):
            mean=f'{r["mean"]*mult:.{digits}f}'
            mean=(r'\mathbf{'+mean+'}') if rank==1 else (r'\underline{'+mean+'}') if rank==2 else mean
            sd='' if m=='rolling_horizon' else rf'\,\pm\,{r["seed_sd"]*mult:.{digits}f}'
            cells.append('$'+mean+sd+'$')
        arrow=r'$\uparrow$' if high else r'$\downarrow$'
        lines.append((cn if zh else en)+' '+arrow+' & '+' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (out/f'wms_overall_{lang}.tex').write_text('\n'.join(lines)+'\n')
    sl=seed.loc[seed.dimension=='all'].pivot(index=['method','training_seed'],columns='metric',values='mean')
    lines=[r'\begin{tabular}{llrrr}',r'\toprule',(r'种子 & 方法 & 回报 $\uparrow$ & 波次时间 $\downarrow$ & 吞吐量 $\uparrow$' if zh else r'Seed & Method & Return $\uparrow$ & Wave time $\downarrow$ & Throughput $\uparrow$')+r' \\',r'\midrule']
    for s in SEEDS:
        if s != SEEDS[0]: lines.append(r'\midrule')
        for m in METHODS[:-1]:
            r=sl.loc[m,float(s)]
            cells=[]
            for metric,digits,high in [('reward',3,True),('capped_makespan_steps',2,False),('throughput_per_100_steps',3,True)]:
                values=[float(sl.loc[(other,float(s)),metric]) for other in METHODS[:-1]]
                rank=cell_ranking(values,high)[METHODS.index(m)]
                val=f'{r[metric]:.{digits}f}'
                if rank==1: val=r'\textbf{'+val+'}'
                elif rank==2: val=r'\underline{'+val+'}'
                cells.append(val)
            lines.append(f'{s} & {NAMES[METHODS.index(m)].replace("–","--")} & '+' & '.join(cells)+r' \\')
    r=lookup.loc[('all','all','rolling_horizon')]
    lines.append(r'\midrule')
    lines.append(('-- & MILP & %.3f & %.2f & %.3f'%(r.loc['reward','mean'],r.loc['capped_makespan_steps','mean'],r.loc['throughput_per_100_steps','mean']))+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (out/f'wms_seeds_{lang}.tex').write_text('\n'.join(lines)+'\n')

def style(lang):
    fonts=['DejaVu Sans']
    if lang=='zh':
        available={x.name for x in font_manager.fontManager.ttflist}
        chinese=next((x for x in ['Droid Sans Fallback','Noto Sans CJK SC','Microsoft YaHei','SimHei'] if x in available),None)
        if chinese is None: raise RuntimeError('An installed CJK font is required.')
        fonts.append(chinese)
    plt.rcParams.update({'font.family':fonts,'font.size':9,'axes.labelsize':10,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':NEUTRAL['axis'],'text.color':NEUTRAL['text'],'axes.labelcolor':NEUTRAL['text'],'axes.axisbelow':True,'grid.color':NEUTRAL['grid'],'grid.linewidth':.55,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.bbox':None})

def save(fig,name,output,manifest,records):
    fig.canvas.draw()
    for ax in fig.axes:
        visible_ticks=[]
        for axis,limits in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
            visible_ticks.extend(t.label1 for t in axis.get_major_ticks() if min(limits)<=t.get_loc()<=max(limits))
        for obj in [ax.xaxis.label,ax.yaxis.label,*visible_ticks]:
            if not obj.get_visible() or not obj.get_text():continue
            b=obj.get_window_extent(fig.canvas.get_renderer())
            if b.x0<-.5 or b.y0<-.5 or b.x1>fig.bbox.width+.5 or b.y1>fig.bbox.height+.5:
                raise ValueError(f'{name}: clipped text {obj.get_text()!r}: {b.bounds}')
    for ext in ['pdf','png']:
        fig.savefig(output/(name+'.'+ext),dpi=400,facecolor='white',bbox_inches=None)
    manifest[name]={'width_inches':float(fig.get_figwidth()),'height_inches':float(fig.get_figheight()),'axes':[list(a.get_position().bounds) for a in fig.axes],'records':records}
    plt.close(fig)

def figures(summary,seed,output,lang):
    style(lang);zh=lang=='zh'; manifest={}
    fields=['capped_makespan_steps','throughput_per_100_steps']
    ylabels_en=['Wave end time (steps) ↓','Throughput (units / 100 steps) ↑']
    ylabels_zh=['波次结束时间（步）↓','吞吐量（件 / 100 步）↑']
    labels=ylabels_zh if zh else ylabels_en
    for k,metric in enumerate(fields):
        fig=plt.figure(figsize=(4.0,3.1));ax=fig.add_axes([.20,.32,.75,.61]);ax.grid(axis='y')
        rec=[]
        for i,m in enumerate(METHODS):
            r=summary.query('dimension == "all" and method == @m and metric == @metric').iloc[0]
            c,mk,_=STYLE[m]
            vals=seed.query('dimension == "all" and method == @m and metric == @metric')['mean'].to_numpy()
            if m!='rolling_horizon':
                ax.scatter(i+np.linspace(-.10,.10,len(vals)),vals,c=c,s=17,marker=mk,alpha=.38,zorder=3)
                ax.errorbar(i,r['mean'],yerr=[[r['mean']-r.ci95_low],[r.ci95_high-r['mean']]],color=c,fmt=mk,markersize=6,capsize=4,elinewidth=1.4,zorder=4)
            else:ax.scatter(i,r['mean'],color=c,marker=mk,s=44,zorder=4)
            rec.append(dict(method=m,mean=float(r['mean']),seed_values=vals.tolist()))
        ax.set_xticks(range(5),['CHORD–\nCAHR','Entity-\nMAPPO','Graph-\nMAPPO','PLATO-\nfaithful','MILP'])
        ax.set_ylabel(labels[k]);ax.set_xlim(-.45,4.45)
        allvals=seed.query('dimension == "all" and metric == @metric')['mean'].to_numpy()
        span=max(float(np.ptp(allvals)),1.0); ax.set_ylim(float(allvals.min())-.12*span,float(allvals.max())+.16*span)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        save(fig,f'Figure_10{chr(65+k)}',output,manifest,rec)
    # A single joint plot: horizontal = wave time; vertical = mean wave throughput.
    # Marginal intervals are not a joint confidence region or a Pareto frontier.
    fig, axes=plt.subplots(1,3,figsize=(8.0,3.35))
    fig.subplots_adjust(left=.085,right=.985,bottom=.22,top=.98,wspace=.37)
    records=[]
    for ax,g,n in zip(axes,['1-10','11-20','21-30'],[30,30,1068]):
        ax.grid(); points=[]
        for m in METHODS:
            rs=[summary.query('dimension == "task_size_group" and stratum == @g and method == @m and metric == @metric').iloc[0] for metric in fields]
            x,y=[float(r['mean']) for r in rs];c,mk,_=STYLE[m]
            paired=seed.query('dimension == "task_size_group" and stratum == @g and method == @m').pivot(index='training_seed',columns='metric',values='mean') if m!='rolling_horizon' else None
            if paired is not None:
                ax.scatter(paired[fields[0]],paired[fields[1]],color=c,marker=mk,s=15,alpha=.3,zorder=3)
                ax.errorbar(x,y,xerr=[[x-rs[0].ci95_low],[rs[0].ci95_high-x]],yerr=[[y-rs[1].ci95_low],[rs[1].ci95_high-y]],fmt=mk,color=c,markersize=5.5,capsize=2.5,elinewidth=1,zorder=4)
                points.extend(zip(paired[fields[0]],paired[fields[1]]))
                points.extend([(rs[0].ci95_low,rs[1].ci95_low),(rs[0].ci95_high,rs[1].ci95_high)])
            else:
                ax.scatter(x,y,color=c,marker=mk,s=44,zorder=4)
            points.append((x,y))
            records.append(dict(dimension='task_size_group',stratum=g,method=m,waves=n,x_mean=x,y_mean=y,x_ci=[float(rs[0].ci95_low),float(rs[0].ci95_high)] if paired is not None else None,y_ci=[float(rs[1].ci95_low),float(rs[1].ci95_high)] if paired is not None else None,seed_points=paired[[fields[0],fields[1]]].to_dict('index') if paired is not None else None))
        points=np.asarray(points);xmin,ymin=points.min(axis=0);xmax,ymax=points.max(axis=0)
        dx=max(xmax-xmin,1);dy=max(ymax-ymin,.1)
        ax.set_xlim(xmin-.15*dx,xmax+.15*dx);ax.set_ylim(ymin-.18*dy,ymax+.32*dy)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4));ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        group=g.replace('-','–')+(' 件任务' if zh else ' tasks')+f' (n={n:,})'
        ax.text(.04,.97,group,transform=ax.transAxes,va='top',fontsize=8.5)
        ax.set_xlabel('波次结束时间（步）↓' if zh else 'Wave end time (steps) ↓',fontsize=9)
    axes[0].set_ylabel(labels[1],fontsize=9)
    save(fig,'Figure_11A',output,manifest,records)
    dim='depot_distance_group';groups=['near','middle','far']
    ticks=['近程\n(n=413)','中程\n(n=388)','远程\n(n=327)'] if zh else ['Near\n(n=413)','Middle\n(n=388)','Far\n(n=327)']
    for k,metric in enumerate(fields):
        fig=plt.figure(figsize=(4.0,3.1));ax=fig.add_axes([.20,.32,.75,.61]);ax.grid(axis='y');records=[]
        for i,m in enumerate(METHODS):
            c,mk,_=STYLE[m]
            for j,g in enumerate(groups):
                r=summary.query('dimension == @dim and stratum == @g and method == @m and metric == @metric').iloc[0]
                x=j+(i-2)*.13
                if m=='rolling_horizon':ax.plot(x,r['mean'],marker=mk,color=c,markersize=5,linestyle='none')
                else:ax.errorbar(x,r['mean'],yerr=[[r['mean']-r.ci95_low],[r.ci95_high-r['mean']]],color=c,fmt=mk,markersize=4,capsize=2,elinewidth=1)
                records.append(dict(dimension=dim,stratum=g,method=m,mean=float(r['mean'])))
        ax.set_xticks(range(3),ticks);ax.set_xlim(-.55,2.55);ax.set_ylabel(labels[k])
        ax.set_xlabel('平均取货点至交付点距离分组' if zh else 'Mean pickup-to-depot distance group',fontsize=9)
        upper=summary.query('dimension == @dim and metric == @metric')[['mean','ci95_high']].max().max()
        ax.set_ylim(0,upper*1.12);ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        save(fig,f'Figure_11{chr(67+k)}',output,manifest,records)
    fig=plt.figure(figsize=(8.0,.85));ax=fig.add_axes([0,0,1,1]);ax.axis('off')
    handles=[Line2D([],[],color=STYLE[m][0],marker=STYLE[m][1],linestyle='none',markersize=5,label=('滚动时域 MILP' if zh and m=='rolling_horizon' else NAMES[i])) for i,m in enumerate(METHODS)]
    ax.legend(handles=handles,loc='center',ncol=3,frameon=False,columnspacing=1.5)
    save(fig,'Figure_11L',output,manifest,{'methods':METHODS})
    datafile=WMS_DATA/'episodes_5seeds.csv'
    record={'language':lang,'palette':STYLE,'seed_unit':'independently trained policy; 1128 fixed waves averaged within seed','interval':'exact percentile bootstrap of five seed means (all 5^5 ordered resamples), conditional on the fixed wave set','fixed_comparator':'MILP evaluated once on 1128 waves; no artificial seed replication or CI','subgroups':'exploratory; tasks: 1-10, 11-20, 21-30; distance cutpoints 32.791666666667 and 44.166666666667 from training-period inputs','data_sha256':hashlib.sha256(datafile.read_bytes()).hexdigest(),'figures':manifest}
    (output/'wms_figure_manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lang', choices=['en', 'zh'], default='en')
    parser.add_argument('--output', type=Path, default=ROOT / 'figs/wms')
    parser.add_argument('--tables-output', type=Path)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    summary, seeds, tables = aggregate(args.tables_output or args.output / 'tables')
    tex_tables(summary, seeds, tables, args.lang)
    figures(summary, seeds, args.output, args.lang)
    print(f'Validated 360 mean/SD/CI records; generated six {args.lang} figure files and tables in {args.output}')


if __name__ == '__main__':
    main()
