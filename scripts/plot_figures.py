"""图表统一绘图核心：仅读取结果，中英文共享数值、样式和固定版面。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
from figure_style import PALETTE, NEUTRAL, STYLE

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 45, 789, 2027, 4096, 8191)
MAIN = ('chord_mappo', 'plato_faithful', 'mohito_official', 'entity_mappo', 'graph_mappo', 'rolling_horizon')
ENCODERS = ('chord_mappo', 'entity_cahr', 'graph_cahr')
ABLATIONS = ('chord_mappo', 'chord_no_reservation', 'chord_capacity_factorized', 'chord_no_capacity')
CORE = ('in_distribution', 'agv_heavy_ratio', 'robot_breakdown')
APPLICATION = ('in_distribution', 'agv_heavy_ratio', 'fixed_team_dynamic_orders', 'robot_breakdown')
SCALE = ('unseen_small', 'in_distribution', 'unseen_large')
ALL_SCENARIOS = ('in_distribution', 'unseen_small', 'unseen_large', 'agv_heavy_ratio', 'fixed_team_dynamic_orders', 'robot_breakdown')
EVENTS = ('pre_breakdown', 'post_breakdown', 'post_repair')
METRICS = ('service_level', 'throughput_per_100_steps', 'deadline_miss_rate', 'mean_flow_time')
LABELS = {
    'chord_mappo': ('CHORD–CAHR', 'CHORD–CAHR'),
    'plato_faithful': ('PLATO-faithful', 'PLATO-faithful'),
    'mohito_official': ('MOHITO-512', 'MOHITO-512'),
    'entity_mappo': ('Entity-MAPPO', 'Entity-MAPPO'),
    'graph_mappo': ('Graph-MAPPO', 'Graph-MAPPO'),
    'rolling_horizon': ('Rolling-horizon MILP', '滚动时域 MILP'),
    'entity_cahr': ('Entity+CAHR', 'Entity+CAHR'),
    'graph_cahr': ('Graph+CAHR', 'Graph+CAHR'),
    'chord_no_reservation': ('Factorised, no descriptors', '分解式，不含描述子'),
    'chord_capacity_factorized': ('Factorised, with descriptors', '分解式，含描述子'),
    'chord_no_capacity': ('Reservation, no descriptors', '预留式，不含描述子'),
    'in_distribution': ('In-distribution', '分布内'),
    'agv_heavy_ratio': ('AGV-heavy', 'AGV 偏多'),
    'robot_breakdown': ('Robot\nbreakdown', '机器人故障'),
    'fixed_team_dynamic_orders': ('Dynamic\norders', '动态订单'),
    'unseen_small': ('Unseen small', '未见小规模'),
    'unseen_large': ('Unseen large', '未见大规模'),
    'pre_breakdown': ('Before\nbreakdown', '故障前'),
    'post_breakdown': ('After\nbreakdown', '故障后'),
    'post_repair': ('After\nrestoration', '恢复后'),
    'task_coalition': ('Task-coalition relation', '任务联盟关系'),
    'shared_zone': ('Shared-zone relation', '共享区域关系'),
    'service_level': ('Service level', '服务水平'),
    'throughput_per_100_steps': ('Logged throughput\n(orders / 100 counter ticks)', '记录吞吐量\n（订单数 / 100 计数步）'),
    'deadline_miss_rate': ('Deadline-miss rate', '超期率'),
    'mean_flow_time': ('Completed-order flow time\n(transitions)', '已完成订单流程时间\n（仿真转移步）'),
    'contention_per_delivery': ('Rejected duplicate proposals\nper delivery', '每次交付的重复提案拒绝数'),
}
GROUPS = ('figure3', 'figure4', 'figure5', 'figure6', 'figure7', 'figure8', 'figure9', 'appendix-b', 'appendix-d', 'appendix-j')


class Renderer:
    def __init__(self, lang, output, formats):
        self.lang, self.output, self.formats = lang, output, formats
        self.sources, self.data, self.layouts = {}, {}, {}
        output.mkdir(parents=True, exist_ok=True)
        family = 'DejaVu Sans'
        if lang == 'zh':
            available = {f.name for f in font_manager.fontManager.ttflist}
            family = next((f for f in ('Droid Sans Fallback', 'Microsoft YaHei', 'SimHei') if f in available), None)
            if family is None:
                raise RuntimeError('中文绘图需要 TrueType 中文字体，请安装 Droid Sans Fallback（如 apt install fonts-droid-fallback）或微软雅黑/黑体。')
        plt.rcdefaults()
        plt.rcParams.update({
            'font.family': ['DejaVu Sans', family], 'font.sans-serif': ['DejaVu Sans', family],
            'font.size': 8.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
            'legend.fontsize': 8, 'axes.linewidth': .65, 'axes.edgecolor': NEUTRAL['axis'],
            'text.color': NEUTRAL['text'], 'axes.labelcolor': NEUTRAL['text'],
            'xtick.color': NEUTRAL['axis'], 'ytick.color': NEUTRAL['axis'],
            'axes.spines.top': False, 'axes.spines.right': False,
            'axes.axisbelow': True, 'grid.color': NEUTRAL['grid'], 'grid.linewidth': .55,
            'lines.linewidth': 1.4, 'lines.markersize': 4.3,
            'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
            'savefig.dpi': 400, 'savefig.bbox': None, 'axes.unicode_minus': True,
        })

    def label(self, key):
        return LABELS[key][self.lang == 'zh']

    def text(self, en, zh):
        return zh if self.lang == 'zh' else en

    def track(self, path):
        path = ROOT / path
        self.sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def rows(self, path):
        with self.track(path).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    def summary(self, section):
        rows = self.rows(f'results/{section}/aggregate/aggregate_by_training_seed.csv')
        lookup = {}
        for row in rows:
            if row['metric'] not in (*METRICS, 'contention_per_delivery'):
                continue
            key = (row['scenario'], row['algorithm'], row['metric'])
            if key in lookup:
                raise ValueError(f'Duplicate aggregate: {key}')
            if int(row['n_training_seeds']) != 6 or tuple(json.loads(row['training_seeds'])) != SEEDS:
                raise ValueError(f'Unexpected training seeds: {key}')
            lookup[key] = self.triplet(row)
        return lookup

    @staticmethod
    def triplet(row, mean='mean'):
        values = tuple(float(row[k]) for k in (mean, 'ci95_low', 'ci95_high'))
        m, lo, hi = values
        if not all(np.isfinite(values)) or not lo <= m <= hi:
            raise ValueError(f'Invalid mean/CI: {row}')
        return values

    def main_summary(self):
        index = self.summary('main_comparison')
        report = json.loads(self.track('results/main_comparison/rolling_horizon/summary.json').read_text())
        for scenario, metrics in report['scenarios'].items():
            for metric, stats in metrics.items():
                # 确定性优化器只有点估计，不人为添加置信区间。
                index[scenario, 'rolling_horizon', metric] = (float(stats['mean']), None, None)
        return index

    def canvas(self, wide=False, legend=False):
        # 固定画布与轴框；禁止 tight 裁切改变左右子图的尺寸和绘图区位置。
        fig = plt.figure(figsize=(7.2 if wide else 4.0, 3.1))
        ax = fig.add_axes([.21 if not wide else .10, .25, .61 if not wide else .87, .57 if legend else .66])
        ax.grid(axis='y')
        ax.tick_params(length=3, width=.6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        return fig, ax

    def save(self, fig, name, records):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # 检查可见文字和图例是否超出画布；固定边距不可用自动裁切掩盖问题。
        outside_ticks = set()
        for ax in fig.axes:
            for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
                for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                    if not min(limits) <= tick.get_loc() <= max(limits):
                        outside_ticks.update((tick.label1, tick.label2))
        for text in fig.findobj(matplotlib.text.Text):
            if text in outside_ticks:
                continue
            if text.get_visible() and text.get_text() and text.get_in_layout():
                box = text.get_window_extent(renderer)
                if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
                    raise ValueError(f'{name}: text outside canvas: {text.get_text()!r}')
        self.data[name] = records
        self.layouts[name] = {'size_inches': list(fig.get_size_inches()), 'axes': [list(a.get_position().bounds) for a in fig.axes]}
        for ext in self.formats:
            fig.savefig(self.output / f'{name}.{ext}', bbox_inches=None)
        plt.close(fig)

    def legend(self, name, methods, mode='dot'):
        handles = []
        for m in methods:
            c, marker, line = STYLE[m]
            if mode == 'bar':
                handle = Patch(facecolor=c, edgecolor='white', label=self.label(m))
            else:
                handle = Line2D([], [], color=c, marker=None if name == 'Figure_B_1L' else marker, linestyle=line if mode == 'line' else 'none', label=self.label(m))
            handles.append(handle)
        ncol = 2 if len(methods) in (4, 6) else 3
        fig = plt.figure(figsize=(7.2, .68 if len(methods) > 3 else .36))
        fig.legend(handles=handles, loc='center', ncol=ncol, frameon=False, handlelength=2, columnspacing=1.7)
        self.save(fig, name, [])

    def ylim(self, ax, metric, vals):
        high = max(v[2] if v[2] is not None else v[0] for v in vals)
        ax.set_ylim(0, 1 if metric == 'service_level' else max(high * 1.18, .001))
        if metric == 'service_level':
            ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_ylabel(self.label(metric))

    def comparisons(self, number, scenarios, methods, metrics, mode):
        index = self.main_summary() if number in (3, 4) else self.summary('mechanism_controls' if number in (5, 6) else 'mechanism_ablations')
        for letter, metric in zip('ABCD', metrics):
            fig, ax = self.canvas()
            records = self.comparison_axis(ax, index, scenarios, methods, metric, mode)
            self.save(fig, f'Figure_{number}{letter}', records)
        self.legend(f'Figure_{number}L', methods, mode)

    def comparison_axis(self, ax, index, scenarios, methods, metric, mode):
        records, vals = [], []
        single = len(scenarios) == 1
        n = len(methods)
        for j, method in enumerate(methods):
            c, marker, line = STYLE[method]
            xs, ms, lows, highs = [], [], [], []
            for i, scenario in enumerate(scenarios):
                m, lo, hi = index[scenario, method, metric]
                x = j if single else i + (0 if mode == 'line' else (j - (n - 1)/2) * .78/n)
                records.append(dict(scenario=scenario, method=method, metric=metric, x=x, mean=m, low=lo, high=hi))
                vals.append((m, lo, hi)); xs.append(x); ms.append(m)
                lows.append(lo); highs.append(hi)
                if mode == 'bar':
                    ax.bar(x, m, width=.60 if single else .72/n, color=c, edgecolor='white', linewidth=.45, zorder=3)
                    # 零柱仍用底部短线标记，避免把结构性零误读为缺失值。
                    if m == 0:
                        ax.plot(x, 0, marker='_', markersize=6, color=c, clip_on=False, zorder=5)
                if mode != 'line':
                    if lo is not None:
                        ax.errorbar(x, m, yerr=[[m-lo], [hi-m]], fmt='none' if mode=='bar' else marker,
                                    color=c, ecolor=NEUTRAL['errorbar'] if mode=='bar' else c, capsize=2,
                                    elinewidth=.85, capthick=.8, zorder=4, markeredgecolor='white', markeredgewidth=.35)
                    elif mode == 'dot':
                        ax.plot(x, m, marker=marker, color=c, linestyle='none', zorder=4)
            if mode == 'line':
                ax.plot(xs, ms, color=c, marker=marker, linestyle=line, zorder=3)
                if all(v is not None for v in lows):
                    ax.errorbar(xs, ms, yerr=[np.array(ms)-lows, np.array(highs)-ms], fmt='none', color=c, ecolor=c, capsize=2, elinewidth=.8)
        ticks = methods if single else scenarios
        labels = [self.label(x) for x in ticks]
        if single:
            labels = [x.replace('CHORD–CAHR', 'CHORD–\nCAHR').replace('+CAHR', '+\nCAHR') for x in labels]
        elif tuple(scenarios) == SCALE and self.lang == 'en':
            # 两行场景名避免 Fig. 4 并排排版时相邻刻度文字重叠。
            labels = ['Unseen\nsmall', 'In-\ndistribution', 'Unseen\nlarge']
        elif len(scenarios) == 4:
            labels = [x.replace('In-distribution', 'In-\ndistribution').replace('AGV-heavy', 'AGV-\nheavy') for x in labels]
        ax.set_xticks(range(len(ticks)), labels)
        ax.set_xlim(-.55, len(ticks)-.45)
        self.ylim(ax, metric, vals)
        if mode == 'line':
            ax.set_xlabel(self.text('Population–load regime', '群体规模与负载情景'))
        return records

    def stress(self):
        index = self.summary('sensitivity/chord')
        specs = [('A', 'breakdown', 'service_level'), ('B', 'demand', 'service_level'), ('C', 'breakdown', 'throughput_per_100_steps'), ('D', 'demand', 'throughput_per_100_steps')]
        for letter, sweep, metric in specs:
            if sweep == 'breakdown':
                scenarios = ['breakdown_000', 'breakdown_010', 'breakdown_025', 'breakdown_040']
                xs, ticks = [0, .1, .25, .4], ['0%', '10%', '25%', '40%']
                xlabel = self.text('Configured AGV removal fraction', '设定的 AGV 移除比例')
            else:
                scenarios = ['demand_050', 'demand_100', 'demand_200', 'demand_350']
                xs, ticks = [.5, 1, 2, 3.5], ['0.5', '1.0', '2.0', '3.5']
                xlabel = self.text('Order-arrival-rate multiplier', '订单到达率倍数')
            vals = [index[s, 'chord_mappo', metric] for s in scenarios]
            ms, lo, hi = np.array(vals).T
            fig, ax = self.canvas()
            c, marker, line = STYLE['chord_mappo']
            ax.plot(xs, ms, color=c, marker=marker, linestyle=line)
            ax.fill_between(xs, lo, hi, color=c, alpha=.16, linewidth=0)
            ax.set_xticks(xs, ticks); ax.set_xlabel(xlabel)
            self.ylim(ax, metric, vals)
            self.save(fig, f'Figure_8{letter}', [dict(scenario=s, x=x, mean=m, low=l, high=h) for s,x,(m,l,h) in zip(scenarios,xs,vals)])

    def semantic_panel(self, name, filename, metric, ylabel):
        rows = self.rows('results/semantic_analysis/tables/' + filename)
        rows = [r for r in rows if metric is None or r['metric'] == metric]
        index = {(r['event'], r.get('relation', r.get('edge_type'))): r for r in rows}
        fig, ax = self.canvas(legend=True)
        records, highs = [], []
        for j, relation in enumerate(('task_coalition', 'shared_zone')):
            xs = np.arange(3) + (j-.5)*.12
            vals = [self.triplet(index[e, relation]) for e in EVENTS]
            ms, lo, hi = np.array(vals).T
            c, marker, line = STYLE[relation]
            ax.errorbar(xs, ms, yerr=[ms-lo, hi-ms], color=c, marker=marker, linestyle=line, capsize=2, elinewidth=.8, label=self.label(relation))
            highs.extend(hi)
            records.extend(dict(event=e, relation=relation, mean=m, low=l, high=h) for e,(m,l,h) in zip(EVENTS, vals))
        ax.set_xticks(range(3), [self.label(e) for e in EVENTS]); ax.set_xlim(-.35, 2.35)
        ax.set_xlabel(self.text('Resource-disruption stage', '资源扰动阶段'))
        ax.set_ylabel(ylabel); ax.set_ylim(0, max(highs)*1.18)
        ax.legend(loc='lower center', bbox_to_anchor=(.5,1.015), frameon=False, fontsize=7.5)
        self.save(fig, name, records)

    def semantic(self):
        self.semantic_panel('Figure_9A', 'table_main_semantic_sensitivity.csv', None,
                            self.text('Top-edge selection-probability\nchange |Δp|', '最大边选择概率变化 |Δp|'))
        report = json.loads(self.track('results/semantic_analysis/semantic_summary.json').read_text())
        selected = report['representative_case']
        rows = [r for r in self.rows('results/semantic_analysis/processed/case_timelines_6seeds.csv') if int(r['training_seed']) == int(selected['training_seed']) and int(r['execution_seed']) == int(selected['execution_seed'])]
        rows.sort(key=lambda r:int(r['time']))
        t = [int(r['time']) for r in rows]
        active, deliveries = ([float(r[k]) for r in rows] for k in ('active_agents', 'deliveries'))
        fig, ax = self.canvas(legend=True); ax2 = ax.twinx(); ax2.spines['right'].set_visible(True)
        c1,c2 = PALETTE['BLUE'], PALETTE['VERMILLION']
        a = ax.step(t,active,where='post',color=c1,label=self.text('Active resources','活跃资源数'))[0]
        b = ax2.step(t,deliveries,where='post',color=c2,label=self.text('Cumulative deliveries','累计交付数'))[0]
        d = ax.axvline(report['configured_breakdown_step'],color=NEUTRAL['reference'],linestyle='--',linewidth=1,label=self.text('Breakdown','故障'))
        r = ax.axvline(report['configured_repair_step'],color=NEUTRAL['reference'],linestyle=':',linewidth=1,label=self.text('Restoration','恢复'))
        ax.set_xlim(min(t),max(t)); ax.set_xticks([1,64,128,192,256])
        ax.set_ylim(0,max(active)*1.15); ax2.set_ylim(0,max(deliveries)*1.15)
        ax.set_ylabel(self.text('Active resources','活跃资源数'), color=c1)
        ax2.set_ylabel(self.text('Cumulative deliveries','累计交付数'), color=c2)
        ax.tick_params(axis='y',colors=c1); ax2.tick_params(axis='y',colors=c2)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True)); ax2.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
        ax.set_xlabel(self.text('Simulator transition','仿真转移步'))
        ax.legend(handles=[a,b,d,r],loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,frameon=False,fontsize=6.7,columnspacing=.8,handlelength=1.7)
        self.save(fig,'Figure_9B',dict(representative=selected,breakdown=report['configured_breakdown_step'],restoration=report['configured_repair_step'],points=[dict(time=x,active_resources=a,deliveries=b) for x,a,b in zip(t,active,deliveries)]))

    def appendix_semantic(self):
        self.semantic_panel('Figure_D_1A','table_appendix_six_seed_js_value_diagnostics.csv','mean_policy_js_divergence',self.text('Policy Jensen–Shannon\ndivergence','策略 Jensen–Shannon 散度'))
        self.semantic_panel('Figure_D_1B','table_appendix_group_masking.csv','mean_abs_group_value_drop',self.text('Absolute critic-value change','评论家价值绝对变化'))

    def effects(self):
        rows = self.rows('results/mechanism_controls/aggregate/paired_differences.csv')
        index = {(r['baseline'],r['scenario'],r['metric']):r for r in rows}
        for name, metric in zip(('Figure_J_1A','Figure_J_1B','Figure_J_2A','Figure_J_2B'), METRICS):
            fig,ax = self.canvas(wide=True,legend=True); records=[]; bounds=[0]
            for j,method in enumerate(ENCODERS[1:]):
                c,marker,_=STYLE[method]
                for i,s in enumerate(ALL_SCENARIOS):
                    m,lo,hi=self.triplet(index[method,s,metric],mean='mean_difference')
                    if metric in ('deadline_miss_rate','mean_flow_time'):m,lo,hi=-m,-hi,-lo
                    ax.errorbar(i+(j-.5)*.18,m,yerr=[[m-lo],[hi-m]],fmt=marker,color=c,capsize=2,elinewidth=.9,label=self.label(method) if i==0 else None)
                    records.append(dict(scenario=s,baseline=method,metric=metric,mean=m,low=lo,high=hi));bounds.extend([lo,hi])
            span=max(bounds)-min(bounds) or .01
            ax.set_ylim(min(bounds)-.13*span,max(bounds)+.13*span)
            ax.axhline(0,color=NEUTRAL['reference'],linewidth=.8)
            ax.set_xticks(range(6),[self.label(s) for s in ALL_SCENARIOS]);ax.set_xlim(-.5,5.5)
            names={'service_level':('Service-level difference','服务水平差值'),'throughput_per_100_steps':('Throughput difference','记录吞吐量差值'),'deadline_miss_rate':('Deadline-miss reduction','超期率降低量'),'mean_flow_time':('Flow-time reduction','流程时间降低量')}
            ax.set_ylabel(self.text(*names[metric]))
            ax.set_xlabel(self.text('Positive values favour CHORD–CAHR','正值表示 CHORD–CAHR 更优'))
            ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False)
            self.save(fig,name,records)

    def training(self):
        from figure_artifacts import interval
        by_method={}
        for method in MAIN[:-1]:
            by_method[method]={}
            for seed in SEEDS:
                path=self.track(f'results/main_comparison/{method}/seed_{seed}/training_metrics.jsonl')
                rows=[json.loads(line) for line in path.read_text().splitlines() if line]
                by_method[method][seed]={int(r['steps']):r for r in rows}
        for panel,(suffix,metric) in enumerate(zip('AB',METRICS[:2])):
            fig,ax=self.canvas();records=[];bounds=[]
            for method, seeds in by_method.items():
                # 保留旧图：所有种子共有的检查点每五个取一个；不平滑、不插值。
                steps=sorted(set.intersection(*(set(v) for v in seeds.values())))[::5]
                vals=[interval([seeds[s][step]['episode_'+metric] for s in SEEDS],'ci95',samples=10000,seed=2026+panel*1000+i) for i,step in enumerate(steps)]
                ms,lo,hi=np.array(vals).T;xs=np.array(steps)/1e6
                c,marker,line=STYLE[method]
                ax.plot(xs,ms,color=c,linestyle=line,linewidth=1.2)
                ax.fill_between(xs,lo,hi,color=c,alpha=.10,linewidth=0)
                bounds.extend(vals)
                records.extend(dict(method=method,step=step,mean=m,low=l,high=h) for step,(m,l,h) in zip(steps,vals))
            self.ylim(ax,metric,bounds);ax.set_xlabel(self.text('Environment interactions (million)','环境交互次数（百万）'))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5));self.save(fig,'Figure_B_1'+suffix,records)
        self.legend('Figure_B_1L', MAIN[:-1], 'line')

    def run(self, group):
        funcs={
            'figure3':lambda:self.comparisons(3,APPLICATION,MAIN,METRICS[:2],'dot'),
            'figure4':lambda:self.comparisons(4,SCALE,MAIN,METRICS[:2],'line'),
            'figure5':lambda:self.comparisons(5,('unseen_small',),ENCODERS,METRICS,'bar'),
            'figure6':lambda:self.comparisons(6,CORE,ENCODERS,METRICS,'bar'),
            'figure7':lambda:self.comparisons(7,CORE,ABLATIONS,('service_level','throughput_per_100_steps','contention_per_delivery','deadline_miss_rate'),'bar'),
            'figure8':self.stress,'figure9':self.semantic,'appendix-b':self.training,
            'appendix-d':self.appendix_semantic,'appendix-j':self.effects,
        }
        for g in (GROUPS if group=='all' else (group,)):
            funcs[g]();print(f'[{self.lang}] {g}',flush=True)
        # 每组单独记录溯源；全量运行用单一清单，避免丢失既有组的记录。
        filename='figure_manifest.json' if group=='all' else f'figure_manifest_{group}.json'
        (self.output/filename).write_text(json.dumps(dict(language=self.lang,formats=self.formats,sources=self.sources,palette=STYLE,layout=self.layouts,plots=self.data),ensure_ascii=False,indent=2)+'\n')
        print(f'Generated {len(self.data)} figures: {self.output}')


def main(default_lang='en'):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lang',choices=('en','zh'),default=default_lang)
    parser.add_argument('--group',choices=('all',*GROUPS),default='all')
    parser.add_argument('--formats',nargs='+',choices=('pdf','png','svg'),default=['pdf'])
    parser.add_argument('--output',type=Path,help='默认英文 figs，中文 figs-zh；自定义目录用于预览。')
    args=parser.parse_args()
    out=args.output or ROOT/('figs-zh' if args.lang=='zh' else 'figs')
    Renderer(args.lang,out,tuple(dict.fromkeys(args.formats))).run(args.group)


if __name__=='__main__':
    main()
