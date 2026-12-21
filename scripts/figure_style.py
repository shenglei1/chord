"""Figure 3 起全部绘图入口的唯一配色配置（中英文共用）。

采用 Okabe–Ito 的可区分色组，并用深灰表示确定性参照/无预留消融。
颜色表示方法或关系；标记、线型提供冗余编码。不存在统一的“顶刊指定色”。
"""

PALETTE = {'BLUE': '#0072B2', 'VERMILLION': '#D55E00', 'PURPLE': '#CC79A7', 'GREEN': '#009E73', 'ORANGE': '#E69F00', 'GRAY': '#595959'}
NEUTRAL = {
    'text': '#222222', 'axis': '#444444', 'grid': '#E4E7EB',
    'errorbar': '#333333', 'reference': '#595959',
}

STYLE = {
    'chord_mappo': (PALETTE['BLUE'], 'o', '-'),
    'plato_faithful': (PALETTE['VERMILLION'], 's', '--'),
    'mohito_official': (PALETTE['PURPLE'], 'P', '-.'),
    'entity_mappo': (PALETTE['GREEN'], '^', ':'),
    'graph_mappo': (PALETTE['ORANGE'], 'D', '--'),
    'rolling_horizon': (PALETTE['GRAY'], 'X', ':'),
    'entity_cahr': (PALETTE['GREEN'], '^', '--'),
    'graph_cahr': (PALETTE['ORANGE'], 'D', '-.'),
    'chord_no_reservation': (PALETTE['GRAY'], 's', '--'),
    'chord_capacity_factorized': (PALETTE['GREEN'], '^', ':'),
    'chord_no_capacity': (PALETTE['VERMILLION'], 'D', '-.'),
    'task_coalition': (PALETTE['BLUE'], 'o', '-'),
    'shared_zone': (PALETTE['VERMILLION'], 's', '--'),
}
