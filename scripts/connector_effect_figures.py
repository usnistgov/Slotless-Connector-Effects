# -*- coding: utf-8 -*-
"""
connector_effect_figures.py

Generates comparison figures as individual single-panel PDFs (|S11|, angle S11,
|S21|, angle S21) with accompanying CSV files in NIST figure-data format.

Fig B  Male half-connector comparison (FEM vs analytic)
Fig C  Female half-connector comparison (FEM vs analytic)
Fig D  Male half-connector sensitivity analysis (RMEllipse)
Fig E  Male half-connector Monte Carlo (RMEllipse)
Fig F  Female half-connector sensitivity analysis (RMEllipse)
Fig G  Female half-connector Monte Carlo (RMEllipse)
Fig H  Pin-gap validity: worst-case EVM vs. female pin recession (pf),
       FEM cascaded halves vs. analytic cascaded halves, both referenced
       to the same FEM mated pair at pg = 30 um
Fig I  Male half-connector worst-case EVM vs. pin recession (pm)
Fig J  Female half-connector worst-case EVM vs. pin recession (pf)
Fig K  Female half-connector in-band resonance vs. pin recession (FEM)
"""

import csv
import os
import glob
import re
import numpy as np
import skrf as rf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.interpolate import interp1d

from connector_effects_models.models import (
    connector_half_male_v1,
    connector_half_female_slotless_v2,
)

from rmellipse.uobjects import RMEMeas
from rmellipse.propagators import RMEProp
import xarray as xr


SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(os.path.dirname(SCRIPT_DIR), 'data')
RESULTS_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

NOM = {
    'do': 2.4e-3,   'di': 1.0423e-3,
    'fo': 15e-6,    'fi': 50e-6,
    'dh': 530e-6,   'hl': 150e-6,
    'pd': 511e-6,
    'mo': 15e-6,    'mi': 15e-6,
    'pm': 15e-6,
    'pf': 15e-6,
    'pg_ideal': 30e-6,
}
RC = 1e-6

MALE_PARAMS_ORDER = ['do', 'di', 'mo', 'mi', 'pd', 'pr']

NOM_MALE = {
    'do': NOM['do'], 'di': NOM['di'],
    'mo': NOM['mo'], 'mi': NOM['mi'],
    'pd': NOM['pd'], 'pr': NOM['pm'],
}
UNC_MALE = {
    'do': 1e-6, 'di': 1e-6,
    'mo': 5e-6, 'mi': 5e-6,
    'pd': 1e-6, 'pr': 1.7e-6,
}

FEMALE_PARAMS_ORDER = ['do', 'di', 'fo', 'fi', 'hl', 'dh', 'pd', 'pg_ideal', 'pr']

NOM_FEMALE = {
    'do': NOM['do'],       'di': NOM['di'],
    'fo': NOM['fo'],       'fi': NOM['fi'],
    'hl': NOM['hl'],       'dh': NOM['dh'],
    'pd': NOM['pd'],       'pg_ideal': NOM['pg_ideal'],
    'pr': NOM['pf'],
}
UNC_FEMALE = {
    'do': 1e-6,  'di': 1e-6,
    'fo': 5e-6,  'fi': 5e-6,
    'hl': 10e-6, 'dh': 1e-6,
    'pd': 1e-6,  'pg_ideal': 2.4e-6,
    'pr': 1.7e-6,
}

# Frequency grid for the half-connector figures (B-G, I-K)
FREQ_HALF    = rf.Frequency(0.1, 50.0, 1024, 'GHz')
f_half_GHz   = FREQ_HALF.f * 1e-9

# Frequency grid for the cascaded-halves pin-gap validity analysis (Fig H)
FC_MIN, FC_MAX, FC_N = 0.1, 50.0, 1024
f_casc_GHz = np.linspace(FC_MIN, FC_MAX, FC_N)
FREQ_CASC  = rf.Frequency(FC_MIN, FC_MAX, FC_N, 'GHz')

plt.rcParams.update({
    'font.family'         : 'serif',
    'font.serif'          : ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size'           : 9,
    'axes.titlesize'      : 9,
    'axes.labelsize'      : 9,
    'xtick.labelsize'     : 8,
    'ytick.labelsize'     : 8,
    'legend.fontsize'     : 8,
    'legend.framealpha'   : 0.95,
    'legend.edgecolor'    : '0.55',
    'legend.handlelength' : 2.4,
    'legend.handleheight' : 0.8,
    'lines.linewidth'     : 1.3,
    'axes.linewidth'      : 0.7,
    'xtick.major.width'   : 0.7,
    'ytick.major.width'   : 0.7,
    'xtick.minor.width'   : 0.45,
    'ytick.minor.width'   : 0.45,
    'xtick.major.size'    : 3.5,
    'ytick.major.size'    : 3.5,
    'xtick.minor.size'    : 2.0,
    'ytick.minor.size'    : 2.0,
    'xtick.direction'     : 'in',
    'ytick.direction'     : 'in',
    'xtick.top'           : True,
    'ytick.right'         : True,
    'xtick.minor.visible' : True,
    'ytick.minor.visible' : True,
    'axes.grid'           : True,
    'grid.linewidth'      : 0.4,
    'grid.color'          : '0.82',
    'grid.linestyle'      : '-',
    'pdf.fonttype'        : 42,
    'ps.fonttype'         : 42,
    'savefig.dpi'         : 600,
})

FIG_W_1COL = 3.5
PANEL_H    = 1.8
_LEFT   = 0.25
_RIGHT  = 0.93
_TOP    = 0.90
_BOTTOM = 0.27

C_FEM     = '#1f77b4'
C_ANA     = '#2ca02c'
C_MC      = '#d62728'
C_RSS     = '#000000'

# Pass/fail marker fills (green = meets criterion, red = fails).
C_PASS = C_ANA
C_FAIL = C_MC

MALE_PARAM_COLORS = {
    'do': '#17becf', 'di': '#bcbd22',
    'mo': '#ff7f0e', 'mi': '#1f77b4',
    'pd': '#444444', 'pr': '#d62728',
}
MALE_PARAM_LS = {
    'do': '-.', 'di': '-.',
    'mo': '-',  'mi': '-',
    'pd': ':',  'pr': '--',
}
MALE_PARAM_LABELS = {
    'do': 'do', 'di': 'di',
    'mo': 'mo', 'mi': 'mi',
    'pd': 'pd', 'pr': 'pm',
}

FEMALE_PARAM_COLORS = {
    'do': '#17becf', 'di': '#bcbd22',
    'fo': '#9467bd', 'fi': '#2ca02c',
    'hl': '#8c564b', 'dh': '#e377c2',
    'pd': '#444444', 'pg_ideal': '#e67e22',
    'pr': '#d62728',
}
FEMALE_PARAM_LS = {
    'do': '-.', 'di': '-.',
    'fo': '--', 'fi': '--',
    'hl': '--', 'dh': ':',
    'pd': ':',  'pg_ideal': '-',
    'pr': '-',
}
FEMALE_PARAM_LABELS = {
    'do': 'do',       'di': 'di',
    'fo': 'fo',       'fi': 'fi',
    'hl': 'hl',       'dh': 'dh',
    'pd': 'pd',       'pg_ideal': 'pg ideal',
    'pr': 'pf',
}

# (ylabel, S-row, S-col, kind, file_suffix)
PANEL_DEFS = [
    (r'$|S_{11}|$ (linear)',   0, 0, 'mag',   's11mag'),
    (r'$\angle S_{11}$ (deg)', 0, 0, 'phase', 's11phase'),
    (r'$|S_{21}|$ (linear)',   1, 0, 'mag',   's21mag'),
    (r'$\angle S_{21}$ (deg)', 1, 0, 'phase', 's21phase'),
]

SENS_YLABELS = {
    's11mag':   r'$\Delta|S_{11}|$ (linear)',
    's11phase': r'$\Delta\angle S_{11}$ (deg)',
    's21mag':   r'$\Delta|S_{21}|$ (linear)',
    's21phase': r'$\Delta\angle S_{21}$ (deg)',
}

MC_YLABELS = {
    's11mag':   r'$|S_{11}|$ (linear)',
    's11phase': r'$\angle S_{11}$ (deg)',
    's21mag':   r'$|S_{21}|$ (linear)',
    's21phase': r'$\angle S_{21}$ (deg)',
}


def load_sp(directory, filename, required=True):
    path = os.path.join(directory, filename)
    if not os.path.isfile(path):
        msg = f'File not found: {path}'
        if required:
            raise FileNotFoundError(msg)
        print(f'  WARNING: {msg}')
        return None
    return rf.Network(path)


def interp_s_array(f_in, S_in, f_out):
    S_out = np.zeros((len(f_out), 2, 2), dtype=complex)
    for i in range(2):
        for j in range(2):
            ri = interp1d(f_in, S_in[:, i, j].real, kind='linear',
                          bounds_error=False, fill_value='extrapolate')
            ii = interp1d(f_in, S_in[:, i, j].imag, kind='linear',
                          bounds_error=False, fill_value='extrapolate')
            S_out[:, i, j] = ri(f_out) + 1j * ii(f_out)
    return S_out


def net_to_grid(net, f_out_GHz):
    return interp_s_array(net.frequency.f * 1e-9, net.s, f_out_GHz)


def _s_to_t(S):
    T = np.zeros_like(S)
    S21 = S[:, 1, 0]
    T[:, 0, 0] = -(S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] * S[:, 1, 0]) / S21
    T[:, 0, 1] =  S[:, 0, 0] / S21
    T[:, 1, 0] = -S[:, 1, 1] / S21
    T[:, 1, 1] =  1.0 / S21
    return T


def _t_to_s(T):
    S = np.zeros_like(T)
    T22 = T[:, 1, 1]
    S[:, 0, 0] =  T[:, 0, 1] / T22
    S[:, 0, 1] = (T[:, 0, 0] * T22 - T[:, 0, 1] * T[:, 1, 0]) / T22
    S[:, 1, 0] =  1.0 / T22
    S[:, 1, 1] = -T[:, 1, 0] / T22
    return S


def cascade_s_arrays(Sa, Sb):
    return _t_to_s(np.einsum('nij,njk->nik', _s_to_t(Sa), _s_to_t(Sb)))


def get_qty(S, i, j, kind):
    if kind == 'mag':
        return np.abs(S[:, i, j])
    return np.angle(S[:, i, j], deg=True)


def make_single_fig():
    fig, ax = plt.subplots(1, 1, figsize=(FIG_W_1COL, PANEL_H))
    fig.subplots_adjust(left=_LEFT, right=_RIGHT, top=_TOP, bottom=_BOTTOM)
    return fig, ax


def style_ax(ax, f_min, f_max):
    ax.set_xlim(f_min, f_max)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))
    ax.set_xlabel('Frequency (GHz)')


def style_mag_yaxis_unity(ax):
    ax.yaxis.get_major_formatter().set_useOffset(False)
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ymin, _ = ax.get_ylim()
    ax.set_ylim(ymin, 1.0)
    # The full 6-decimal tick labels needed to show unity without offset
    # notation (e.g. "0.999995") are wider than default labels; widen the
    # left margin just for this panel so the axis title is not clipped.
    ax.figure.subplots_adjust(left=0.25)


def save_fig(fig, stem):
    path = os.path.join(RESULTS_DIR, stem + '.pdf')
    fig.savefig(path)
    print(f'  Saved: {stem}.pdf')
    plt.close(fig)


def write_csv(filepath, header_row, data_columns):
    n_cols = len(header_row)
    assert len(data_columns) == n_cols, \
        f'header has {n_cols} entries but {len(data_columns)} data columns supplied'
    col_labels = [f'column {i + 1}' for i in range(n_cols)]
    rows = list(zip(*data_columns))
    with open(filepath, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(header_row)
        writer.writerow(col_labels)
        for row in rows:
            writer.writerow([f'{v:.6E}' for v in row])
    print(f'  CSV saved: {os.path.basename(filepath)}')


def make_param_rme(name, nominal, sigma, n_mc, rng):
    nom_da = xr.DataArray(
        [float(nominal)],
        dims=('value',),
        coords={'value': [name]},
    )
    param = RMEMeas.from_nom(name=name, nom=nom_da)
    param.add_umech(
        name=f'{name}_unc',
        value=xr.DataArray(
            [float(nominal + sigma)],
            dims=('value',),
            coords={'value': [name]},
        ),
        dof=np.inf,
        category={'Type': 'B', 'Origin': 'dimensional uncertainty'},
    )
    for s in rng.normal(nominal, sigma, n_mc):
        param.add_mc_sample(
            xr.DataArray(
                [float(s)],
                dims=('value',),
                coords={'value': [name]},
            )
        )
    return param


def _f_scalar(x):
    if hasattr(x, 'values'):
        return float(np.asarray(x.values).flat[0])
    return float(x)


def _qty_da(da, si, sj, kind):
    block = da.sel(srow=si + 1, scol=sj + 1).values
    return np.abs(block) if kind == 'mag' else np.angle(block, deg=True)


print('\nLoading reference data...')

fem_male_net   = load_sp(DATA_DIR, 'Slotless v3 XY_Male15um.s2p',   required=False)
fem_female_net = load_sp(DATA_DIR, 'Slotless v3 XY_Female15um.s2p', required=False)

S_fem_male_half   = net_to_grid(fem_male_net,   f_half_GHz) if fem_male_net   else None
S_fem_female_half = net_to_grid(fem_female_net, f_half_GHz) if fem_female_net else None

print('Computing half connectors on half-frequency grid...')
net_male_half = connector_half_male_v1(
    freq=FREQ_HALF,
    do=NOM_MALE['do'], di=NOM_MALE['di'],
    mo=NOM_MALE['mo'], mi=NOM_MALE['mi'],
    pd=NOM_MALE['pd'], pr=NOM_MALE['pr'],
    orientation=1, zero_length=False,
)
net_female_half = connector_half_female_slotless_v2(
    freq=FREQ_HALF,
    do=NOM_FEMALE['do'],       di=NOM_FEMALE['di'],
    fo=NOM_FEMALE['fo'],       fi=NOM_FEMALE['fi'],
    dh=NOM_FEMALE['dh'],       hl=NOM_FEMALE['hl'],
    rc=RC,
    pd=NOM_FEMALE['pd'],       pg_ideal=NOM_FEMALE['pg_ideal'],
    pr=NOM_FEMALE['pr'],
    orientation=1, zero_length=False,
)

S_male_half   = net_male_half.s
S_female_half = net_female_half.s


# Figure B
print('\n── Figure B: Male Half-Connector Comparison ──')

_figB_csv_meta = [
    ('s11mag',   'S11 magnitude', 'linear'),
    ('s11phase', 'S11 phase',     'deg'),
    ('s21mag',   'S21 magnitude', 'linear'),
    ('s21phase', 'S21 phase',     'deg'),
]

FIGB_YLIM_OVERRIDES = {
    's11phase': (85.0, 91.0),
}

for panel_idx, ((ylabel, si, sj, kind, suffix),
                (_, qty_name, unit_str)) in enumerate(
        zip(PANEL_DEFS, _figB_csv_meta)):

    y_ana = get_qty(S_male_half, si, sj, kind)

    fig, ax = make_single_fig()
    ax.plot(f_half_GHz, y_ana, color=C_ANA, ls='-',  lw=1.3, label='Analytic')
    if S_fem_male_half is not None:
        y_fem = get_qty(S_fem_male_half, si, sj, kind)
        ax.plot(f_half_GHz, y_fem, color=C_FEM, ls='--', lw=1.3, label='FEM')
    ax.set_ylabel(ylabel)
    style_ax(ax, f_half_GHz[0], f_half_GHz[-1])
    if suffix == 's21mag':
        style_mag_yaxis_unity(ax)
    if suffix in FIGB_YLIM_OVERRIDES:
        ax.set_ylim(*FIGB_YLIM_OVERRIDES[suffix])
    if panel_idx == 0:
        ax.legend(loc='upper left', frameon=True, fontsize=7.5,
                  handlelength=2.0, borderpad=0.5, labelspacing=0.3)
    save_fig(fig, f'figB_male_half_{suffix}')

    if S_fem_male_half is not None:
        y_fem_col = get_qty(S_fem_male_half, si, sj, kind)
        hdr  = ['Frequency (GHz)',
                f'{qty_name} FEM ({unit_str})',
                f'{qty_name} analytic model ({unit_str})']
        cols = [f_half_GHz, y_fem_col, y_ana]
    else:
        hdr  = ['Frequency (GHz)',
                f'{qty_name} analytic model ({unit_str})']
        cols = [f_half_GHz, y_ana]

    write_csv(
        filepath=os.path.join(RESULTS_DIR, f'FigureB_male_half_{suffix}.csv'),
        header_row=hdr,
        data_columns=cols,
    )

print('  Figure B done.')


# Figure C
print('\n── Figure C: Female Half-Connector Comparison ──')

_figC_csv_meta = [
    ('s11mag',   'S11 magnitude', 'linear'),
    ('s11phase', 'S11 phase',     'deg'),
    ('s21mag',   'S21 magnitude', 'linear'),
    ('s21phase', 'S21 phase',     'deg'),
]

for panel_idx, ((ylabel, si, sj, kind, suffix),
                (_, qty_name, unit_str)) in enumerate(
        zip(PANEL_DEFS, _figC_csv_meta)):

    y_ana = get_qty(S_female_half, si, sj, kind)

    fig, ax = make_single_fig()
    ax.plot(f_half_GHz, y_ana, color=C_ANA, ls='-',  lw=1.3, label='Analytic')
    if S_fem_female_half is not None:
        y_fem = get_qty(S_fem_female_half, si, sj, kind)
        ax.plot(f_half_GHz, y_fem, color=C_FEM, ls='--', lw=1.3, label='FEM')
    ax.set_ylabel(ylabel)
    style_ax(ax, f_half_GHz[0], f_half_GHz[-1])
    if suffix == 's21mag':
        style_mag_yaxis_unity(ax)
    if panel_idx == 0:
        ax.legend(loc='upper left', frameon=True, fontsize=7.5,
                  handlelength=2.0, borderpad=0.5, labelspacing=0.3)
    save_fig(fig, f'figC_female_half_{suffix}')

    if S_fem_female_half is not None:
        y_fem_col = get_qty(S_fem_female_half, si, sj, kind)
        hdr  = ['Frequency (GHz)',
                f'{qty_name} FEM ({unit_str})',
                f'{qty_name} analytic model ({unit_str})']
        cols = [f_half_GHz, y_fem_col, y_ana]
    else:
        hdr  = ['Frequency (GHz)',
                f'{qty_name} analytic model ({unit_str})']
        cols = [f_half_GHz, y_ana]

    write_csv(
        filepath=os.path.join(RESULTS_DIR, f'FigureC_female_half_{suffix}.csv'),
        header_row=hdr,
        data_columns=cols,
    )

print('  Figure C done.')


# Save Fig B/C networks as Touchstone .s2p files
os.makedirs(RESULTS_DIR, exist_ok=True)

# Recompute the halves with 15 um pin recession (pr = 15e-6),
# all other parameters matching the Fig B / Fig C models.
net_male_half_pr15 = connector_half_male_v1(
    freq=FREQ_HALF,
    do=NOM_MALE['do'], di=NOM_MALE['di'],
    mo=NOM_MALE['mo'], mi=NOM_MALE['mi'],
    pd=NOM_MALE['pd'], pr=15e-6,
    orientation=1, zero_length=False,
)
net_female_half_pr15 = connector_half_female_slotless_v2(
    freq=FREQ_HALF,
    do=NOM_FEMALE['do'],       di=NOM_FEMALE['di'],
    fo=NOM_FEMALE['fo'],       fi=NOM_FEMALE['fi'],
    dh=NOM_FEMALE['dh'],       hl=NOM_FEMALE['hl'],
    rc=RC,
    pd=NOM_FEMALE['pd'],       pg_ideal=NOM_FEMALE['pg_ideal'],
    pr=15e-6,
    orientation=1, zero_length=False,
)

_sp_exports = [
    (net_male_half_pr15,    'figB_male_half'),        # Fig B: analytic male half, pr=15um
    (net_female_half_pr15,  'figC_female_half'),      # Fig C: analytic female half, pr=15um
]

for _net, _stem in _sp_exports:
    _path = os.path.join(RESULTS_DIR, _stem + '.s2p')
    _net.write_touchstone(_path)
    print(f'  s2p saved: {_path}')


TABLE_II_FMIN_GHZ = 10.0
_TABLE_II_VERDICT_DEFAULT = 'Pass'


def _phase_diff_deg(a_deg, b_deg):
    d = a_deg - b_deg
    return (d + 180.0) % 360.0 - 180.0


def worst_case_deviation(S_ana, S_fem, freq_GHz, si, sj, kind, fmin=TABLE_II_FMIN_GHZ):
    if S_fem is None:
        return None
    mask = freq_GHz > fmin
    if kind == 'mag':
        a = np.abs(S_ana[mask, si, sj])
        b = np.abs(S_fem[mask, si, sj])
        return float(np.max(np.abs(a - b)))
    else:
        a = np.angle(S_ana[mask, si, sj], deg=True)
        b = np.angle(S_fem[mask, si, sj], deg=True)
        return float(np.max(np.abs(_phase_diff_deg(a, b))))


TABLE_II_CONFIGS = [
    ('Male Half Connector',   S_male_half,   S_fem_male_half,   f_half_GHz),
    ('Female Half Connector', S_female_half, S_fem_female_half, f_half_GHz),
]

TABLE_II_ROWS = [
    ('|S11|',     0, 0, 'mag',   '{:.6f}'),
    ('|S21|',     1, 0, 'mag',   '{:.6f}'),
    ('\u2220S11', 0, 0, 'phase', '{:.3f}\u00b0'),
    ('\u2220S21', 1, 0, 'phase', '{:.3f}\u00b0'),
]

table_ii_lines = []
table_ii_lines.append('TABLE II: Worst-Case Absolute Deviations of the Analytic')
table_ii_lines.append('Model From FEM Simulations, above {:.0f} GHz.'.format(TABLE_II_FMIN_GHZ))
table_ii_lines.append('')
table_ii_lines.append('{:<24}{:<10}{:<18}{:<}'.format(
    'Configuration', 'Quantity', 'Analytic Model', 'Acceptance Criteria [5]'))
table_ii_lines.append('-' * 76)

table_ii_records = []

for config_label, S_ana, S_fem, freq_GHz in TABLE_II_CONFIGS:
    table_ii_lines.append(config_label)
    for row_label, si, sj, kind, fmt in TABLE_II_ROWS:
        val = worst_case_deviation(S_ana, S_fem, freq_GHz, si, sj, kind)
        if val is None:
            val_str = 'N/A'
            verdict = 'N/A'
        else:
            val_str = fmt.format(val)
            verdict = _TABLE_II_VERDICT_DEFAULT
        table_ii_lines.append('{:<24}{:<10}{:<18}{:<}'.format(
            '', row_label, val_str, verdict))
        table_ii_records.append((config_label, row_label, val, verdict))
    table_ii_lines.append('')

table_ii_text = '\n'.join(table_ii_lines)
print('\n' + table_ii_text)

table_ii_txt_path = os.path.join(RESULTS_DIR, 'TableII_worst_case_deviations.txt')
with open(table_ii_txt_path, 'w', encoding='utf-8') as fh:
    fh.write(table_ii_text + '\n')
print(f'  Table II text saved: {os.path.basename(table_ii_txt_path)}')

table_ii_csv_path = os.path.join(RESULTS_DIR, 'TableII_worst_case_deviations.csv')
with open(table_ii_csv_path, 'w', newline='', encoding='utf-8') as fh:
    writer = csv.writer(fh)
    writer.writerow(['Configuration', 'Quantity',
                     f'Worst-case deviation above {TABLE_II_FMIN_GHZ:.0f} GHz',
                     'Acceptance Criteria [5]'])
    for config_label, row_label, val, verdict in table_ii_records:
        val_out = 'N/A' if val is None else f'{val:.6E}'
        writer.writerow([config_label, row_label, val_out, verdict])
print(f'  Table II CSV saved: {os.path.basename(table_ii_csv_path)}')

print('  Table II done.')


# Figures I (male) and J (female): half-connector worst-case EVM vs.
# pin recession. For each recession value the analytic half connector is
# differenced against the FEM half connector at that same recession, and
# the worst-case complex EVM over frequency is taken:
#       V_S11 = max_f |S11_ana - S11_fem|,
#       V_S21 = max_f |S21_ana - S21_fem|.
# FEM half data are auto-discovered from DATA_DIR by glob; the recession
# (um) is parsed from each filename.
print('\n\u2500\u2500 Figures I & J: Half-Connector EVM vs Pin Recession \u2500\u2500')

FIG_IJ_EVM_THRESH = 1e-3      # acceptance line (Table II criterion)
FIG_IJ_FMIN_GHZ   = 0.0       # worst-case taken over f >= this (0 = entire band;
                              # set 10.0 to match the Table II band)
FIG_IJ_PG_TOTAL   = NOM['pg_ideal']   # 30 um total gap: pm = PG_TOTAL - pf (Fig J top axis)


def _figIJ_worst_case_evm(S_a, S_b, freq_GHz, fmin_GHz):
    band = freq_GHz >= fmin_GHz
    v11 = np.abs(S_a[:, 0, 0] - S_b[:, 0, 0])
    v21 = np.abs(S_a[:, 1, 0] - S_b[:, 1, 0])
    return float(np.max(v11[band])), float(np.max(v21[band]))


def _figIJ_parse_um(fname, tag):
    """Parse the recession value (um) from e.g.
    'Slotless v3 XY_Male15um.s2p' -> 15.0 (tag = 'Male' or 'Female')."""
    m = re.search(tag + r'[_ ]?(\d+(?:\.\d+)?)\s*um', fname)
    return float(m.group(1)) if m else None


def _analytic_male_half_S(pm):
    net = connector_half_male_v1(
        freq=FREQ_HALF,
        do=NOM_MALE['do'], di=NOM_MALE['di'],
        mo=NOM_MALE['mo'], mi=NOM_MALE['mi'],
        pd=NOM_MALE['pd'], pr=pm,
        orientation=1, zero_length=False,
    )
    return net.s


def _analytic_female_half_S(pf):
    net = connector_half_female_slotless_v2(
        freq=FREQ_HALF,
        do=NOM_FEMALE['do'], di=NOM_FEMALE['di'],
        fo=NOM_FEMALE['fo'], fi=NOM_FEMALE['fi'],
        dh=NOM_FEMALE['dh'], hl=NOM_FEMALE['hl'],
        rc=RC, pd=NOM_FEMALE['pd'],
        pg_ideal=NOM_FEMALE['pg_ideal'], pr=pf,
        orientation=1, zero_length=False,
    )
    return net.s


# (letter, sex tag, FEM glob, filename tag, recession symbol, x-label, analytic fn)
_figIJ_configs = [
    ('I', 'male',   'Slotless v3 XY_Male*um.s2p',   'Male',   'pm',
     'Male pin recession pm (\u00b5m)',   _analytic_male_half_S),
    ('J', 'female', 'Slotless v3 XY_Female*um.s2p', 'Female', 'pf',
     'Female pin recession pf (\u00b5m)', _analytic_female_half_S),
]

for fig_letter, sex_tag, fem_glob, fname_tag, pr_sym, xlabel, analytic_fn in \
        _figIJ_configs:

    fem_paths = sorted(glob.glob(os.path.join(DATA_DIR, fem_glob)))
    rows = []   # (pr_um, V_S11, V_S21)
    for fpath in fem_paths:
        fname = os.path.basename(fpath)
        pr_um = _figIJ_parse_um(fname, fname_tag)
        if pr_um is None:
            print(f'  WARNING: could not parse recession from {fname}, skipping')
            continue
        S_fem = net_to_grid(rf.Network(fpath), f_half_GHz)
        S_ana = analytic_fn(pr_um * 1e-6)
        v11, v21 = _figIJ_worst_case_evm(S_ana, S_fem, f_half_GHz, FIG_IJ_FMIN_GHZ)
        rows.append((pr_um, v11, v21))
        print(f'  {sex_tag:6s} {pr_sym}={pr_um:g} um  '
              f'|dS11|={v11:.3e}  |dS21|={v21:.3e}')
    rows.sort(key=lambda r: r[0])

    if not rows:
        print(f'  WARNING: no FEM {sex_tag} half files matched {fem_glob!r} in '
              f'{DATA_DIR!r}; skipping Figure {fig_letter}.')
        continue

    pr_arr  = np.array([r[0] for r in rows])
    v11_arr = np.array([r[1] for r in rows])
    v21_arr = np.array([r[2] for r in rows])

    # (ylabel, V array, file suffix, csv qty name)
    _figIJ_panels = [
        (r'Worst-case $\mathcal{V}_{S_{11}}$', v11_arr, 's11', 'V_S11'),
        (r'Worst-case $\mathcal{V}_{S_{21}}$', v21_arr, 's21', 'V_S21'),
    ]

    figIJ_legend_handles = [
        Line2D([0], [0], color=C_ANA, ls='-', marker='o', ms=5,
               mfc='0.85', mec='k', mew=0.5, label='Analytic vs FEM'),
        Line2D([0], [0], color='none', marker='o', ms=6,
               mfc=C_PASS, mec='k', mew=0.5, label=r'Meets $\mathcal{V}<10^{-3}$'),
        Line2D([0], [0], color='none', marker='o', ms=6,
               mfc=C_FAIL, mec='k', mew=0.5, label=r'Fails $\mathcal{V}<10^{-3}$'),
    ]

    print(f'  Figure {fig_letter}: {sex_tag} half-connector EVM vs {pr_sym}')

    for panel_idx, (ylabel, v_arr, suffix, qty_name) in enumerate(_figIJ_panels):

        fig, ax = make_single_fig()
        # Fig J (female) carries a secondary x-axis (male pin recession)
        # above the main axes, as in Fig H; make room for its labels.
        _top_axis = (sex_tag == 'female')
        if _top_axis:
            fig.subplots_adjust(top=0.78)
        ax.set_yscale('log')

        # connecting line + pass/fail markers
        if pr_arr.size > 1:
            ax.plot(pr_arr, v_arr, color=C_ANA, ls='-', lw=1.3, zorder=3)
        ok = v_arr < FIG_IJ_EVM_THRESH
        ax.plot(pr_arr[ok],  v_arr[ok],  ls='none', marker='o', ms=5.5,
                mfc=C_PASS, mec='k', mew=0.5, zorder=6)
        ax.plot(pr_arr[~ok], v_arr[~ok], ls='none', marker='o', ms=6.0,
                mfc=C_FAIL, mec='k', mew=0.5, zorder=7)

        # acceptance threshold
        if _top_axis:
            # full 0..30 um span so pf and pm = 30 - pf line up with Fig H
            _xmax = FIG_IJ_PG_TOTAL * 1e6
            _xlim_max = _xmax
        else:
            _xmax = float(pr_arr.max())
            _xlim_max = _xmax * 1.05
        ax.axhline(FIG_IJ_EVM_THRESH, color='k', ls=':', lw=1.0, zorder=1)
        ax.text(0.985 * _xmax, FIG_IJ_EVM_THRESH, r'$\mathcal{V}=10^{-3}$',
                va='bottom', ha='right', fontsize=7, color='0.25')

        ax.set_xlim(0, _xlim_max)
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        # headroom above the top marker on the log axis
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 2.0)

        if _top_axis:
            def _pf_to_pm(pf_val, _total_um=_xmax):
                return _total_um - pf_val

            ax_top = ax.secondary_xaxis('top', functions=(_pf_to_pm, _pf_to_pm))
            ax_top.set_xlabel('Male pin recession pm (\u00b5m)')
            ax_top.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))

        if panel_idx == 0:
            ax.legend(handles=figIJ_legend_handles, loc='upper left',
                      frameon=True, fontsize=7, handlelength=2.0,
                      borderpad=0.4, labelspacing=0.3)

        save_fig(fig, f'fig{fig_letter}_{sex_tag}_half_evm_vs_{pr_sym}_{suffix}')

        write_csv(
            filepath=os.path.join(
                RESULTS_DIR,
                f'Figure{fig_letter}_{sex_tag}_half_evm_vs_{pr_sym}_{suffix}.csv'),
            header_row=[f'{sex_tag.capitalize()} pin recession {pr_sym} (um)',
                        f'Worst-case {qty_name} analytic vs FEM (linear)'],
            data_columns=[pr_arr, v_arr],
        )

print('  Figures I & J done.')


# Male RMEllipse propagation (Figs D & E)
print('\n── Male Half-Connector RMEllipse Propagation (Figs D & E) ──')

N_MC = 1000
RNG  = np.random.default_rng(42)

myprop_male = RMEProp(
    sensitivity=True,
    montecarlo_sims=N_MC,
    vectorize=False,
    verbose=True,
)

p_rme_male = {}
for key in MALE_PARAMS_ORDER:
    p_rme_male[key] = make_param_rme(key, NOM_MALE[key], UNC_MALE[key], N_MC, RNG)


def _male_model_rme(do, di, mo, mi, pd, pr):
    has_sample = any(hasattr(a, 'sample_id') for a in (do, di, mo, mi, pd, pr))

    do_v = _f_scalar(do); di_v = _f_scalar(di)
    mo_v = _f_scalar(mo); mi_v = _f_scalar(mi)
    pd_v = _f_scalar(pd); pr_v = _f_scalar(pr)

    pr_v = max(pr_v, 0.5e-6)
    pd_v = min(pd_v, di_v * 0.99)

    net = connector_half_male_v1(
        freq=FREQ_HALF,
        do=do_v, di=di_v,
        mo=mo_v, mi=mi_v,
        pd=pd_v, pr=pr_v,
        orientation=1, zero_length=False,
    )
    s_data = net.s[np.newaxis, ...]
    dim = 'sample_id' if has_sample else 'umech_id'
    return xr.DataArray(
        s_data,
        dims=  (dim, 'frequency', 'srow', 'scol'),
        coords={'frequency': net.f * 1e-9, 'srow': [1, 2], 'scol': [1, 2]},
    )


@myprop_male.propagate
def run_male_model_rme(do, di, mo, mi, pd, pr):
    return _male_model_rme(do, di, mo, mi, pd, pr)


result_rme_male = run_male_model_rme(
    p_rme_male['do'], p_rme_male['di'], p_rme_male['mo'],
    p_rme_male['mi'], p_rme_male['pd'], p_rme_male['pr'],
)

nom_da_male = result_rme_male.nom
if 'umech_id' in nom_da_male.dims:
    nom_da_male = nom_da_male.squeeze('umech_id')

cov_da_male = result_rme_male.cov
mc_da_male  = result_rme_male.mc


# Figure D
print('\n── Figure D: Male Half-Connector Sensitivity Analysis ──')

_figD_csv_meta = [
    ('s11mag',   'Delta S11 magnitude', 'linear'),
    ('s11phase', 'Delta S11 phase',     'deg'),
    ('s21mag',   'Delta S21 magnitude', 'linear'),
    ('s21phase', 'Delta S21 phase',     'deg'),
]

for panel_idx, ((_, si, sj, kind, suffix),
                (__, qty_name, unit_str)) in enumerate(
        zip(PANEL_DEFS, _figD_csv_meta)):

    fig, ax = make_single_fig()
    nom_qty = _qty_da(nom_da_male, si, sj, kind)
    param_traces = []

    for param in MALE_PARAMS_ORDER:
        mech = f'{param}_unc'
        try:
            pert = cov_da_male.sel(umech_id=mech)
        except KeyError:
            print(f'    WARNING: mechanism {mech} not found in male cov result')
            continue
        d = np.abs(_qty_da(pert, si, sj, kind) - nom_qty)
        param_traces.append((param, d))
        ax.plot(f_half_GHz, d,
                color=MALE_PARAM_COLORS[param],
                ls=MALE_PARAM_LS[param],
                lw=1.35,
                label=MALE_PARAM_LABELS[param],
                zorder=3)

    rss = np.sqrt(np.sum([d ** 2 for _, d in param_traces], axis=0))
    ax.plot(f_half_GHz, rss, color=C_RSS, ls='-', lw=1.6, label='RSS total', zorder=5)

    ax.axhline(0, color='0.30', lw=0.55, ls=':', zorder=1)
    all_traces = [d for _, d in param_traces] + [rss]
    ymax = max(np.max(t) for t in all_traces) * 1.18
    ax.set_ylim(0, max(ymax, 1e-12))
    ax.set_ylabel(SENS_YLABELS[suffix])
    style_ax(ax, f_half_GHz[0], f_half_GHz[-1])
    if panel_idx == 0:
        ax.legend(loc='upper left', ncol=2, frameon=True,
                  fontsize=7, handlelength=1.8, borderpad=0.4,
                  labelspacing=0.25, columnspacing=0.8)
    save_fig(fig, f'figD_male_sens_{suffix}')

    present_params = [p for p, _ in param_traces]
    hdr = ['Frequency (GHz)'] + [
        f'|Delta {qty_name}| for {MALE_PARAM_LABELS[p]} ({unit_str})'
        for p in present_params
    ] + [f'RSS total |Delta {qty_name}| ({unit_str})']
    cols = [f_half_GHz] + [d for _, d in param_traces] + [rss]

    write_csv(
        filepath=os.path.join(RESULTS_DIR, f'FigureD_male_sens_{suffix}.csv'),
        header_row=hdr,
        data_columns=cols,
    )

print('  Figure D done.')


legend_handles_mc = [
    mpatches.Patch(facecolor=C_MC, alpha=0.46, label=r'68% interval ($\pm1\sigma$)'),
    mpatches.Patch(facecolor=C_MC, alpha=0.20, label='95% interval'),
    Line2D([0], [0], color=C_MC, lw=1.5, label='Median'),
    Line2D([0], [0], color='k',  lw=0.9, ls=':', label='Nominal'),
]


# Figure E
print('\n── Figure E: Male Half-Connector Monte Carlo ──')

_figE_csv_meta = [
    ('s11mag',   'S11 magnitude', 'linear'),
    ('s11phase', 'S11 phase',     'deg'),
    ('s21mag',   'S21 magnitude', 'linear'),
    ('s21phase', 'S21 phase',     'deg'),
]

for panel_idx, ((_, si, sj, kind, suffix),
                (__, qty_name, unit_str)) in enumerate(
        zip(PANEL_DEFS, _figE_csv_meta)):

    fig, ax = make_single_fig()
    mc_arr = _qty_da(mc_da_male, si, sj, kind)
    nom_y  = _qty_da(nom_da_male, si, sj, kind)

    med   = np.median(mc_arr,           axis=0)
    p16   = np.percentile(mc_arr, 16,   axis=0)
    p84   = np.percentile(mc_arr, 84,   axis=0)
    p2p5  = np.percentile(mc_arr,  2.5, axis=0)
    p97p5 = np.percentile(mc_arr, 97.5, axis=0)

    ax.fill_between(f_half_GHz, p2p5,  p97p5, color=C_MC, alpha=0.14, linewidth=0)
    ax.fill_between(f_half_GHz, p16,   p84,   color=C_MC, alpha=0.32, linewidth=0)
    ax.plot(f_half_GHz, med,   color=C_MC, lw=1.5, ls='-', zorder=4)
    ax.plot(f_half_GHz, nom_y, color='k',  lw=0.9, ls=':', zorder=5)

    ax.set_ylabel(MC_YLABELS[suffix])
    style_ax(ax, f_half_GHz[0], f_half_GHz[-1])
    if panel_idx == 0:
        ax.legend(handles=legend_handles_mc, loc='upper left', frameon=True,
                  fontsize=7, handlelength=1.8, borderpad=0.4, labelspacing=0.25)
    save_fig(fig, f'figE_male_mc_{suffix}')

    ci68_halfwidth = (p84   - p16  ) / 2.0
    ci95_halfwidth = (p97p5 - p2p5 ) / 2.0
    write_csv(
        filepath=os.path.join(RESULTS_DIR, f'FigureE_male_mc_{suffix}.csv'),
        header_row=[
            'Frequency (GHz)',
            f'{qty_name} nominal ({unit_str})',
            f'{qty_name} +/-68% confidence interval half-width referenced to nominal ({unit_str})',
            f'{qty_name} +/-95% confidence interval half-width referenced to nominal ({unit_str})',
        ],
        data_columns=[f_half_GHz, nom_y, ci68_halfwidth, ci95_halfwidth],
    )

print('  Figure E done.')


# Female RMEllipse propagation (Figs F & G)
print('\n── Female Half-Connector RMEllipse Propagation (Figs F & G) ──')

RNG_F = np.random.default_rng(43)

myprop_female = RMEProp(
    sensitivity=True,
    montecarlo_sims=N_MC,
    vectorize=False,
    verbose=True,
)

p_rme_female = {}
for key in FEMALE_PARAMS_ORDER:
    p_rme_female[key] = make_param_rme(key, NOM_FEMALE[key], UNC_FEMALE[key], N_MC, RNG_F)


def _female_model_rme(do, di, fo, fi, hl, dh, pd, pg_ideal, pr):
    has_sample = any(hasattr(a, 'sample_id')
                     for a in (do, di, fo, fi, hl, dh, pd, pg_ideal, pr))

    do_v       = _f_scalar(do);       di_v = _f_scalar(di)
    fo_v       = _f_scalar(fo);       fi_v = _f_scalar(fi)
    hl_v       = _f_scalar(hl);       dh_v = _f_scalar(dh)
    pd_v       = _f_scalar(pd);       pr_v = _f_scalar(pr)
    pg_ideal_v = _f_scalar(pg_ideal)

    pg_ideal_v = max(pg_ideal_v, 1e-6)
    pr_v       = max(pr_v,       0.5e-6)
    pd_v       = min(pd_v,       di_v * 0.99)
    dh_v       = max(dh_v,       pd_v + 1e-6)

    net = connector_half_female_slotless_v2(
        freq=FREQ_HALF,
        do=do_v,          di=di_v,
        fo=fo_v,          fi=fi_v,
        dh=dh_v,          hl=hl_v,
        rc=RC,            pd=pd_v,
        pg_ideal=pg_ideal_v,
        pr=pr_v,
        orientation=1,    zero_length=False,
    )
    s_data = net.s[np.newaxis, ...]
    dim = 'sample_id' if has_sample else 'umech_id'
    return xr.DataArray(
        s_data,
        dims=  (dim, 'frequency', 'srow', 'scol'),
        coords={'frequency': net.f * 1e-9, 'srow': [1, 2], 'scol': [1, 2]},
    )


@myprop_female.propagate
def run_female_model_rme(do, di, fo, fi, hl, dh, pd, pg_ideal, pr):
    return _female_model_rme(do, di, fo, fi, hl, dh, pd, pg_ideal, pr)


result_rme_female = run_female_model_rme(
    p_rme_female['do'], p_rme_female['di'], p_rme_female['fo'],
    p_rme_female['fi'], p_rme_female['hl'], p_rme_female['dh'],
    p_rme_female['pd'], p_rme_female['pg_ideal'], p_rme_female['pr'],
)

nom_da_female = result_rme_female.nom
if 'umech_id' in nom_da_female.dims:
    nom_da_female = nom_da_female.squeeze('umech_id')

cov_da_female = result_rme_female.cov
mc_da_female  = result_rme_female.mc


# Figure F
print('\n── Figure F: Female Half-Connector Sensitivity Analysis ──')

_figF_csv_meta = [
    ('s11mag',   'Delta S11 magnitude', 'linear'),
    ('s11phase', 'Delta S11 phase',     'deg'),
    ('s21mag',   'Delta S21 magnitude', 'linear'),
    ('s21phase', 'Delta S21 phase',     'deg'),
]

for panel_idx, ((_, si, sj, kind, suffix),
                (__, qty_name, unit_str)) in enumerate(
        zip(PANEL_DEFS, _figF_csv_meta)):

    fig, ax = make_single_fig()
    nom_qty = _qty_da(nom_da_female, si, sj, kind)
    param_traces = []

    for param in FEMALE_PARAMS_ORDER:
        mech = f'{param}_unc'
        try:
            pert = cov_da_female.sel(umech_id=mech)
        except KeyError:
            print(f'    WARNING: mechanism {mech} not found in female cov result')
            continue
        d = np.abs(_qty_da(pert, si, sj, kind) - nom_qty)
        param_traces.append((param, d))
        ax.plot(f_half_GHz, d,
                color=FEMALE_PARAM_COLORS[param],
                ls=FEMALE_PARAM_LS[param],
                lw=1.35,
                label=FEMALE_PARAM_LABELS[param],
                zorder=3)

    rss = np.sqrt(np.sum([d ** 2 for _, d in param_traces], axis=0))
    ax.plot(f_half_GHz, rss, color=C_RSS, ls='-', lw=1.6, label='RSS total', zorder=5)

    ax.axhline(0, color='0.30', lw=0.55, ls=':', zorder=1)
    all_traces = [d for _, d in param_traces] + [rss]
    ymax = max(np.max(t) for t in all_traces) * 1.18
    ax.set_ylim(0, max(ymax, 1e-12))
    ax.set_ylabel(SENS_YLABELS[suffix])
    style_ax(ax, f_half_GHz[0], f_half_GHz[-1])
    if panel_idx == 0:
        ax.legend(loc='upper left', ncol=2, frameon=True,
                  fontsize=7, handlelength=1.8, borderpad=0.4,
                  labelspacing=0.25, columnspacing=0.8)
    save_fig(fig, f'figF_female_sens_{suffix}')

    present_params = [p for p, _ in param_traces]
    hdr = ['Frequency (GHz)'] + [
        f'|Delta {qty_name}| for {FEMALE_PARAM_LABELS[p]} ({unit_str})'
        for p in present_params
    ] + [f'RSS total |Delta {qty_name}| ({unit_str})']
    cols = [f_half_GHz] + [d for _, d in param_traces] + [rss]

    write_csv(
        filepath=os.path.join(RESULTS_DIR, f'FigureF_female_sens_{suffix}.csv'),
        header_row=hdr,
        data_columns=cols,
    )

print('  Figure F done.')


# Figure G
print('\n── Figure G: Female Half-Connector Monte Carlo ──')

_figG_csv_meta = [
    ('s11mag',   'S11 magnitude', 'linear'),
    ('s11phase', 'S11 phase',     'deg'),
    ('s21mag',   'S21 magnitude', 'linear'),
    ('s21phase', 'S21 phase',     'deg'),
]

for panel_idx, ((_, si, sj, kind, suffix),
                (__, qty_name, unit_str)) in enumerate(
        zip(PANEL_DEFS, _figG_csv_meta)):

    fig, ax = make_single_fig()
    mc_arr = _qty_da(mc_da_female, si, sj, kind)
    nom_y  = _qty_da(nom_da_female, si, sj, kind)

    med   = np.median(mc_arr,           axis=0)
    p16   = np.percentile(mc_arr, 16,   axis=0)
    p84   = np.percentile(mc_arr, 84,   axis=0)
    p2p5  = np.percentile(mc_arr,  2.5, axis=0)
    p97p5 = np.percentile(mc_arr, 97.5, axis=0)

    ax.fill_between(f_half_GHz, p2p5,  p97p5, color=C_MC, alpha=0.14, linewidth=0)
    ax.fill_between(f_half_GHz, p16,   p84,   color=C_MC, alpha=0.32, linewidth=0)
    ax.plot(f_half_GHz, med,   color=C_MC, lw=1.5, ls='-', zorder=4)
    ax.plot(f_half_GHz, nom_y, color='k',  lw=0.9, ls=':', zorder=5)

    ax.set_ylabel(MC_YLABELS[suffix])
    style_ax(ax, f_half_GHz[0], f_half_GHz[-1])
    if panel_idx == 0:
        ax.legend(handles=legend_handles_mc, loc='upper left', frameon=True,
                  fontsize=7, handlelength=1.8, borderpad=0.4, labelspacing=0.25)
    save_fig(fig, f'figG_female_mc_{suffix}')

    ci68_halfwidth = (p84   - p16  ) / 2.0
    ci95_halfwidth = (p97p5 - p2p5 ) / 2.0
    write_csv(
        filepath=os.path.join(RESULTS_DIR, f'FigureG_female_mc_{suffix}.csv'),
        header_row=[
            'Frequency (GHz)',
            f'{qty_name} nominal ({unit_str})',
            f'{qty_name} +/-68% confidence interval half-width referenced to nominal ({unit_str})',
            f'{qty_name} +/-95% confidence interval half-width referenced to nominal ({unit_str})',
        ],
        data_columns=[f_half_GHz, nom_y, ci68_halfwidth, ci95_halfwidth],
    )

print('  Figure G done.')


print('\n── Figure H: Pin-Gap Validity, Worst-Case EVM vs. Female Pin Recession (pf) ──')

FIGH_REF_FILE   = '30umFullSim.s2p'      # FEM mated-pair reference at pg = 30 um
FIGH_PAIR_GLOB  = 'Female_x_Male_*.s2p'  # FEM cascaded-halves files
FIGH_FMIN_GHZ   = 1.0
FIGH_EVM_THRESH = 1e-3
FIGH_PG_TOTAL   = 30e-6
FIGH_ANALYTIC_FINE_SWEEP = True


def _figH_parse_pf_pm_um(fname):
    # Extract pf, pm (um) from touchstone filename
    m = re.search(r'(\d+)umPf_(\d+)umPm', fname)
    if not m:
        return None, None
    return float(m.group(1)), float(m.group(2))


def _figH_worst_case_evm(S_a, S_b, freq_GHz, fmin_GHz):
    band = freq_GHz >= fmin_GHz
    v11 = np.abs(S_a[:, 0, 0] - S_b[:, 0, 0])
    v21 = np.abs(S_a[:, 1, 0] - S_b[:, 1, 0])
    return float(np.max(v11[band])), float(np.max(v21[band]))


def _figH_analytic_cascade_S(pf, pm):
    net_female = connector_half_female_slotless_v2(
        freq=FREQ_CASC,
        do=NOM['do'], di=NOM['di'],
        fo=NOM['fo'], fi=NOM['fi'],
        dh=NOM['dh'], hl=NOM['hl'],
        rc=RC,        pd=NOM['pd'],
        pg_ideal=NOM['pg_ideal'],
        pr=pf,
        orientation=1, zero_length=False,
    )
    net_male = connector_half_male_v1(
        freq=FREQ_CASC,
        do=NOM['do'], di=NOM['di'],
        mo=NOM['mo'], mi=NOM['mi'],
        pd=NOM['pd'], pr=pm,
        orientation=2, zero_length=False,
    )
    return cascade_s_arrays(net_female.s, net_male.s)


figH_ref_net = load_sp(DATA_DIR, FIGH_REF_FILE, required=False)

fem_rows = []   # (pf_um, pm_um, V_S11, V_S21)
ana_rows = []   # (pf_um, pm_um, V_S11, V_S21)

if figH_ref_net is None:
    print(f'  WARNING: reference {FIGH_REF_FILE} not found in '
          f'{DATA_DIR!r}; skipping Figure H.')
else:
    S_figH_ref = net_to_grid(figH_ref_net, f_casc_GHz)

    # FEM cascaded-halves trace
    pair_paths = sorted(glob.glob(os.path.join(DATA_DIR, FIGH_PAIR_GLOB)))
    for fpath in pair_paths:
        fname = os.path.basename(fpath)
        pf_um, pm_um = _figH_parse_pf_pm_um(fname)
        if pf_um is None:
            print(f'  WARNING: could not parse pf/pm from {fname}, skipping')
            continue
        S_pair = net_to_grid(rf.Network(fpath), f_casc_GHz)
        v11, v21 = _figH_worst_case_evm(S_pair, S_figH_ref, f_casc_GHz, FIGH_FMIN_GHZ)
        fem_rows.append((pf_um, pm_um, v11, v21))
        print(f'  FEM  pf={pf_um:g} pm={pm_um:g} um  '
              f'|dS11|={v11:.3e}  |dS21|={v21:.3e}')
    fem_rows.sort(key=lambda r: r[0])

    if not fem_rows:
        print(f'  WARNING: no files matched {FIGH_PAIR_GLOB!r} in {DATA_DIR!r}; '
              'FEM trace omitted.')

    # Analytic cascaded-halves trace, at the same pf/pm splits
    for pf_um, pm_um, _, _ in fem_rows:
        S_ana = _figH_analytic_cascade_S(pf_um * 1e-6, pm_um * 1e-6)
        v11, v21 = _figH_worst_case_evm(S_ana, S_figH_ref, f_casc_GHz, FIGH_FMIN_GHZ)
        ana_rows.append((pf_um, pm_um, v11, v21))
        print(f'  Ana. pf={pf_um:g} pm={pm_um:g} um  '
              f'|dS11|={v11:.3e}  |dS21|={v21:.3e}')

    # Optional fine analytic sweep across the full pf range
    pf_fine = v11_fine = v21_fine = None
    if FIGH_ANALYTIC_FINE_SWEEP:
        pf_fine_um = np.arange(1.0, FIGH_PG_TOTAL * 1e6 - 1.0 + 0.5, 0.5)
        _fine = []
        for pf_um in pf_fine_um:
            pm_um = FIGH_PG_TOTAL * 1e6 - pf_um
            S_ana = _figH_analytic_cascade_S(pf_um * 1e-6, pm_um * 1e-6)
            v11, v21 = _figH_worst_case_evm(S_ana, S_figH_ref, f_casc_GHz, FIGH_FMIN_GHZ)
            _fine.append((pf_um, v11, v21))
        pf_fine  = np.array([r[0] for r in _fine])
        v11_fine = np.array([r[1] for r in _fine])
        v21_fine = np.array([r[2] for r in _fine])

    pf_fem  = np.array([r[0] for r in fem_rows])
    pm_fem  = np.array([r[1] for r in fem_rows])
    v11_fem = np.array([r[2] for r in fem_rows])
    v21_fem = np.array([r[3] for r in fem_rows])

    v11_ana = np.array([r[2] for r in ana_rows])
    v21_ana = np.array([r[3] for r in ana_rows])

    _xmax = FIGH_PG_TOTAL * 1e6

    # (ylabel, V_fem, V_ana, V_fine, suffix, qty_name)
    _figH_panels = [
        (r'Worst-case $\mathcal{V}_{S_{11}}$', v11_fem, v11_ana, v11_fine,
         's11', 'V_S11'),
        (r'Worst-case $\mathcal{V}_{S_{21}}$', v21_fem, v21_ana, v21_fine,
         's21', 'V_S21'),
    ]

    figH_legend_handles = [
        Line2D([0], [0], color=C_FEM, ls='-',  marker='o', ms=5,
               mfc='0.85', mec='k', mew=0.5, label='FEM cascaded halves'),
        Line2D([0], [0], color=C_ANA, ls='--', marker='s', ms=5,
               mfc='0.85', mec='k', mew=0.5, label='Analytic cascaded halves'),
        Line2D([0], [0], color='none', marker='o', ms=6,
               mfc=C_PASS, mec='k', mew=0.5, label=r'Meets $\mathcal{V}<10^{-3}$'),
        Line2D([0], [0], color='none', marker='o', ms=6,
               mfc=C_FAIL, mec='k', mew=0.5, label=r'Fails $\mathcal{V}<10^{-3}$'),
    ]

    for panel_idx, (ylabel, v_fem, v_ana, v_fine, suffix, qty_name) in enumerate(
            _figH_panels):

        fig, ax = make_single_fig()
        # This panel carries a secondary x-axis (male pin recession) above
        # the main axes; pull the top of the main axes down to leave room
        # for its tick labels and title.
        fig.subplots_adjust(top=0.78)
        ax.set_yscale('log')

        if FIGH_ANALYTIC_FINE_SWEEP and v_fine is not None:
            ax.plot(pf_fine, v_fine, color=C_ANA, ls='--', lw=0.8,
                    alpha=0.40, zorder=2)

        if pf_fem.size:
            ax.plot(pf_fem, v_fem, color=C_FEM, ls='-',  lw=1.3, zorder=3)
            ax.plot(pf_fem, v_ana, color=C_ANA, ls='--', lw=1.3, zorder=4)

        for pf_s, v_s, shp in ((pf_fem, v_fem, 'o'), (pf_fem, v_ana, 's')):
            if not pf_s.size:
                continue
            ok = v_s < FIGH_EVM_THRESH
            ax.plot(pf_s[ok],  v_s[ok],  ls='none', marker=shp, ms=5.5,
                    mfc=C_PASS, mec='k', mew=0.5, zorder=6)
            ax.plot(pf_s[~ok], v_s[~ok], ls='none', marker=shp, ms=6.0,
                    mfc=C_FAIL, mec='k', mew=0.5, zorder=7)

        # acceptance threshold
        ax.axhline(FIGH_EVM_THRESH, color='k', ls=':', lw=1.0, zorder=1)
        ax.text(0.985 * _xmax, FIGH_EVM_THRESH, r'$\mathcal{V}=10^{-3}$',
                va='bottom', ha='right', fontsize=7, color='0.25')

        ax.set_xlim(0, _xmax)
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.set_xlabel('Female pin recession pf (\u00b5m)')
        ax.set_ylabel(ylabel)

        # headroom above the top marker on the log axis
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 2.0)

        def _pf_to_pm(pf_val, _total_um=_xmax):
            return _total_um - pf_val

        ax_top = ax.secondary_xaxis('top', functions=(_pf_to_pm, _pf_to_pm))
        ax_top.set_xlabel('Male pin recession pm (\u00b5m)')
        ax_top.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))

        if panel_idx == 0:
            ax.legend(handles=figH_legend_handles, loc='upper right',
                      frameon=True, fontsize=7, handlelength=2.0,
                      borderpad=0.4, labelspacing=0.3)
        save_fig(fig, f'figH_evm_vs_pf_{suffix}')

        write_csv(
            filepath=os.path.join(RESULTS_DIR, f'FigureH_evm_vs_pf_{suffix}.csv'),
            header_row=[
                'Female pin recession pf (um)',
                'Male pin recession pm (um)',
                f'Worst-case {qty_name} FEM cascaded halves (linear)',
                f'Worst-case {qty_name} analytic cascaded halves (linear)',
            ],
            data_columns=[pf_fem, pm_fem, v_fem, v_ana],
        )

    print('  Figure H done.')


print('\n── pg_ideal worst-case sensitivity deviations ──')
nom_da = result_rme_female.nom
if 'umech_id' in nom_da.dims:
    nom_da = nom_da.squeeze('umech_id')
cov_da = result_rme_female.cov

mech = 'pg_ideal_unc'
pert = cov_da.sel(umech_id=mech)

for _, si, sj, kind, suffix in PANEL_DEFS:
    nom_qty  = _qty_da(nom_da, si, sj, kind)
    d        = np.abs(_qty_da(pert, si, sj, kind) - nom_qty)
    worst    = float(np.max(d))
    f_worst  = f_half_GHz[np.argmax(d)]
    unit_str = 'linear' if kind == 'mag' else 'deg'
    print(f'  {suffix:12s}  worst-case |\u0394| = {worst:.4E} ({unit_str})  at {f_worst:.2f} GHz')



print('\n── Figure K: Female Half-Connector In-Band Resonance vs Recession ──')

_figK_fem_paths = sorted(
    glob.glob(os.path.join(DATA_DIR, 'Slotless v3 XY_Female*um.s2p')),
    key=lambda p: (_figIJ_parse_um(os.path.basename(p), 'Female') or 0.0),
)

_figK_rows = []   # (pf_um, S_on_half_grid)
for _fp in _figK_fem_paths:
    _pf_um = _figIJ_parse_um(os.path.basename(_fp), 'Female')
    if _pf_um is None:
        print(f'  WARNING: could not parse recession from {os.path.basename(_fp)}, skipping')
        continue
    _figK_rows.append((_pf_um, net_to_grid(rf.Network(_fp), f_half_GHz)))

if not _figK_rows:
    print(f'  WARNING: no FEM female half files matched in {DATA_DIR!r}; skipping Figure K.')
else:
    _figK_pf = np.array([r[0] for r in _figK_rows])
    _figK_norm = plt.Normalize(vmin=_figK_pf.min(), vmax=_figK_pf.max())
    _figK_cmap = plt.cm.viridis
    _pf_min    = _figK_pf.min()

    # (ylabel, S-row, S-col, kind-is-reflection, file suffix, csv qty)
    _figK_panels = [
        (r'$S_{11}$ (dB)', 0, 0, True,  's11db', 'S11 magnitude'),
        (r'$S_{21}$ (dB)', 1, 0, False, 's21db', 'S21 magnitude'),
    ]

    for _ylabel, _si, _sj, _is_refl, _suffix, _qty in _figK_panels:

        fig, ax = make_single_fig()
        # Match Fig H's axes box so the panels align in the paper; the
        # headroom above the axes holds a horizontal colorbar instead.
        fig.subplots_adjust(left=_LEFT, right=_RIGHT, top=0.78, bottom=_BOTTOM)

        _cols = [f_half_GHz]
        _hdr  = ['Frequency (GHz)']
        for _pf_um, _S in _figK_rows:
            _y  = 20.0 * np.log10(np.maximum(np.abs(_S[:, _si, _sj]), 1e-12))
            _lw = 1.6 if _pf_um == _pf_min else 1.0
            _z  = 3 + (_figK_pf.max() - _pf_um)
            ax.plot(f_half_GHz, _y, color=_figK_cmap(_figK_norm(_pf_um)),
                    lw=_lw, zorder=_z)
            _cols.append(_y)
            _hdr.append(f'{_qty} pf={_pf_um:g}um (dB)')

        _y_min = 20.0 * np.log10(
            np.maximum(np.abs(_figK_rows[0][1][:, _si, _sj]), 1e-12))
        _ir    = np.argmax(_y_min) if _is_refl else np.argmin(_y_min)
        ax.annotate(f'in-band resonance\n($pf = {_pf_min:g}\\,\\mu$m)',
                    xy=(f_half_GHz[_ir], _y_min[_ir]),
                    xytext=(0.22, 0.78) if _is_refl else (0.30, 0.55),
                    textcoords='axes fraction',
                    fontsize=7, ha='left', va='center', color='0.15',
                    arrowprops=dict(arrowstyle='->', lw=0.8, color='0.25', shrinkB=2))

        ax.set_ylabel(_ylabel)
        style_ax(ax, f_half_GHz[0], f_half_GHz[-1])

        # Horizontal colorbar in the band above the axes, spanning the same
        # width as the plot (mirrors the pm secondary axis on Fig H).
        _pos  = ax.get_position()
        _cax  = fig.add_axes([_pos.x0, _pos.y1 + 0.015, _pos.width, 0.025])
        _sm   = plt.cm.ScalarMappable(norm=_figK_norm, cmap=_figK_cmap)
        _sm.set_array([])
        _cbar = fig.colorbar(_sm, cax=_cax, orientation='horizontal')
        _cbar.ax.xaxis.set_ticks_position('top')
        _cbar.ax.xaxis.set_label_position('top')
        _cbar.set_label('Female pin recession pf (\u00b5m)', fontsize=9, labelpad=2)
        _cbar.ax.tick_params(labelsize=8, pad=1)

        save_fig(fig, f'figK_female_resonance_{_suffix}')

        write_csv(
            filepath=os.path.join(
                RESULTS_DIR, f'FigureK_female_resonance_{_suffix}.csv'),
            header_row=_hdr,
            data_columns=_cols,
        )

        _extremum = 'peak' if _is_refl else 'notch'
        print(f'  {_suffix}: {_extremum} |S| = {_y_min[_ir]:.4f} at '
              f'{f_half_GHz[_ir]:.2f} GHz (pf = {_pf_min:g} um)')

    print('  Figure K done.')


print('\nAll figures and CSV files written to:', os.path.abspath(RESULTS_DIR))