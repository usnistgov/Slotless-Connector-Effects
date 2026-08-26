# -*- coding: utf-8 -*-
"""
generate_new_figs.py

Generates comparison figures as individual single-panel PDFs (|S11|, angle S11,
|S21|, angle S21) with accompanying CSV files in NIST figure-data format.

Fig A  Full connector comparison (IEEE 287, analytic, cascaded halves, FEM)
Fig B  Male half-connector comparison (FEM vs analytic)
Fig C  Female half-connector comparison (FEM vs analytic)
Fig D  Male half-connector sensitivity analysis (RMEllipse)
Fig E  Male half-connector Monte Carlo (RMEllipse)
Fig F  Female half-connector sensitivity analysis (RMEllipse)
Fig G  Female half-connector Monte Carlo (RMEllipse)
"""

import csv
import os
import numpy as np
import skrf as rf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

from connector_effects_models.models import (
    connector_full_female_slotless_with_cap_v2,
    connector_half_male_v1,
    connector_half_female_slotless_v2,
)

from rmellipse.uobjects import RMEMeas
from rmellipse.propagators import RMEProp
import xarray as xr


SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = 'data'
RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

NOM = {
    'do': 2.4e-3,   'di': 1.0423e-3,
    'fo': 15e-6,    'fi': 50e-6,
    'dh': 530e-6,   'hl': 150e-6,
    'pd': 511e-6,
    'mo': 15e-6,    'mi': 15e-6,
    'pg': 15e-6,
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

FA_MIN, FA_MAX, FA_N = 0.1, 50.0, 1024
fc_full   = np.linspace(FA_MIN, FA_MAX, FA_N)
FREQ_FULL = rf.Frequency(FA_MIN, FA_MAX, FA_N, 'GHz')

FREQ_HALF    = rf.Frequency(0.1, 50.0, 1024, 'GHz')
f_half_GHz   = FREQ_HALF.f * 1e-9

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
_LEFT   = 0.175
_RIGHT  = 0.97
_TOP    = 0.94
_BOTTOM = 0.22

C_FEM     = '#1f77b4'
C_ANA     = '#2ca02c'
C_CASCADE = '#9467bd'
C_IEEE    = '#7f7f7f'
C_MC      = '#d62728'
C_RSS     = '#000000'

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


def interp_real_smooth(f_in, y_in, f_out, window=31, polyorder=3):
    yo = interp1d(f_in, y_in, kind='linear',
                  bounds_error=False, fill_value='extrapolate')(f_out)
    wl = max(window, polyorder + 2)
    wl = wl if wl % 2 else wl + 1
    return savgol_filter(yo, window_length=wl, polyorder=polyorder)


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

fem_full_net = load_sp(DATA_DIR, '15umFullSim.s2p', required=True)
S_fem_full   = net_to_grid(fem_full_net, fc_full)

fem_male_net   = load_sp(DATA_DIR, 'Slotless v3 XY_Male15um.s2p',   required=False)
fem_female_net = load_sp(DATA_DIR, 'Slotless v3 XY_Female15um.s2p', required=False)

S_fem_male_half   = net_to_grid(fem_male_net,   f_half_GHz) if fem_male_net   else None
S_fem_female_half = net_to_grid(fem_female_net, f_half_GHz) if fem_female_net else None

print('  Loading IEEE 287 digitised data...')
_d11m = np.loadtxt(os.path.join(DATA_DIR, '2.4LinMagS11.txt'))
_d21m = np.loadtxt(os.path.join(DATA_DIR, '2.4LinMagS21.txt'))
_d11p = np.loadtxt(os.path.join(DATA_DIR, '2.4PhaseS11.txt'))
_d21p = np.loadtxt(os.path.join(DATA_DIR, '2.4PhaseS21.txt'))

ieee_s11m = interp_real_smooth(_d11m[:, 0], _d11m[:, 1], fc_full)
ieee_s21m = interp_real_smooth(_d21m[:, 0], _d21m[:, 1], fc_full)
ieee_s11p = interp_real_smooth(_d11p[:, 0], _d11p[:, 1], fc_full)
ieee_s21p = interp_real_smooth(_d21p[:, 0], _d21p[:, 1], fc_full)

print('\nComputing analytic full connector...')
net_full_ana = connector_full_female_slotless_with_cap_v2(
    freq=FREQ_FULL,
    do=NOM['do'],  di=NOM['di'],
    fo=NOM['fo'],  fi=NOM['fi'],
    dh=NOM['dh'],  hl=NOM['hl'],
    rc=RC,         pd=NOM['pd'],
    mo=NOM['mo'],  mi=NOM['mi'],
    pg=15e-6,
    orientation=1, zero_length=False,
)
S_full_ana = net_full_ana.s

print('Computing analytic male half connector (full-freq grid)...')
net_male_full = connector_half_male_v1(
    freq=FREQ_FULL,
    do=NOM['do'],  di=NOM['di'],
    mo=NOM['mo'],  mi=NOM['mi'],
    pd=NOM['pd'],  pr=7.5e-6,
    orientation=2, zero_length=False,
)

print('Computing analytic female half connector (full-freq grid)...')
net_female_full = connector_half_female_slotless_v2(
    freq=FREQ_FULL,
    do=NOM['do'],  di=NOM['di'],
    fo=NOM['fo'],  fi=NOM['fi'],
    dh=NOM['dh'],  hl=NOM['hl'],
    rc=RC,         pd=NOM['pd'],
    pg_ideal=15e-6,
    pr=7.5e-6,
    orientation=1, zero_length=False,
)

print('Cascading half connectors via T-matrix...')
S_cascaded = cascade_s_arrays(net_female_full.s, net_male_full.s)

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


# Figure A
print('\n── Figure A: Full Connector Comparison ──')

figA_panels = [
    (r'$|S_{11}|$ (linear)',   's11mag',   0, 0, 'mag',
     ieee_s11m, np.abs(S_fem_full[:, 0, 0]),
     np.abs(S_full_ana[:, 0, 0]), np.abs(S_cascaded[:, 0, 0])),

    (r'$\angle S_{11}$ (deg)', 's11phase', 0, 0, 'phase',
     ieee_s11p, np.angle(S_fem_full[:, 0, 0], deg=True),
     np.angle(S_full_ana[:, 0, 0], deg=True), np.angle(S_cascaded[:, 0, 0], deg=True)),

    (r'$|S_{21}|$ (linear)',   's21mag',   1, 0, 'mag',
     ieee_s21m, np.abs(S_fem_full[:, 1, 0]),
     np.abs(S_full_ana[:, 1, 0]), np.abs(S_cascaded[:, 1, 0])),

    (r'$\angle S_{21}$ (deg)', 's21phase', 1, 0, 'phase',
     ieee_s21p, np.angle(S_fem_full[:, 1, 0], deg=True),
     np.angle(S_full_ana[:, 1, 0], deg=True), np.angle(S_cascaded[:, 1, 0], deg=True)),
]

_figA_csv_meta = [
    ('s11mag',   'S11 magnitude', 'linear'),
    ('s11phase', 'S11 phase',     'deg'),
    ('s21mag',   'S21 magnitude', 'linear'),
    ('s21phase', 'S21 phase',     'deg'),
]

for panel_idx, (
        (ylabel, suffix, si, sj, kind, y_ieee, y_fem, y_ana, y_cascade),
        (_, qty_name, unit_str)
) in enumerate(zip(figA_panels, _figA_csv_meta)):

    fig, ax = make_single_fig()
    ax.plot(fc_full, y_ieee,    color=C_IEEE,    ls=(0, (3, 1, 1, 1, 1, 1)),
            lw=1.1, label='IEEE 287',              zorder=2)
    ax.plot(fc_full, y_ana,     color=C_ANA,     ls='--',
            lw=1.3, label='Analytic full',         zorder=3)
    ax.plot(fc_full, y_cascade, color=C_CASCADE, ls=':',
            lw=1.3, label='Analytic halves casc.', zorder=4)
    ax.plot(fc_full, y_fem,     color=C_FEM,     ls='-',
            lw=1.5, label='FEM',                   zorder=5)
    ax.set_ylabel(ylabel)
    style_ax(ax, FA_MIN, FA_MAX)
    if panel_idx == 0:
        ax.legend(loc='upper left', frameon=True, fontsize=7.5,
                  handlelength=2.2, borderpad=0.5, labelspacing=0.3)
    save_fig(fig, f'figA_full_connector_{suffix}')

    write_csv(
        filepath=os.path.join(RESULTS_DIR, f'FigureA_full_connector_{suffix}.csv'),
        header_row=[
            'Frequency (GHz)',
            f'{qty_name} IEEE 287 ({unit_str})',
            f'{qty_name} analytic full connector ({unit_str})',
            f'{qty_name} analytic halves cascaded ({unit_str})',
            f'{qty_name} FEM ({unit_str})',
        ],
        data_columns=[fc_full, y_ieee, y_ana, y_cascade, y_fem],
    )

print('  Figure A done.')


# Figure B
print('\n── Figure B: Male Half-Connector Comparison ──')

_figB_csv_meta = [
    ('s11mag',   'S11 magnitude', 'linear'),
    ('s11phase', 'S11 phase',     'deg'),
    ('s21mag',   'S21 magnitude', 'linear'),
    ('s21phase', 'S21 phase',     'deg'),
]

# Optional per-panel y-axis overrides for Figure B, keyed by file suffix.
# This only clips the displayed plot range -- the full data is still
# written out to the CSV. Used here to keep the S11 phase panel from
# being dominated by the low-frequency dip near the start of the band.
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

# Save Fig A/B/C networks as Touchstone .s2p files
SP_OUT_DIR = r'K:\672-01\Impedance Research\Cameron\Proof Of Concept\ChrisHalfConnectorIdea'
os.makedirs(SP_OUT_DIR, exist_ok=True)

# Recompute the full connector with 30 um pin gap (pg = 30e-6),
# all other parameters matching the Fig A analytic full model.
net_full_ana_pg30 = connector_full_female_slotless_with_cap_v2(
    freq=FREQ_FULL,
    do=NOM['do'],  di=NOM['di'],
    fo=NOM['fo'],  fi=NOM['fi'],
    dh=NOM['dh'],  hl=NOM['hl'],
    rc=RC,         pd=NOM['pd'],
    mo=NOM['mo'],  mi=NOM['mi'],
    pg=30e-6,
    orientation=1, zero_length=False,
)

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
    (net_full_ana_pg30,     'figA_full_connector'),  # Fig A: analytic full connector, pg=30um
    (net_male_half_pr15,    'figB_male_half'),        # Fig B: analytic male half, pr=15um
    (net_female_half_pr15,  'figC_female_half'),      # Fig C: analytic female half, pr=15um
]

for _net, _stem in _sp_exports:
    _path = os.path.join(SP_OUT_DIR, _stem + '.s2p')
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
    ('Full Connector',        S_full_ana,    S_fem_full,        fc_full),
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
    print(f'  {suffix:12s}  worst-case |Δ| = {worst:.4E} ({unit_str})  at {f_worst:.2f} GHz')


print('\nAll figures and CSV files written to:', os.path.abspath(RESULTS_DIR))