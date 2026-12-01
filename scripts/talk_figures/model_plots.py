"""Model plots of the status talk (October 2026), written to --outdir (--only NAME ..., default all):
  xe_c4f10    xe_vs_c4f10.png: (n - 1) at 400 nm of Xe vs pressure and of C4F10 at 1 bar (media.n_xe, n_c4f10) with the
              pressure of equal index; FT x QE radial profile of the gas ring of a vertical muon for Xe 2 bar and C4F10
              from --hitmap (hitmap_onaxis.npz of studies/hitmap_onaxis.py; ring photons summed over 9-12 mm)
  qe_pde      qe_vs_pde.png: detection efficiency vs wavelength of the ARC simulation SiPM (cherenkov.qe_arc) and of the
              S13361-3050 board (cherenkov.pde_s13361)
  acceptance  acceptance_vs_angle.png: geometric toy of configuration 5 from --toy (toy_76.npz of studies/toy_aerogel.py):
              mean photons on the board vs muon zenith angle (gas and aerogel) with the zenith distribution, and gas and
              aerogel hit patterns of four muons at 3 and 12 degrees (as studies/toy_plots.py)
  rayleigh    rayleigh_tile.png: Rayleigh scattering in the tile, Xe at P_REF, vertical muon on the axis (the Monte Carlo of
              studies/sketch_effects.py figure 9, --seed, 40 chunks of 50000 photons): a few photon paths in the tile and
              the radial profile on the board of the unscattered gas ring, the gas light and the aerogel light scattered
              in the tile; prints the halo fraction (scattered share of the gas light on the sensor)
"""
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

import talk_common as tc
from talk_common import plt
from xerich import provenance, sim, tracer
from xerich.analysis import binned_mean
from xerich.cherenkov import HC, PhotonSpectrum, pde_s13361, qe_arc, qe_band
from xerich.constants import BOARD_PACKAGE, MIRROR_D, MIRROR_R, SENSOR_HALF_2IN, SENSOR_HALF_PROTO
from xerich.layout import Aerogel, Mirror, Radiator, Sensor
from xerich.media import Rayleigh, aerogel_index, n_c4f10, n_xe
from xerich.plotting import AEROGEL, GAS, INK, LIGHT, MUTED
from xerich.sim import MirrorToy

FIGURES = ('xe_c4f10', 'qe_pde', 'acceptance', 'rayleigh')
LAM_REF = tc.sketch_effects().LAM0   # wavelength of the indices [nm]
RING_MM = (9.0, 12.0)    # radial window of the gas-ring photon count [mm]


def bisect(f, a, b, tol=1e-12):
    """Root of f in [a, b] (f(a), f(b) of opposite sign) by bisection to tol."""
    fa = f(a)
    while b-a > tol:
        m = 0.5*(a+b); fm = f(m)
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
    return 0.5*(a+b)


def fig_xe_c4f10(args, out):
    tc.style({'font.size': 14})
    c4 = float(n_c4f10(LAM_REF))-1
    Pm = bisect(lambda p: float(n_xe(LAM_REF, p))-1-c4, 0.5, 3.5)
    d = np.load(args.hitmap)
    re_ = d['r_edges']; rc = 0.5*(re_[1:]+re_[:-1]); rbin = np.diff(re_)                  # radial bins of the profiles [mm]
    prof = {k: d[k+'_ftqe_radial'].sum((0, 1)) for k in ('xe2', 'c4f10')}   # stored as photons per mm
    ring = (rc > RING_MM[0])&(rc < RING_MM[1])
    nring = {k: float((prof[k]*rbin)[ring].sum()) for k in prof}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.0))
    P = np.linspace(0.5, 3.5, 301)
    a.plot(P, (n_xe(LAM_REF, P)-1)*1e3, color='#2171b5', lw=2.2, label='Xe')
    a.axhline(c4*1e3, color='#e6550d', lw=2.2, ls='--', label='C$_4$F$_{10}$, 1 bar')
    a.axvline(Pm, color='grey', lw=1, ls=':'); a.text(Pm+0.06, 0.4, f'{Pm:.2f} bar', color='grey')
    a.set_xlabel('Xe pressure [bar]'); a.set_ylabel('$(n-1)\\times10^3$')
    a.legend(frameon=False, loc='upper left', handlelength=1.6); a.set_title('refractive index, %g nm' % LAM_REF, fontsize=14)
    for k, c, ls, lab in (('xe2', '#2171b5', '-', 'Xe, 2 bar'), ('c4f10', '#e6550d', '--', 'C$_4$F$_{10}$, 1 bar')):
        b.step(rc, prof[k], where='mid', color=c, ls=ls, lw=2.2, label=f'{lab}: {nring[k]:.1f} photons')
    b.set_xlim(9.8, 11.4); b.set_xlabel('radius on the sensor [mm]'); b.set_ylabel('photons / mm')
    b.set_ylim(0, 165); b.set_xticks([10.0, 10.5, 11.0])
    b.legend(frameon=False, loc='upper right', handlelength=1.6); b.set_title('gas ring, vertical muon', fontsize=14)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    print(f'equal index at {Pm:.3f} bar; ring photons FT x QE: Xe 2 bar {nring["xe2"]:.2f}, C4F10 {nring["c4f10"]:.2f}')
    tc.save(fig, out, 'xe_vs_c4f10.png', 200)


def fig_qe_pde(args, out):
    tc.style({'font.size': 16})
    lam = np.linspace(200, 900, 1401); E = HC/lam
    fig, a = plt.subplots(figsize=(5.2, 3.6))
    a.plot(lam, 100*qe_arc(E), color='#7c3aed', lw=2.6, label='ARC simulation')
    a.plot(lam, 100*pde_s13361(E), color='#0e7490', lw=2.6, label='DRD4 WP3.3 board')
    a.set_xlabel('wavelength [nm]'); a.set_ylabel('detection efficiency [%]'); a.set_ylim(0, 75); a.set_xlim(200, 900)
    a.legend(frameon=False, loc='upper right', handlelength=1.4); a.grid(alpha=.3)
    plt.tight_layout(pad=0.3)
    tc.save(fig, out, 'qe_vs_pde.png', 220, facecolor='white')


def fig_acceptance(args, out):
    FS = 15
    tc.style({'font.size': FS})
    r = dict(np.load(args.toy))
    rec = json.loads(str(r.pop(provenance.KEY))) if provenance.KEY in r else {}
    P = rec.get('args', {}).get('pressure', args.pressure)
    bins = np.arange(0, 32, 2.0); c = 0.5*(bins[1:]+bins[:-1]); idx = np.digitize(r['th'], bins)-1
    mean_na = binned_mean(r['na'], idx, len(c)); mean_ng = binned_mean(r['ng'], idx, len(c))
    ng = Radiator(P, model=args.xe_index).n(LAM_REF); na = aerogel_index(ng, porosity=args.porosity)
    print('acceptance: pressure %g bar, tile index with Xe %.6f' % (P, na))
    fig, ax = plt.subplots(1, 3, figsize=(11.2, 3.3), gridspec_kw={'width_ratios': [1.25, 1, 1]})
    a = ax[0]
    a.plot(c, mean_ng, '-o', color=GAS, ms=4, label='gas (Xe %g bar)' % P)
    a.plot(c, mean_na, '-o', color=AEROGEL, ms=4, label='aerogel')
    a.set_xlabel('muon zenith angle [deg]'); a.set_ylabel('photons on the board')
    a2 = a.twinx(); h, _ = np.histogram(r['th'], bins)
    bars = a2.bar(c, h/h.sum(), width=1.8, color=LIGHT, alpha=.3, zorder=0, label='muons per 2°')
    a2.set_ylabel('fraction of muons', color=MUTED); a2.set_ylim(0, 0.4); a2.tick_params(labelsize=FS-1)
    a.set_zorder(a2.get_zorder()+1); a.patch.set_visible(False); a.grid(alpha=.3)
    hl, ll = a.get_legend_handles_labels()
    a.legend(hl+[bars], ll+[bars.get_label()], fontsize=FS-1, loc='upper right', frameon=False)
    a.tick_params(labelsize=FS-1)
    toy = MirrorToy(Mirror(MIRROR_R, MIRROR_D), Sensor(SENSOR_HALF_2IN), Aerogel(n=na), ng)
    hs = SENSOR_HALF_PROTO
    rng = np.random.default_rng(11)
    for j, (thmu, lab) in enumerate(((3, 'μ at 3°'), (12, 'μ at 12°'))):
        b = ax[1+j]
        b.add_patch(plt.Rectangle((-hs, -hs), 2*hs, 2*hs, fill=False, ec=INK, lw=1.3))
        for k in range(4):
            ph = rng.uniform(0, 2*np.pi); th = np.radians(thmu)
            u = np.array([[np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), -np.cos(th)]])
            p0 = np.array([[rng.uniform(-15, 15), rng.uniform(-15, 15), toy.f]])
            phi = np.linspace(0, 2*np.pi, 360, endpoint=False)
            for kind, col in (('aero', AEROGEL), ('gas', GAS)):
                for frac in (0.25, 0.5, 0.75):
                    if kind == 'aero':
                        pe = p0+frac*toy.T/np.cos(th)*u
                        pb, dg, okb = toy.aerogel_exit(pe, u, phi); xy, ok = toy.image(pb, dg); ok &= okb
                    else:
                        pe = p0+(toy.T/np.cos(th)+frac*(toy.f-toy.T)/np.cos(th))*u
                        xy, ok = toy.gas_image(pe, u, phi)
                    b.plot(xy[0][ok[0], 0], xy[0][ok[0], 1], '.', ms=1.5, color=col)
        b.set_xlim(-30, 30); b.set_ylim(-30, 30); b.set_aspect('equal')
        b.set_title(lab, fontsize=FS)
        b.set_xlabel('x [mm]'); b.set_ylabel('y [mm]'); b.tick_params(labelsize=FS-1)
    plt.tight_layout(pad=0.3, w_pad=0.6)
    tc.save(fig, out, 'acceptance_vs_angle.png', 200, facecolor='white')


def fig_rayleigh(args, out):
    FS = 17
    tc.style({'font.size': FS, 'axes.titlesize': FS+1, 'axes.labelsize': FS}, effects=True)
    import sketch_effects as se
    CHUNK, NCHUNK = 50000, 40
    g = se.GASES[se.REF_GAS]
    mc = se.run_mc(((se.REF_GAS, g, None), (se.REF_GAS+'_ray', g, Rayleigh())), CHUNK, NCHUNK, args.nproc, args.seed)
    s1 = mc[se.REF_GAS+'_ray']; lay = s1['layout']
    zt0, zt1, zs = lay.z_tile_bottom, lay.z_tile_top, lay.z_sensor
    isc = tracer.CLASSES.index('scattered')
    rad = s1['radial'][0]
    ring = rad[0, 0].sum()*se.R_BIN; halo_g = rad[0, isc].sum()*se.R_BIN; gas_all = rad[0].sum()*se.R_BIN
    print('rayleigh: halo fraction of the gas light on the sensor %.2f %%; ring %.2f, halo %.2f photons per muon'
          % (100*halo_g/gas_all, ring, halo_g))
    fig = plt.figure(figsize=(14.4, 5.1))
    # (a) photon paths, the selection and seed of sketch_effects figure 9
    lo, hi = qe_band()
    rng = np.random.default_rng(args.seed+se.SEED['rayleigh'])
    spectra = {'gas': PhotonSpectrum(lay.gas.index, lo, hi), 'tile': PhotonSpectrum(lay.tile_index.index, lo, hi)}
    ph, e = sim.onaxis_muon(lay, rng, spectra, se.N_REC, se.N_REC, record=True)
    sel = se.pick_halo_paths(lay, ph, e)
    ax = fig.add_axes([0.045, 0.14, 0.40, 0.58])
    XL = (-2.0, 16.0); ZL = (zt0-1.8, zs+1.0)
    se.draw_layout(ax, lay, XL, mirror=False, sensor_t=0.5)
    ax.plot([0, 0], [ZL[0], zs], color=se.INK, lw=1.8, zorder=5)
    ax.annotate('', xy=(0, ZL[0]+0.1), xytext=(0, ZL[0]+1.2), arrowprops=dict(arrowstyle='-|>', color=se.INK, lw=1.8), zorder=5)

    def draw(k, color, lw=1.6, skip_first=False, marker=True):
        pts = np.asarray(e['path'][k])
        se.ray(ax, pts, color, ls='-', lw=lw, arrows=tuple(range(len(pts)-1)))
        if marker:
            sv = se.scatter_vertices(pts, zt0, zt1, skip_first)
            ax.plot(sv[:, 0], sv[:, 2], '*', color=color, mec=se.INK, mew=0.6, ms=16, zorder=6)
    for k in sel['direct']:
        draw(k, se.GAS, marker=False)
    for k in sel['gas']:
        draw(k, se.SC_COL)
    for k in sel['gap']:
        draw(k, se.SC_COL)
    for k in sel['aero']:
        draw(k, se.AEROGEL, lw=1.8, skip_first=True)
    ax.text(XL[0]+0.3, 0.5*(zt0+zt1), 'aerogel\ntile', fontsize=FS, color='#92400e', va='center')
    ax.text(XL[1]-0.2, zs-0.45, 'board', color=se.INK, fontsize=FS, ha='right', va='top', bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.5), zorder=7)
    ax.set_xlim(*XL); ax.set_ylim(*ZL); ax.set_aspect('equal')
    ax.set_xticks([0, 5, 10, 15]); ax.set_yticks([])
    ax.set_xlabel('x [mm]')
    ax.set_title('photon paths in the tile', loc='left')
    # (b) where the light lands
    rc = (np.arange(rad.shape[-1])+0.5)*se.R_BIN
    bx = fig.add_axes([0.56, 0.16, 0.42, 0.56])
    k = se.R_REBIN_HALO
    for y, c in ((rad[0, 0], se.GAS), (rad[0, isc], se.SC_COL), (rad[1, isc], se.AEROGEL)):
        bx.step(se.rebin(rc, k), np.maximum(se.rebin(y, k), 1e-9), where='mid', color=c, ls='-', lw=2.0)
    bx.axvline(BOARD_PACKAGE, color=se.MUTED, lw=1.0, ls=':')
    bx.text(BOARD_PACKAGE-0.4, 0.97, 'board\nedge', transform=bx.get_xaxis_transform(), fontsize=FS, color=se.MUTED, ha='right', va='top')
    bx.set_yscale('log'); bx.set_xlim(0, se.R_MAX); bx.set_ylim(1e-4, 3*se.rebin(rad[0, 0], k).max())
    bx.set_xlabel('radius on the board [mm]'); bx.set_ylabel('photons per mm per muon')
    fig.legend(handles=[Line2D([], [], color=se.GAS, lw=2.5, label='gas light, unscattered (ring)'),
                        Line2D([], [], color=se.SC_COL, lw=2.5, label='gas light, scattered in the tile'),
                        Line2D([], [], color=se.AEROGEL, lw=2.5, label='aerogel light, scattered in the tile'),
                        Line2D([], [], marker='*', color='none', ms=15, mfc='white', mec=se.INK, mew=0.8, label='scattering point'),
                        Line2D([], [], color=se.INK, lw=2.0, marker='>', ms=7, markevery=[1], label='muon')],
               loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=FS, frameon=False, columnspacing=1.6, handlelength=2.2)
    bx.grid(alpha=.3, which='major')
    bx.set_title('where the light lands', loc='left')
    tc.save(fig, out, 'rayleigh_tile.png', 200, facecolor='white')


def main():
    p = tc.parser(__doc__, FIGURES)
    p.add_argument('--hitmap', type=Path, default=None, help='hitmap_onaxis.npz of studies/hitmap_onaxis.py (default <outdir>/hitmap_onaxis.npz)')
    p.add_argument('--toy', type=Path, default=None, help='toy_76.npz of studies/toy_aerogel.py (default <outdir>/toy_76.npz); '
                   'pressure from its provenance record, --pressure only for inputs without one')
    p.add_argument('--nproc', type=int, default=8, help='worker processes of the rayleigh Monte Carlo (default %(default)s)')
    p.add_argument('--seed', type=int, default=20261010, help='master seed of the rayleigh Monte Carlo (default %(default)s, as sketch_effects.py)')
    tc.cli.pressure(tc.cli.porosity(tc.cli.xe_index(p)))
    args = p.parse_args()
    out = tc.outdir(args)
    args.hitmap = args.hitmap or out/'hitmap_onaxis.npz'
    args.toy = args.toy or out/'toy_76.npz'
    for name in tc.selected(args, FIGURES):
        globals()['fig_'+name](args, out)


if __name__ == '__main__':
    main()
