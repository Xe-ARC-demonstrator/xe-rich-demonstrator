"""Set-up sketches of the status talk (October 2026); geometry from the xerich constants and layouts, no Monte Carlo.

Figures (--only NAME ..., default all), written to --outdir:
  arc_cell        arc_cell_rings.png: ARC central-barrel cell (k4geo ARC_o1_v01) with the gas and aerogel rings of a
                  track along the cell axis; side view and sensor plane
  sipm_board      sipm_board.png: front view of the SiPM board (layout.Board), with a zoom on the pad pitch and the gap
                  between the arrays
  footprint       aerogel_footprint.png: configuration 5, vertical muon on the axis: gas and aerogel ring radii on the
                  board and the side view in which the aerogel light misses the mirror
  board_tile_zoom board_tile_zoom.png: side view of the board region of configuration 5 (cooling plate, SiPM, gap, tile)
  configurations  configurations.png: side views of the five configurations at Xe P_REF (gap 50 mm in configuration 4)
  sim_chain       sim_chain.png: schematic (not to scale) of the simulation chain, numbered steps 1-6
  trigger         trigger.png: trigger counters of studies/cosmic_rates.py, side view to scale and top view
  window          window_cherenkov.png: the muon's own Cherenkov light in the SiPM protective window (sim.window_cluster)
  open_questions  open_questions.png: schematic of two open questions: the Xe temperature in the box and the gas filling
                  of the tile pores
  setup           setup_schematic.png: schematic (not to scale) of the set-up: pressure box with the SiPM board, aerogel
                  tile and mirrors, trigger counters, cooling lines, thermometers and the Xe gas system
"""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle

import talk_common as tc
from talk_common import plt
from xerich.cherenkov import theta_xe
from xerich.constants import (AEROGEL_N_AIR, AEROGEL_T, BOARD_PACKAGE, HC, MIRROR_D, MIRROR_R, MIRROR_SHORT_F, P_REF,
                              PIXEL_PITCH, SENSOR_HALF_2IN, THETA_AERO_GAS, WINDOW_N, WINDOW_T)
from xerich.layout import Aerogel, Board, Mirror, Phase1Layout, Sensor
from xerich.media import AEROGEL_K4GEO_E_EV, AEROGEL_K4GEO_N, N_AIR, aerogel_index_air, n_c4f10, n_xe, xenon
from xerich.plotting import AEROGEL, GAS, INK, MIRROR, MUTED, SCINT, SCINT_EDGE

FIGURES = ('arc_cell', 'sipm_board', 'footprint', 'board_tile_zoom', 'configurations', 'sim_chain', 'trigger', 'window',
           'open_questions', 'setup')
LAM_REF = tc.sketch_effects().LAM0    # wavelength of the indices and drawn angles [nm]


# ------------------------------------------------------------------ ARC cell
def fig_arc_cell(out):
    """ARC central-barrel cell, k4geo ARC_o1_v01 (Pezzulo et al., JINST 21 C06015): gas and aerogel rays of a track along
    the cell axis, sensor in the focal plane; indices at 400 nm from the ARC tables (media)."""
    tc.style()
    R_MIR, F = 369.0, 184.5            # mirror radius of curvature and focal length [mm], central barrel cell (design record section 3)
    HALF_CELL, DEPTH = 128.5, 200.0    # half flat-to-flat (25.7 cm) and radial depth of the cell [mm] (design record section 3)
    HALF_SENS, AER_T = 40.0, 10.0      # 8 x 8 cm sensor, aerogel thickness [mm] (design record section 3)
    AER_GAP = 7.6                      # gap between the aerogel and the sensor [mm], illustrative
    N_AER = float(np.interp(HC/LAM_REF, AEROGEL_K4GEO_E_EV, AEROGEL_K4GEO_N))   # ARC aerogel table (unscaled)
    N_GAS = float(n_c4f10(LAM_REF))   # ARC C4F10 table
    Z_V = -F                            # mirror vertex below the sensor plane (z = 0): the sensor sits at the focus
    C = np.array([0.0, Z_V+R_MIR])      # sphere centre
    th_gas = np.arccos(1/N_GAS)
    th_a = np.arccos(1/N_AER); th_ag = np.arcsin(N_AER*np.sin(th_a)/N_GAS)   # in the tile, then refracted into the gas
    FS = 15
    CG, CA, CS = '#3182bd', '#31a354', '#e6550d'

    def trace(x0, z0, th):
        d = np.array([np.sin(th), -np.cos(th)]); p = np.array([x0, z0])
        b = d@(p-C); c = (p-C)@(p-C)-R_MIR**2; s = -b+np.sqrt(b*b-c)          # far (lower) intersection
        q = p+s*d; n = (q-C)/R_MIR; d2 = d-2*(d@n)*n; t = (0-q[1])/d2[1]
        return p, q, q+t*d2

    fig = plt.figure(figsize=(6.0, 3.6))
    a1 = fig.add_axes([0.0, 0.0, 0.52, 1.0]); a2 = fig.add_axes([0.545, 0.0, 0.455, 0.88])
    a1.add_patch(Rectangle((-HALF_CELL, Z_V-8), 2*HALF_CELL, DEPTH, fill=False, ec='0.6', lw=1.2, ls='--'))
    xm = np.linspace(-HALF_CELL, HALF_CELL, 300); a1.plot(xm, C[1]-np.sqrt(R_MIR**2-xm**2), color='0.25', lw=3)
    a1.add_patch(Rectangle((-HALF_CELL, -AER_GAP-AER_T), 2*HALF_CELL, AER_T, color='#9ecae1', alpha=.6))
    a1.add_patch(Rectangle((-HALF_SENS, 0), 2*HALF_SENS, 3, color=CS))
    a1.plot([0, 0], [25, Z_V-10], color='k', lw=2); a1.annotate('', (0, Z_V+30), (0, Z_V+60), arrowprops=dict(arrowstyle='->', lw=2))
    land = {}
    for sg in (1, -1):
        for z0 in (-AER_GAP-0.5*AER_T,):                       # aerogel photons: mid-depth emission, refracted at the exit face
            z1 = -AER_GAP-AER_T; x1 = sg*(z0-z1)*np.tan(th_a)
            p, q, e = trace(x1, z1, sg*th_ag); a1.plot([0, x1, q[0], e[0]], [z0, z1, q[1], e[1]], color=CA, lw=1.6)
            land['aerogel'] = abs(e[0])
        for z0 in (-30, -80, -130):                            # gas photons along the track
            p, q, e = trace(0, z0, sg*th_gas); a1.plot([0, q[0], e[0]], [z0, q[1], e[1]], color=CG, lw=1.2)
            land.setdefault('gas', []).append(abs(e[0]))
    a1.text(HALF_CELL-4, -AER_GAP-AER_T/2, 'aerogel', ha='right', va='center', fontsize=FS)
    a1.text(HALF_SENS+4, 4, 'SiPM', fontsize=FS, color=CS, va='bottom')
    a1.text(0, Z_V-14, 'mirror', ha='center', va='top', fontsize=FS)
    a1.text(-HALF_CELL+5, -75, 'C$_4$F$_{10}$', fontsize=FS); a1.text(-5, 14, 'track', fontsize=FS, ha='right')
    a1.plot([HALF_CELL-50, HALF_CELL], [Z_V-30, Z_V-30], color='k', lw=2.0)                  # 5 cm scale bar
    a1.text(HALF_CELL-25, Z_V-36, '5 cm', ha='center', va='top', fontsize=FS)
    a1.set_aspect('equal'); a1.set_xlim(-HALF_CELL-6, HALF_CELL+6); a1.set_ylim(Z_V-62, 30); a1.axis('off')
    r_g = float(np.mean(land['gas'])); r_a = land['aerogel']
    a2.add_patch(Rectangle((-HALF_SENS, -HALF_SENS), 2*HALF_SENS, 2*HALF_SENS, fill=False, ec=CS, lw=2.5))
    a2.add_patch(Circle((0, 0), r_a, fill=False, ec=CA, lw=3)); a2.add_patch(Circle((0, 0), r_g, fill=False, ec=CG, lw=3))
    a2.plot(0, 0, 'k*', ms=10)
    a2.text(0, r_g+11, 'aerogel\nr = %.0f mm' % r_a, ha='center', va='center', fontsize=FS, color=CA, linespacing=1.1)
    a2.text(0, -r_g-11, 'gas\nr = %.1f mm' % r_g, ha='center', va='center', fontsize=FS, color=CG, linespacing=1.1)
    a2.text(0, HALF_SENS+3, 'SiPM plane, 8 × 8 cm', ha='center', va='bottom', fontsize=FS, color=CS)
    a2.set_aspect('equal'); a2.set_xlim(-42, 42); a2.set_ylim(-42, 42); a2.axis('off')
    print('ARC cell: gas ring %.2f mm (theta %.1f mrad), aerogel ring %.2f mm (theta in gas %.1f mrad)'
          % (r_g, 1e3*th_gas, r_a, 1e3*th_ag))
    tc.save(fig, out, 'arc_cell_rings.png', 200, facecolor='white')


# ------------------------------------------------------------------ SiPM board
def fig_sipm_board(out):
    """Front view of the board (layout.Board): board size, pad pitch, pad size and the gap between the arrays."""
    tc.style({'font.size': 15, 'font.family': 'DejaVu Sans'})
    b = Board(); lo = b.pad_lo; P = b.package
    PAD_C, PAD_E, PKG_FILL, ZOOM = '#2563eb', '#1e3a8a', '#e5e7eb', '#be123c'
    FS = 15

    def draw_pads(ax, lw=0.4):
        for x in lo:
            for y in lo:
                ax.add_patch(Rectangle((x, y), b.pad, b.pad, fc=PAD_C, ec=PAD_E, lw=lw, zorder=3))

    def draw_packages(ax, lw=1.2):
        for sx in (-1, 1):
            for sy in (-1, 1):
                ax.add_patch(Rectangle((0 if sx > 0 else -P, 0 if sy > 0 else -P), P, P, fc=PKG_FILL, ec=INK, lw=lw, zorder=1))

    fig = plt.figure(figsize=(5.8, 3.0))
    ax = fig.add_axes([0.0, 0.0, 0.47, 1.0]); ax.set_aspect('equal'); ax.axis('off')
    draw_packages(ax, lw=1.0); draw_pads(ax, lw=0.3)
    ax.set_xlim(-P-2, P+2); ax.set_ylim(-P-12, P+2)
    ax.annotate('', xy=(-P, -P-4), xytext=(P, -P-4), arrowprops=dict(arrowstyle='<->', color=INK, lw=1.5, shrinkA=0, shrinkB=0))
    ax.text(0, -P-6, '%.1f mm' % (2*P), ha='center', va='top', fontsize=FS, color=INK)
    zh = 6.6                                            # half side of the zoomed region [mm]
    ax.add_patch(Rectangle((-zh, -zh), 2*zh, 2*zh, fill=False, ec=ZOOM, lw=2.0, zorder=8))
    ia = fig.add_axes([0.565, 0.16, 0.414, 0.80]); ia.set_aspect('equal')
    draw_packages(ia, lw=1.0); draw_pads(ia, lw=0.8)
    ia.set_xlim(-zh, zh); ia.set_ylim(-zh, zh); ia.set_xticks([]); ia.set_yticks([])
    for sp in ia.spines.values():
        sp.set_edgecolor(ZOOM); sp.set_linewidth(2.2)
    tb = dict(fc=INK, ec='none', pad=1.5)
    c = [lo[b.npad]+b.pad/2, lo[b.npad+1]+b.pad/2]          # centres of two neighbouring pads of the upper-right array
    ia.annotate('', xy=(c[0], 4.6), xytext=(c[1], 4.6), arrowprops=dict(arrowstyle='<->', color='white', lw=2.2, shrinkA=0, shrinkB=0), zorder=9)
    ia.text(2.4, 5.75, 'pitch %.1f mm' % PIXEL_PITCH, ha='center', va='center', fontsize=FS, color='white', bbox=tb, zorder=9)
    ia.annotate('', xy=(lo[b.npad], -1.6), xytext=(lo[b.npad]+b.pad, -1.6), arrowprops=dict(arrowstyle='<->', color='white', lw=2.2, shrinkA=0, shrinkB=0), zorder=9)
    ia.text(2.4, -2.75, 'pixel %.1f mm' % b.pad, ha='center', va='center', fontsize=FS, color='white', bbox=tb, zorder=9)
    gap = lo[b.npad]-(lo[b.npad-1]+b.pad)
    ia.annotate('gap %.1f mm' % gap, xy=(0, -5.0), xytext=(0, -zh-0.6), ha='center', va='top', fontsize=FS, annotation_clip=False,
                arrowprops=dict(arrowstyle='-|>', color=ZOOM, lw=1.6), zorder=9)
    for (xa, ya_), (xb, yb_) in (((zh, zh), (-zh, zh)), ((zh, -zh), (-zh, -zh))):
        fig.add_artist(ConnectionPatch((xa, ya_), (xb, yb_), 'data', 'data', axesA=ax, axesB=ia, color=ZOOM, lw=1.3, ls='--'))
    print('board %.1f mm, %d pads, pitch %g mm, pad %g mm, gap between arrays %.1f mm' % (2*P, b.npads, PIXEL_PITCH, b.pad, gap))
    tc.save(fig, out, 'sipm_board.png', 200, facecolor='white')


# ------------------------------------------------------------------ aerogel ring footprint, configuration 5
def fig_footprint(out):
    """Configuration 5, vertical muon on the axis: the aerogel ring lies outside the board and its light misses the mirror."""
    tc.style({'font.size': 15, 'font.family': 'DejaVu Sans'}, effects=True)
    import sketch_effects as se
    FS = 15
    gas = xenon(P_REF)
    lay = Phase1Layout(Mirror(MIRROR_R, MIRROR_D), Sensor(SENSOR_HALF_2IN, model='board'), gas, Aerogel(AEROGEL_N_AIR))
    b = Board(); f = lay.mirror.f; R = lay.mirror.R; a_m = lay.mirror.D/2
    th_g = theta_xe(P_REF); r_gas = f*np.tan(th_g)
    th_a_in = np.arccos(1/lay.tile.n); n_g = float(gas.n(se.LAM0))
    th_a_gas = np.arcsin(lay.tile.n*np.sin(th_a_in)/n_g)
    r_aero = f*np.tan(THETA_AERO_GAS)
    zs, zt0, zt1 = lay.z_sensor, lay.z_tile_bottom, lay.z_tile_top
    print('footprint: f %g mm, gas ring %.2f mm, aerogel ring %.2f mm, mirror radius %g mm' % (f, r_gas, r_aero, a_m))
    GCOL, ACOL, ADARK = GAS, AEROGEL, '#b45309'
    W, H = 6.4, 3.3
    fig = plt.figure(figsize=(W, H))
    # (a) front view: square axes of full height on the left
    ax = fig.add_axes([0.0, 0.0, H/W, 1.0]); ax.set_aspect('equal'); ax.axis('off')
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax.add_patch(Rectangle((0 if sx > 0 else -b.package, 0 if sy > 0 else -b.package), b.package, b.package, fc='#e5e7eb', ec=INK, lw=1.2, zorder=1))
    for x in b.pad_lo:
        for y in b.pad_lo:
            ax.add_patch(Rectangle((x, y), b.pad, b.pad, fc='#bfd2f7', ec='none', zorder=2))
    t = np.linspace(0, 2*np.pi, 400)
    ax.plot(r_gas*np.cos(t), r_gas*np.sin(t), color=GCOL, lw=3.0, zorder=5)
    ax.plot(r_aero*np.cos(t), r_aero*np.sin(t), color=ACOL, lw=3.0, ls=(0, (5, 3)), zorder=5)
    L = r_aero+2.5
    ax.set_xlim(-L, L); ax.set_ylim(-L, L)
    ax.annotate('', xy=(r_gas*np.cos(0.8), r_gas*np.sin(0.8)), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=GCOL, lw=1.6), zorder=6)
    ax.text(r_gas*np.cos(0.8)+0.5, r_gas*np.sin(0.8)+1.0, '%.1f mm' % r_gas, color=GCOL, fontsize=FS, ha='left', va='bottom', zorder=7,
            bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.85))
    ax.text(0, -r_gas-1.5, 'gas ring', color=GCOL, fontsize=FS, ha='center', va='top', zorder=7, bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.85))
    ang = np.radians(-20)
    ax.annotate('', xy=(r_aero*np.cos(ang), r_aero*np.sin(ang)), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=ACOL, lw=1.6), zorder=6)
    ax.text(r_aero*np.cos(ang)+3.5, r_aero*np.sin(ang), '%.1f mm' % r_aero, color=ADARK, fontsize=FS, ha='left', va='center', clip_on=False)
    ax.text(0, b.package+2.0, 'aerogel ring\n(not imaged)', color=ADARK, fontsize=FS, ha='center', va='bottom', linespacing=1.05)
    ax.text(0, -b.package-2.0, 'SiPM board', color=INK, fontsize=FS, ha='center', va='top')
    # (b) side view at the right edge; its labels sit in the gutter on its left
    XL, ZL = (-58, 58), (-12, 222)
    wb = H*(XL[1]-XL[0])/(ZL[1]-ZL[0])          # width [in] of the side view at equal aspect over the full height
    bx = fig.add_axes([1-wb/W, 0.0, wb/W, 1.0]); bx.set_aspect('equal')
    bx.axis('off'); bx.set_xlim(*XL); bx.set_ylim(*ZL)
    bx.add_patch(Rectangle((XL[0], ZL[0]), XL[1]-XL[0], ZL[1]-ZL[0], fc=se.GAS_FILL, ec='none', zorder=0))
    h = lay.tile.half
    bx.add_patch(Rectangle((-h, zt0), 2*h, zt1-zt0, fc=se.TILE_FILL, ec=ACOL, lw=1.2, zorder=1))
    hs = b.half
    bx.add_patch(Rectangle((-hs, zs), 2*hs, 3.5, fc=se.SENSOR_C, ec=se.SENSOR_C, zorder=4))
    xs = np.linspace(-57, 57, 600); bx.plot(xs, R-np.sqrt(R*R-xs**2), color=MIRROR, lw=1.0, ls=(0, (4, 3)), alpha=.7, zorder=2)
    xm = np.linspace(-a_m, a_m, 300); bx.plot(xm, R-np.sqrt(R*R-xm**2), color=MIRROR, lw=4.0, zorder=3, solid_capstyle='butt')

    def sph_hit(p, d):
        c = np.array([0, R]); q = p-c; bb = q@d; s = -bb+np.sqrt(bb*bb-(q@q-R*R)); return p+s*d

    def aero_ray(ze):
        p = np.array([0.0, ze]); d1 = np.array([np.sin(th_a_in), -np.cos(th_a_in)])
        pb = p+d1*((ze-zt0)/np.cos(th_a_in))
        d2 = np.array([np.sin(th_a_gas), -np.cos(th_a_gas)]); pe = sph_hit(pb, d2)
        return p, pb, pe

    for ze in (zt0+0.2, 0.5*(zt0+zt1), zt1-0.2):
        p, pb, pe = aero_ray(ze)
        for sgn in (1, -1):
            bx.plot([sgn*p[0], sgn*pb[0], sgn*pe[0]], [p[1], pb[1], pe[1]], color=ACOL, lw=1.6, zorder=5)
            bx.plot(sgn*pe[0], pe[1], 'x', color=ADARK, ms=9, mew=2.5, zorder=6)
    zg = 100.0; p = np.array([0.0, zg]); d = np.array([np.sin(th_g), -np.cos(th_g)]); pm = sph_hit(p, d)
    nrm = (np.array([0, R])-pm)/R; dr = d-2*(d@nrm)*nrm; pe = pm+dr*((zs-pm[1])/dr[1])
    for sgn in (1, -1):
        bx.plot([0, sgn*pm[0], sgn*pe[0]], [zg, pm[1], pe[1]], color=GCOL, lw=1.6, zorder=5)
    bx.annotate('', xy=(0, 2), xytext=(0, 218), arrowprops=dict(arrowstyle='-|>', color=INK, lw=2.0), zorder=7)
    bx.text(4, 150, 'μ', fontsize=FS+3, color=INK, va='center', ha='left')
    kw = dict(ha='right', va='center', fontsize=FS, clip_on=False)
    bx.text(XL[0]-3, zs+2, 'SiPM board', color=INK, **kw)
    bx.text(XL[0]-3, 0.5*(zt0+zt1)-14, 'aerogel tile', color=ADARK, **kw)
    bx.text(XL[0]-3, 4, 'mirror', color=MIRROR, **kw)
    tc.save(fig, out, 'aerogel_footprint.png', 200, facecolor='white')


# ------------------------------------------------------------------ board region, configuration 5
def fig_board_tile_zoom(out):
    """Side view (to scale, mm) of the board region of configuration 5: cooling plate (the board's ceramic baseboard with
    internal coolant channels, 3 mm thick: "2 x 2 in2, 3 mm-thick substrate", Pezzulo et al., JINST 21 C06015, section 4
    and figure 3; run at -20 C, design record section 4), SiPM arrays (thickness drawn 1.5 mm), the tile 1 mm in front of
    the board, Xe at P_REF; gas light returning to the ring radius f tan(theta_xe), aerogel light at THETA_AERO_GAS."""
    tc.style()
    XE_BG = '#eaf2fd'
    TILE_FILL, TILE_EDGE = '#fde3c0', '#d9822b'
    SIPM = '#2456d6'
    PLATE = '#b9c2cc'
    GAS_C, AERO_C = '#2a6be0', '#d97706'
    FS = 11
    lay = Phase1Layout(Mirror(MIRROR_R, MIRROR_D), Sensor(SENSOR_HALF_2IN, model='board'), xenon(P_REF), Aerogel(AEROGEL_N_AIR))
    b = Board()
    W = 2*BOARD_PACKAGE                                   # board width [mm]
    G = (b.pad_lo[b.npad]-(b.pad_lo[b.npad-1]+b.pad))/2   # half gap between the arrays at the board centre [mm]
    r_gas = lay.mirror.f*np.tan(theta_xe(P_REF))          # gas-ring radius [mm]
    y_tile0, y_tile1 = 0.0, AEROGEL_T
    y_sipm0 = y_tile1+lay.gap; y_sipm1 = y_sipm0+1.5
    y_plate1 = y_sipm1+3.0
    X0, X1, Y0, Y1 = -17.0, 66.0, -16.0, 19.0

    fig, ax = plt.subplots(figsize=(5.0, 2.35))
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.add_patch(Rectangle((X0, Y0), X1-X0, Y1-Y0, color=XE_BG, zorder=0))
    # cooling plate with coolant channels (the board continues to the left, out of the zoom)
    ax.add_patch(Rectangle((X0, y_sipm1), W/2-X0, y_plate1-y_sipm1, fc=PLATE, ec='#56606b', lw=1, zorder=2))
    for xc in (-12.0, 0.0, 12.0):
        ax.add_patch(FancyBboxPatch((xc-3.0, 13.4), 6.0, 1.2, boxstyle='round,pad=0,rounding_size=0.5', fc='#8fc3ef', ec='none', zorder=3))
    # SiPM arrays (side view), 2 G apart at the board centre
    ax.add_patch(Rectangle((X0, y_sipm0), -G-X0, y_sipm1-y_sipm0, fc=SIPM, ec='none', zorder=2))
    ax.add_patch(Rectangle((G, y_sipm0), W/2-G, y_sipm1-y_sipm0, fc=SIPM, ec='none', zorder=2))
    # aerogel tile
    ax.add_patch(Rectangle((X0, y_tile0), W/2-X0, y_tile1-y_tile0, fc=TILE_FILL, ec=TILE_EDGE, lw=1.5, zorder=2))
    # gas-ring light returning from the mirror to the ring
    for s in (-1, 1):
        ax.annotate('', xy=(s*r_gas, y_sipm0), xytext=(s*(r_gas+3.0), Y0),
                    arrowprops=dict(arrowstyle='-|>', color=GAS_C, lw=1.8, mutation_scale=12), zorder=4)
    # aerogel Cherenkov light from the tile, forward (down)
    for ye in (8.0, 3.0):
        for s in (-1, 1):
            ax.plot([0, s*(ye-Y0)*np.tan(THETA_AERO_GAS)], [ye, Y0], color=AERO_C, lw=1.6, zorder=4)
    # muon
    ax.annotate('', xy=(0, Y0), xytext=(0, Y1), arrowprops=dict(arrowstyle='-|>', color='k', lw=1.6, mutation_scale=12), zorder=5)
    ax.text(1.0, 16.6, r'$\mu$', fontsize=FS, zorder=5)
    xl = 30.0

    def label(y_obj, y_txt, text, color='k'):
        ax.plot([W/2, xl-0.8], [y_obj, y_txt], color='#56606b', lw=0.8, zorder=1)
        ax.text(xl, y_txt, text, fontsize=FS, va='center', color=color, linespacing=1.0)
    label(14.0, 16.4, 'cooling plate, −20 °C')
    label(11.75, 12.2, 'SiPM', color=SIPM)
    label(10.5, 8.2, '%g mm gap' % lay.gap)
    label(5.0, 4.2, 'aerogel, %g cm' % (AEROGEL_T/10), color=TILE_EDGE)
    ax.text(xl, -3.4, 'gas light', fontsize=FS, va='center', color=GAS_C)
    ax.text(xl, -7.6, 'aerogel light', fontsize=FS, va='center', color=AERO_C)
    ax.text(xl, -11.8, 'Xe, %g bar' % P_REF, fontsize=FS, va='center', color='#3a4a5c')
    print('board tile zoom: gas ring %.2f mm, aerogel angle %g mrad' % (r_gas, 1e3*THETA_AERO_GAS))
    tc.save(fig, out, 'board_tile_zoom.png', 250, bbox_inches='tight', pad_inches=0.02)


# ------------------------------------------------------------------ the five configurations
def config_angles(gas, pore):
    """Tile index, gas index, angle in the tile and refracted angle in the gas at LAM_REF, beta = 1, for gas 'air' or
    'xe<P>'; pore: tile index with the pore gas (media.aerogel_index_air, porosity 0.935 relative to air)."""
    ng = N_AIR if gas == 'air' else float(n_xe(LAM_REF, float(gas[2:])))
    na = float(aerogel_index_air(ng)) if pore else AEROGEL_N_AIR
    ta = np.arccos(1/na)
    return dict(n_aero=na, n_gas=ng, theta_aero=float(ta), theta_gas=float(np.arcsin(na*np.sin(ta)/ng)))


def fig_configurations(out):
    """Side views of the five configurations, Xe at P_REF: 1 and 5 with the f = 203.2 mm mirror, 2 (air) and 3 (Xe) with
    the f = 50.8 mm mirror, 4 (proximity focusing, gap 50 mm) in air and Xe; rays at 400 nm."""
    tc.style()
    INK0, INK2, SURF = '#0b0b0b', '#52514e', '#ffffff'
    SK_GAS, SK_AERO, SK_MIR, SK_SIPM = '#2563eb', '#d97706', '#475569', '#1f2933'
    SK_XE, SK_AIR, SK_TILE = '#dce8fa', '#ecebe6', '#f8deb4'
    FT, FL, FS = 24, 22, 22            # title, legend, small text [pt]
    GAP4 = 50.0                        # proximity gap of configuration 4 [mm]

    def mirror_hit(p, u, R):
        C = np.array([0.0, R]); q = p-C; b = q@u; s = -b+np.sqrt(b*b-(q@q-R*R))
        m = p+s*u; nrm = (m-C)/R
        return m, u-2*(u@nrm)*nrm

    def to_z(p, u, z):
        return p+(z-p[1])/u[1]*u

    def refract(u, n1, n2, up):
        sx = u[0]*n1/n2
        return np.array([sx, np.sqrt(1-sx*sx)*(1 if up else -1)])

    def box(ax, x0, x1, z0, z1, fc, ec=None, lw=0.0, z=1):
        ax.add_patch(Rectangle((x0, z0), x1-x0, z1-z0, facecolor=fc, edgecolor=ec or fc, lw=lw, zorder=z))

    def muon(ax, ztop, zbot):
        ax.annotate('', xy=(0, zbot), xytext=(0, ztop), arrowprops=dict(arrowstyle='-|>', color=INK0, lw=1.8), zorder=6)

    def scale(ax, x0, z0, L):
        ax.plot([x0, x0+L], [z0, z0], color=INK0, lw=2.0, zorder=6)
        ax.annotate('%g mm' % L, xy=(x0+L/2, z0), xytext=(0, -10), textcoords='offset points', ha='center', va='top', fontsize=FS,
                    color=INK0, annotation_clip=False)

    def mirror_panel(ax, f, D, gas_fc, tile, gas_rays, aero, aero_ng, title, sc):
        """Mirror vertex at z = 0, SiPM board at z = f, optional tile 1 mm below the board."""
        zt, zb = f-1.0, f-1.0-AEROGEL_T
        xr = 56.0 if f > 100 else max(D/2, SENSOR_HALF_2IN)+8
        box(ax, -xr, xr, -0.06*f, f+0.12*f, gas_fc, z=0)
        x = np.linspace(-D/2, D/2, 200); R = 2*f
        ax.plot(x, R-np.sqrt(R*R-x*x), color=SK_MIR, lw=4.0, solid_capstyle='butt', zorder=4)
        box(ax, -BOARD_PACKAGE, BOARD_PACKAGE, f, f+0.022*f+1.2, SK_SIPM, z=5)
        if tile:
            box(ax, -25.0, 25.0, zb, zt, SK_TILE, ec=SK_AERO, lw=1.0, z=3)
        for ze, th in gas_rays:
            for sgn in (1, -1):
                p = np.array([0.0, ze]); u = np.array([sgn*np.sin(th), -np.cos(th)])
                m, v = mirror_hit(p, u, 2*f); e = to_z(m, v, f)
                ax.plot([p[0], m[0], e[0]], [p[1], m[1], e[1]], color=SK_GAS, lw=1.2, zorder=4)
        if aero is not None:
            na, ta, hit_mirror = aero
            for d in (2.5, 7.5):
                for sgn in (1, -1):
                    p0 = np.array([0.0, zb+d]); p1 = np.array([sgn*d*np.tan(ta), zb])
                    u = refract(np.array([sgn*np.sin(ta), -np.cos(ta)]), na, aero_ng, False)
                    if hit_mirror:
                        m, v = mirror_hit(p1, u, 2*f)
                        q1 = to_z(m, v, zb); va = refract(v, aero_ng, na, True); q2 = to_z(q1, va, zt)
                        vg = refract(va, na, aero_ng, True); q3 = to_z(q2, vg, f)
                        ax.plot([p0[0], p1[0], m[0], q1[0], q2[0], q3[0]], [p0[1], p1[1], m[1], q1[1], q2[1], q3[1]],
                                color=SK_AERO, lw=1.3, zorder=4)
                    else:
                        q = to_z(p1, u, 0.0)
                        ax.plot([p0[0], p1[0], q[0]], [p0[1], p1[1], q[1]], color=SK_AERO, lw=1.3, ls=(0, (3, 2)), zorder=4)
                        ax.plot(q[0], q[1], marker='x', color=SK_AERO, ms=7, mew=2.0, zorder=5)
        muon(ax, f+0.1*f, -0.05*f)
        ax.set_xlim(-xr, xr); ax.set_ylim(-0.06*f-0.10*f, f+0.12*f)
        scale(ax, -xr+0.30*xr, -0.1*f, sc)
        ax.set_title(title, fontsize=FT, color=INK0, loc='left')

    def prox_panel(ax, gap, gas_fc, na, ng, ta, title):
        """Proximity focusing: board top face at z = 0, tile from z = gap to gap + AEROGEL_T."""
        xr = 33.0
        box(ax, -xr, xr, -4, gap+16, gas_fc, z=0)
        box(ax, -BOARD_PACKAGE, BOARD_PACKAGE, -2.2, 0.0, SK_SIPM, z=5)
        box(ax, -25.0, 25.0, gap, gap+AEROGEL_T, SK_TILE, ec=SK_AERO, lw=1.0, z=3)
        for d in (1.5, 5.0, 8.5):
            for sgn in (1, -1):
                p0 = np.array([0.0, gap+d]); p1 = np.array([sgn*d*np.tan(ta), gap])
                u = refract(np.array([sgn*np.sin(ta), -np.cos(ta)]), na, ng, False); q = to_z(p1, u, 0.0)
                ax.plot([p0[0], p1[0], q[0]], [p0[1], p1[1], q[1]], color=SK_AERO, lw=1.3, zorder=4)
        muon(ax, gap+15, -3.5)
        ax.set_xlim(-xr, xr); ax.set_ylim(-14, gap+16)
        scale(ax, -xr+3, -8.0, 20)
        ax.set_title(title, fontsize=FT, color=INK0, loc='left')

    xe = 'xe%g' % P_REF
    a_air, a_xe = config_angles('air', False), config_angles(xe, True)
    th_gas = float(np.arccos(1/config_angles(xe, False)['n_gas']))
    f1, D1 = MIRROR_R/2, MIRROR_D
    fs, Ds = MIRROR_SHORT_F['43-543']
    big = 2*56.0/(f1*1.26); small = 2*33.4/(fs*1.26)
    H = 7.8                            # canvas height [in]; extra height holds the group headers and the proximity-row gap
    fig = plt.figure(figsize=(10.5, H))
    fig.patch.set_facecolor(SURF)
    gs = fig.add_gridspec(2, 4, width_ratios=[big, big, small*0.5, small*0.5], left=0.01, right=0.995, top=1-2.09/H,
                          bottom=0.30/H, wspace=0.10, hspace=0.80)
    axs = {'1': fig.add_subplot(gs[:, 0]), '5': fig.add_subplot(gs[:, 1]), '2': fig.add_subplot(gs[0, 2]),
           '3': fig.add_subplot(gs[0, 3]), '4a': fig.add_subplot(gs[1, 2]), '4b': fig.add_subplot(gs[1, 3])}
    rays1 = [(60.0, th_gas), (120.0, th_gas), (180.0, th_gas)]
    mirror_panel(axs['1'], f1, D1, SK_XE, False, rays1, None, None, '1  gas only', 20)
    mirror_panel(axs['5'], f1, D1, SK_XE, True, [(z, th_gas) for z, _ in rays1[:2]] + [(170.0, th_gas)],
                 (a_xe['n_aero'], a_xe['theta_aero'], False), a_xe['n_gas'], '5  full set-up', 20)
    mirror_panel(axs['2'], fs, Ds, SK_AIR, True, [], (a_air['n_aero'], a_air['theta_aero'], True), a_air['n_gas'], '2  air', 10)
    mirror_panel(axs['3'], fs, Ds, SK_XE, True, [(12.0, th_gas), (30.0, th_gas)], (a_xe['n_aero'], a_xe['theta_aero'], True),
                 a_xe['n_gas'], '3  Xe', 10)
    prox_panel(axs['4a'], GAP4, SK_AIR, a_air['n_aero'], a_air['n_gas'], a_air['theta_aero'], '4  air')
    prox_panel(axs['4b'], GAP4, SK_XE, a_xe['n_aero'], a_xe['n_gas'], a_xe['theta_aero'], '4  Xe')
    for ax in axs.values():
        ax.set_aspect('equal', adjustable='box'); ax.axis('off')
    handles = [Line2D([], [], color=SK_GAS, lw=2.0, label='gas photons'), Line2D([], [], color=SK_AERO, lw=2.0, label='aerogel photons'),
               Patch(facecolor=SK_TILE, edgecolor=SK_AERO, label='aerogel tile'), Patch(facecolor=SK_SIPM, label='SiPM board'),
               Patch(facecolor=SK_XE, label='Xe'), Patch(facecolor=SK_AIR, label='air')]
    fig.legend(handles=handles, loc='upper left', ncol=3, frameon=False, fontsize=FL, bbox_to_anchor=(0.01, 0.995),
               handlelength=1.4, columnspacing=1.2, handletextpad=0.5)
    fig.canvas.draw()
    pos = {k: a.get_position() for k, a in axs.items()}
    for label, ks in (('20 cm mirror', ('1', '5')), ('short-focus mirror', ('2', '3')), ('proximity focusing', ('4a', '4b'))):
        x0 = min(pos[k].x0 for k in ks); x1 = max(pos[k].x1 for k in ks)
        y = max(pos[k].y1 for k in ks) + 0.42/H
        fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure, color=INK2, lw=1.5))
        fig.text((x0+x1)/2, y+0.05/H, label, ha='center', va='bottom', fontsize=FT-2, color=INK0, fontweight='bold')
    tc.save(fig, out, 'configurations.png', 200, facecolor=SURF)


# ------------------------------------------------------------------ simulation chain
def fig_sim_chain(out):
    """Schematic (not to scale) of the simulation chain: board with its window at the top, tile below it, gas, spherical
    mirror (board in its focal plane); heights, angles and the tile index exaggerated. Numbers 1-6 mark the steps of the
    simulation: 1 muon, 2 gas photons, 3 tile photons (refraction, Fresnel reflection, Rayleigh scattering), 4 mirror
    (reflection or absorption), 5 detection on the board, 6 pad hits."""
    tc.style()
    BOARD_C = '#334155'; PAD = '#94a3b8'; FIRED = '#facc15'; WINDOW_C = '#bfdbfe'; MUTED_C = '#6b7280'
    TILE_FILL = '#fde7c4'; GAS_FILL = '#eef4ff'
    SPEC = LinearSegmentedColormap.from_list('wl', ['#6d28d9', '#2563eb', '#059669', '#ca8a04', '#dc2626'])   # 300 -> 700 nm

    def wl(lam):
        return SPEC((lam-300)/400)

    # geometry [arbitrary units]: mirror vertex at y = 0, centre at (0, R); board (sensor plane) at y = H = R/2
    R = 12.0; H = R/2; MX = 4.4                       # mirror radius of curvature, board height, mirror half width
    BX = 2.2                                          # board and tile half width
    Y_TT = 5.80; Y_TB = 4.90                          # tile top / bottom (thickness exaggerated)
    N_TILE = 1.3                                      # tile index, exaggerated for a visible kink
    TILT = np.radians(20.0)                           # muon angle from the vertical
    X0, Y0 = -2.0, 8.05                               # muon start

    def mir_y(x):
        return R-np.sqrt(R*R-x*x)

    def muon_pt(y):
        return np.array([X0+(Y0-y)*np.tan(TILT), y])

    def dirv(deg_from_down):
        a = np.radians(deg_from_down)
        return np.array([np.sin(a), -np.cos(a)])

    def hit_plane(p, d, y):
        s = (y-p[1])/d[1]
        return p+s*d if s > 1e-9 else None

    def hit_mirror(p, d):
        q = p-np.array([0, R]); b = q@d; c = q@q-R*R
        s = -b+np.sqrt(b*b-c)
        return p+s*d

    def refract(d, n1, n2):
        s = d[0]*n1/n2
        if abs(s) >= 1:
            return None
        return np.array([s, np.sign(d[1])*np.sqrt(1-s*s)])

    def trace(p, d, region, ev=()):
        """Polyline of a photon from p (direction d) in region 'gas'/'tile'. ev: 'scatter' (height and new direction),
        'fresnel' (reflection at the tile bottom face on the way down), 'absorb' (absorbed at the mirror)."""
        pts = [p.copy()]; state = dict(region=region); scat = ev.get('scatter') if ev else None
        for _ in range(12):
            ys = {'gas': ([Y_TT, Y_TB, H] if d[1] > 0 else [Y_TT, Y_TB]), 'tile': [Y_TT, Y_TB]}[state['region']]
            cand = []
            for y in ys:
                q = hit_plane(p, d, y)
                if q is not None:
                    cand.append((np.linalg.norm(q-p), q, y))
            if scat is not None and state['region'] == 'tile':
                ysc = scat[0]
                q = hit_plane(p, d, ysc)
                if q is not None and (d[1] < 0) == (ysc < p[1]):
                    cand.append((np.linalg.norm(q-p), q, 'scat'))
            mir = hit_mirror(p, d) if d[1] < 0 else None
            if mir is not None and state['region'] == 'gas':
                cand.append((np.linalg.norm(mir-p), mir, 'mir'))
            if not cand:
                break
            _, q, what = min(cand, key=lambda c: c[0])
            pts.append(q.copy()); p = q
            if what == 'mir':
                if abs(q[0]) > MX:
                    break
                if ev and ev.get('absorb'):
                    break
                nrm = (q-np.array([0, R]))/R
                d = d-2*(d@nrm)*nrm; state['region'] = 'gas'
            elif what == 'scat':
                d = scat[1]; scat = None
            elif what == H:
                break
            else:
                y = what
                if state['region'] == 'tile':
                    if y == Y_TB and d[1] < 0 and ev and ev.get('fresnel'):
                        d = np.array([d[0], -d[1]]); ev = {}                  # Fresnel reflection at the bottom face
                        continue
                    n1, n2 = N_TILE, 1.0; nxt = 'gas'
                else:
                    n1, n2 = 1.0, N_TILE; nxt = 'tile'
                dn = refract(d, n1, n2)
                if dn is None:
                    break
                d = dn; state['region'] = nxt
                p = p+np.array([0, 1e-6])*np.sign(d[1])
        return np.array(pts)

    def pad_edges():
        """Side view of the 2 x 8 pads across the board (two packages)."""
        pitch = 2*BX/16.0; w = 0.80*pitch
        return [(-BX+i*pitch+0.5*(pitch-w), w) for i in range(16)]

    fig = plt.figure(figsize=(9.8, 7.0), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-5.9, 5.9); ax.set_ylim(-0.35, 8.05)
    ax.set_aspect('equal'); ax.axis('off')
    xs = np.linspace(-MX, MX, 200)
    ax.add_patch(Polygon(np.r_[np.c_[xs, mir_y(xs)], [[MX, H], [-MX, H]]], closed=True, fc=GAS_FILL, ec=GAS, lw=1.2, alpha=1, zorder=0))
    ax.plot(xs, mir_y(xs), color=MIRROR, lw=7, solid_capstyle='butt', zorder=6)
    ax.plot(xs, mir_y(xs)-0.17, color='#94a3b8', lw=2.2, zorder=5)
    ax.add_patch(Rectangle((-BX, Y_TB), 2*BX, Y_TT-Y_TB, fc=TILE_FILL, ec=AEROGEL, lw=2.4, zorder=2))
    ax.add_patch(Rectangle((-BX, H-0.07), 2*BX, 0.07, fc=WINDOW_C, ec='none', zorder=3))
    ax.add_patch(Rectangle((-BX-0.06, H), 2*BX+0.12, 0.30, fc=BOARD_C, ec=INK, lw=1.2, zorder=3))
    fired = set()
    top = muon_pt(Y0); bot = muon_pt(mir_y(0.9)+0.02)
    ax.add_patch(FancyArrowPatch(top, bot, arrowstyle='-|>', mutation_scale=34, lw=4.6, color=INK, zorder=8, shrinkA=0, shrinkB=0))
    # photons: (emission y, angle from the downward vertical [deg], wavelength [nm], region, events, end point kind)
    tl = np.degrees(TILT)
    photons = [
        (4.6, tl-11, 360, 'gas', {}, 'det'),
        (4.6, tl-6, 480, 'gas', {}, 'det'),
        (3.0, tl+11, 420, 'gas', {'absorb': True}, 'abs'),
        (1.6, tl-8.5, 620, 'gas', {}, 'nodet'),
        (5.55, 12, 400, 'tile', {}, 'det'),
        (5.70, -8, 450, 'tile', {'fresnel': True}, 'det'),
        (5.74, 3, 530, 'tile', {'scatter': (5.15, np.array([np.sin(np.radians(45)), np.cos(np.radians(45))]))}, 'det'),
    ]
    ends = []
    for y, a, lam, reg, ev, kind in photons:
        p = muon_pt(y); d = dirv(a)
        pts = trace(p, d, reg, ev)
        ends.append((pts, kind, lam, reg, ev))
        ax.plot(pts[:, 0], pts[:, 1], color=wl(lam), lw=2.6, zorder=7 if reg == 'tile' else 6, solid_capstyle='round', solid_joinstyle='round')
        if 'scatter' in ev:
            ax.plot(*pts[1], marker='*', ms=17, mfc='#fde047', mec=INK, mew=1.2, zorder=11)
        ax.plot(*p, 'o', ms=6.5, mfc='white', mec=INK, mew=1.4, zorder=9)
    for pts, kind, lam, reg, ev in ends:
        e = pts[-1]
        if kind == 'abs':
            ax.plot(*e, marker='X', ms=15, mfc='#dc2626', mec='white', mew=1.2, zorder=10)
        elif abs(e[1]-H) < 1e-3 and abs(e[0]) < BX:
            if kind == 'det':
                ax.plot(*e, 'o', ms=11, mfc=wl(lam), mec=INK, mew=1.6, zorder=10)
                fired.add(int(np.clip((e[0]+BX)/(2*BX)*16, 0, 15)))
            else:
                ax.plot(*e, 'o', ms=11, mfc='white', mec=MUTED_C, mew=2.0, zorder=10)
    for i, (x0, w) in enumerate(pad_edges()):
        ax.add_patch(Rectangle((x0, H+0.30-0.17), w, 0.17, fc=FIRED if i in fired else PAD, ec=INK if i in fired else BOARD_C, lw=0.8, zorder=4))
    # inset: board seen from the mirror, 2 x 2 packages of 8 x 8 pads, fired pads on a ring (illustration)
    ix0, iy0, s = 3.85, 6.25, 0.095                      # lower-left corner, pad pitch
    rng = np.random.default_rng(3)
    c = np.array([7.5, 7.5]); rr = 4.4
    fire = []
    for i in range(16):
        for j in range(16):
            dist = np.hypot(i-c[0], j-c[1])
            if abs(dist-rr) < 0.75 and rng.random() < 0.6:
                fire.append((i, j))
    for i in range(16):
        for j in range(16):
            gx = 0.04 if i >= 8 else 0; gy = 0.04 if j >= 8 else 0
            ax.add_patch(Rectangle((ix0+i*s+gx, iy0+j*s+gy), s*0.82, s*0.82, fc=FIRED if (i, j) in fire else '#e2e8f0',
                                   ec=INK if (i, j) in fire else PAD, lw=0.7 if (i, j) in fire else 0.5, zorder=4))
    ax.add_patch(Rectangle((ix0-0.05, iy0-0.05), 16*s+0.14, 16*s+0.14, fc='none', ec=BOARD_C, lw=2.2, zorder=3))
    ax.plot([BX+0.06, ix0-0.05], [H+0.15, iy0+0.1], color=MUTED_C, lw=1.2, ls=(0, (3, 3)), zorder=1)

    def num(k, x, y):
        ax.text(x, y, str(k), ha='center', va='center', fontsize=21, fontweight='bold', color='white', zorder=20,
                bbox=dict(boxstyle='circle,pad=0.25', fc=INK, ec='white', lw=2))
    for k, (x, y) in enumerate(((-3.55, 7.25), (-1.55, 3.3), (-1.8, 5.35), (2.85, 0.95), (0.9, 7.0), (3.2, 7.35)), 1):
        num(k, x, y)
    kw = dict(fontsize=20, color=INK, zorder=20, ha='left', va='center', fontweight='normal')
    ax.text(BX+0.35, H+0.45, 'board', **kw)
    ax.text(BX+0.35, 0.5*(Y_TB+Y_TT), 'tile', **kw)
    ax.text(-4.9, -0.12, 'mirror', **kw)
    tc.save(fig, out, 'sim_chain.png', 200, facecolor='white')


# ------------------------------------------------------------------ trigger
def fig_trigger(out):
    """Trigger counters of studies/cosmic_rates.py (TOP_HALF at the SiPM plane, BOT_HALF['mirror'] at the mirror vertex
    plane), the f = 203.2 mm mirror and the board: side view to scale and top view. The counters are drawn just outside the
    board and the mirror (about 10 mm, less than 1 degree on the drawn track angles); the printed angles are those of
    the counter planes. No tile: the trigger does not depend on it."""
    tc.style()
    import cosmic_rates as cr
    MUTED_C = '#6b7280'; GAS_FILL = '#eef4ff'; BOARD_C = '#334155'
    SCINT = '#10b981'; SCINT_EDGE = '#047857'; SCINT_LIGHT = '#d1fae5'; EXTREME = '#dc2626'
    TOP = cr.TOP_HALF; BOT = cr.BOT_HALF['mirror']            # counter half sides [mm]
    ZS = Mirror(MIRROR_R, MIRROR_D).f                          # board plane = focal plane [mm]; mirror vertex at z = 0
    BH = BOARD_PACKAGE                                         # board half side [mm] (two packages side by side)
    TH_AXIS, TH_DIAG = tc.trigger_angles()
    BT = 7.0; CT = 4.0; OFF = 3.0                              # drawn board / counter thickness, counter offset [mm]
    CX = 0.0                                                   # side view centre [mm]
    K = 1.35; TX, TY = 204.0, 160.0                            # top view scale and centre
    FS = 18
    print('trigger: top %g, bottom %g mm, %g mm apart: %.2f deg in plane, %.2f deg along the diagonal' % (TOP, BOT, ZS, TH_AXIS, TH_DIAG))
    fig = plt.figure(figsize=(7.8, 5.0), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-150, 440); ax.set_ylim(-50, 328)
    ax.set_aspect('equal'); ax.axis('off')
    kw = dict(fontsize=FS, color=INK, zorder=9)
    # side view, to scale
    ax.text(CX, 322, 'side view', ha='center', va='top', fontsize=FS+1, color=MUTED_C, fontweight='bold')
    ax.add_patch(Rectangle((CX-BOT, 0), 2*BOT, ZS, fc=GAS_FILL, ec='none', zorder=0))
    ax.text(CX-BOT+4, ZS*0.42, 'Xe', ha='left', va='center', fontsize=FS, color='#2563eb', zorder=9)
    xs = np.linspace(-MIRROR_D/2, MIRROR_D/2, 100); ym = MIRROR_R-np.sqrt(MIRROR_R**2-xs**2)
    ax.plot(CX+xs, ym, color=MIRROR, lw=6, solid_capstyle='butt', zorder=4)
    ax.add_patch(Rectangle((CX-BH, ZS), 2*BH, BT, fc=BOARD_C, ec=INK, lw=1.0, zorder=3))
    zt = ZS+BT+OFF; zb = -OFF-CT
    ax.add_patch(Rectangle((CX-TOP, zt), 2*TOP, CT, fc=SCINT, ec=SCINT_EDGE, lw=1.5, zorder=6))
    ax.add_patch(Rectangle((CX-BOT, zb), 2*BOT, CT, fc=SCINT, ec=SCINT_EDGE, lw=1.5, zorder=6))

    def track(x_top, x_bot, color, lw, ext=16.0):
        d = np.array([x_bot-x_top, -ZS]); d = d/np.linalg.norm(d)
        a = np.array([CX+x_top, ZS])-(ext+(BT+OFF+CT)/abs(d[1]))*d; b = np.array([CX+x_bot, 0.0])+(ext+(OFF+CT)/abs(d[1]))*d
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=16, lw=lw, color=color, zorder=7, shrinkA=0, shrinkB=0))
    track(-TOP, +BOT, EXTREME, 2.0); track(+TOP, -BOT, EXTREME, 2.0)
    track(6.0, -9.0, INK, 2.6)
    r = 70.0
    ax.plot([CX+TOP, CX+TOP], [ZS-r-10, ZS], color=MUTED_C, lw=1.0, ls=(0, (4, 3)), zorder=5)
    ax.add_patch(Arc((CX+TOP, ZS), 2*r, 2*r, theta1=270-TH_AXIS, theta2=270, color=EXTREME, lw=1.8, zorder=8))
    ax.text(CX+TOP+6, ZS-r-6, '%.0f°' % TH_AXIS, fontsize=FS+1, color=EXTREME, fontweight='bold', ha='left', va='top', zorder=9)
    ax.text(CX-BOT-9, zt+CT/2, 'top\ncounter\n%g × %g cm' % (2*TOP/10, 2*TOP/10), ha='right', va='center', **kw)
    ax.text(CX+BH+6, ZS+BT/2, 'SiPM board', ha='left', va='center', **kw)
    ax.text(CX-BOT-9, zb+CT/2+4, 'bottom\ncounter\n%g × %g cm' % (2*BOT/10, 2*BOT/10), ha='right', va='center', **kw)
    ax.text(CX+MIRROR_D/2+6, 8, 'mirror', ha='left', va='center', **kw)
    ax.text(CX+24, 244, 'cosmic muon', ha='center', va='bottom', **kw)
    ax.text(CX+BOT+6, ZS*0.22, 'steepest accepted\nmuons', ha='left', va='center', fontsize=FS, color=EXTREME, zorder=9)
    # top view (own scale K)
    ax.text(TX, 322, 'top view', ha='center', va='top', fontsize=FS+1, color=MUTED_C, fontweight='bold')

    def sq(half, **kws):
        ax.add_patch(Rectangle((TX-K*half, TY-K*half), 2*K*half, 2*K*half, **kws))
    sq(BOT, fc=SCINT_LIGHT, ec=SCINT_EDGE, lw=1.8, zorder=1)
    ax.add_patch(Circle((TX, TY), K*MIRROR_D/2, fc='white', ec=MIRROR, lw=3.0, zorder=2))
    sq(BH, fc='#cbd5e1', ec=BOARD_C, lw=1.5, zorder=3)
    sq(TOP, fc='none', ec=SCINT_EDGE, lw=1.8, ls=(0, (4, 2)), zorder=4)
    a = np.array([TX-K*TOP, TY-K*TOP]); b = np.array([TX+K*BOT, TY+K*BOT])
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=16, lw=2.0, color=EXTREME, zorder=7, shrinkA=0, shrinkB=0))
    ax.plot(*a, 'o', ms=5, color=EXTREME, zorder=8)
    ax.text(TX, TY-K*BOT-8, '%.0f° along the diagonal' % TH_DIAG, fontsize=FS+1, color=EXTREME, fontweight='bold',
            ha='center', va='top', zorder=9)
    xl = TX+K*BOT+12
    for txt, yt, tip in (('bottom counter', TY+K*BOT*0.85, (TX+K*BOT*0.90, TY+K*BOT*0.85)),
                         ('mirror', TY+K*BOT*0.20, (TX+K*MIRROR_D/2*0.98, TY+K*BOT*0.20)),
                         ('board + top\ncounter (dashed)', TY-K*BOT*0.55, (TX+K*BH*0.70, TY-K*BOT*0.55))):
        ax.annotate(txt, xy=tip, xytext=(xl, yt), ha='left', va='center', fontsize=FS, color=INK, zorder=9,
                    arrowprops=dict(arrowstyle='-', color=MUTED_C, lw=0.9, shrinkA=2, shrinkB=0))
    tc.save(fig, out, 'trigger.png', 220, facecolor='white')


# ------------------------------------------------------------------ the muon's light in the SiPM window
def fig_window(out):
    """The muon's own Cherenkov light in the SiPM protective window as sim.window_cluster models it: vertical muon,
    photons at theta_c = acos(1/WINDOW_N), totally reflected at the window-gas face, absorbed on the silicon in the annulus
    WINDOW_T tan(theta_c) to 2 WINDOW_T tan(theta_c); drawn to scale (mm)."""
    tc.style({'font.size': 12, 'font.family': 'DejaVu Sans'}, effects=True)
    import sketch_effects as se
    FS = 12
    T = WINDOW_T; n = WINDOW_N
    gas = xenon(P_REF); thc = np.arccos(1/n); tcrit = np.arcsin(float(gas.n(se.LAM0))/n)
    r_in, r_out = T*np.tan(thc), 2*T*np.tan(thc)
    print('window: theta_c %.2f deg, critical angle to Xe (%g bar, 400 nm) %.2f deg, annulus %.4f-%.4f mm'
          % (np.degrees(thc), P_REF, np.degrees(tcrit), r_in, r_out))
    fig, ax = plt.subplots(figsize=(5.5, 2.6)); fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
    ax.set_aspect('equal'); ax.axis('off')
    XL, ZL = (-0.50, 0.50), (-0.13, 0.30)
    ax.set_xlim(*XL); ax.set_ylim(*ZL)
    ax.add_patch(Rectangle((XL[0], ZL[0]), XL[1]-XL[0], -ZL[0], fc=se.GAS_FILL, ec='none', zorder=0))
    ax.add_patch(Rectangle((XL[0], 0), XL[1]-XL[0], T, fc=se.WIN_FILL, ec=se.WIN_EDGE, lw=1.2, zorder=1))
    ts = 0.06                                   # drawn silicon thickness [mm]
    ax.add_patch(Rectangle((XL[0], T), XL[1]-XL[0], ts, fc=se.SENSOR_C, ec=se.SENSOR_C, zorder=1))
    C = '#0e7490'; RED = '#be123c'
    for sg in (1, -1):                          # landing annulus on the silicon underside
        ax.plot([sg*r_in, sg*r_out], [T, T], color=RED, lw=5, solid_capstyle='butt', zorder=6)
    for d in (0.015, 0.05, 0.085):              # rays: emission depth d below the silicon, down at theta_c, TIR, up to the silicon
        ze = T-d; xb = ze*np.tan(thc); xt = xb+T*np.tan(thc)
        for sg in (1, -1):
            ax.plot([0, sg*xb, sg*xt], [ze, 0, T], color=C, lw=1.8, zorder=4)
            ax.plot(sg*xb, 0, 's', mfc='white', mec=C, ms=6, mew=1.6, zorder=5)
            ax.plot(sg*xt, T, 'v', color=RED, ms=7, mec=INK, mew=0.6, zorder=7, clip_on=False)
        ax.plot(0, ze, 'o', color=C, ms=4.5, zorder=6)
    ax.annotate('', xy=(0, -0.11), xytext=(0, 0.295), arrowprops=dict(arrowstyle='-|>', color=INK, lw=2.4), zorder=8)
    ax.text(0.015, 0.235, 'μ', fontsize=FS+4, color=INK, va='center')
    ax.text(XL[0]+0.015, T+ts/2, 'silicon', color='white', fontsize=FS, va='center', ha='left', zorder=9)
    ax.text(XL[0]+0.015, T/2, 'epoxy window', color=se.WIN_EDGE, fontsize=FS, va='center', ha='left', zorder=9)
    ax.text(XL[0]+0.015, -0.065, 'Xe', color='#1e40af', fontsize=FS, va='center', ha='left')
    ax.annotate('total internal\nreflection', xy=(0.1, -0.004), xytext=(0.20, -0.07), fontsize=FS, color=C, ha='left', va='center',
                arrowprops=dict(arrowstyle='-|>', color=C, lw=1.4), zorder=9)
    ax.annotate('lands %.2f–%.2f mm\nfrom the muon' % (r_in, r_out), xy=(-0.5*(r_in+r_out), T+ts), xytext=(-0.30, 0.235), fontsize=FS,
                color=RED, ha='center', va='center', arrowprops=dict(arrowstyle='-|>', color=RED, lw=1.4), zorder=9)
    tc.save(fig, out, 'window_cherenkov.png', 200, facecolor='white')


# ------------------------------------------------------------------ open questions
def fig_open_questions(out):
    """Two open questions, schematic (not to scale). Left: the Xe temperature in the box, with the board cooled by a plate
    whose pipes leave through the wall (qualitative temperature field: harmonic interpolation of the distances to the cold
    and the room-temperature surfaces, illustration only) and the gas ring of colder, denser gas (larger, exaggerated).
    Right: Xe entering the tile pores through the open faces, or only through the edges when the board and a holder cover
    the faces (shading: a fill front some time after a pressure step). Shows the October 2026 layout, board in the Xe;
    the planned pressure window of design record §4 is not drawn."""
    tc.style()
    MUTED_C, SURF = '#6b7280', '#ffffff'
    XE, TILE, TILE_EDGE, BOARD_C = '#dce8fa', '#f8deb4', '#d97706', '#1f2933'
    COLD, WARM = '#2563eb', '#dc2626'
    HOLDER = '#94a3b8'
    XE_IN = '#9dbcf0'                  # pores filled with Xe
    FT, FS = 21, 19                    # panel title, labels [pt]
    W, H = 124.0, 44.0                 # drawing units: 1 unit = 0.1 inch of the figure

    def thermometer(ax, x, y):
        ax.add_patch(FancyBboxPatch((x-0.5, y), 1.0, 3.6, boxstyle='round,pad=0,rounding_size=0.5', fc='white', ec=INK, lw=1.4, zorder=8))
        ax.add_patch(Rectangle((x-0.18, y), 0.36, 2.2, fc=INK, ec='none', zorder=9))
        ax.add_patch(Circle((x, y), 0.95, fc=INK, ec=INK, lw=1.0, zorder=9))
        ax.text(x+1.4, y+1.4, 'T?', ha='left', va='center', fontsize=FS, color=INK, fontweight='bold', zorder=10)

    def arrow(ax, a, b, color=GAS, lw=2.4, ms=16):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=color, zorder=7, shrinkA=0, shrinkB=0))

    def seg_dist(px, py, x0, y0, x1, y1):
        dx, dy = x1-x0, y1-y0
        t = np.clip(((px-x0)*dx+(py-y0)*dy)/(dx*dx+dy*dy), 0, 1)
        return np.hypot(px-(x0+t*dx), py-(y0+t*dy))

    def temperature_panel(ax):
        bx0, bx1, by0, by1 = 13.5, 45.0, 2.5, 35.0           # box inner edges
        px0, px1 = 19.5, 35.5                                  # board / cooling plate
        yb0, yb1, yp1 = 30.6, 31.8, 33.2                       # board bottom, board top = plate bottom, plate top
        ypipe = (32.1, 32.9)
        ax.text(1.0, H-1.0, 'Xe temperature?', ha='left', va='top', fontsize=FT, color=INK, fontweight='bold')
        nx, ny = 330, 325
        X, Y = np.meshgrid(np.linspace(bx0, bx1, nx), np.linspace(by0, by1, ny))
        dc = np.minimum.reduce([seg_dist(X, Y, px0, yb0, px1, yb0), seg_dist(X, Y, px0, yb0, px0, yp1),
                                seg_dist(X, Y, px1, yb0, px1, yp1), seg_dist(X, Y, bx0, np.mean(ypipe), px0, np.mean(ypipe))])
        dw = np.minimum.reduce([X-bx0, bx1-X, Y-by0, by1-Y])
        T = dc/(dc+dw+1e-9)
        cmap = LinearSegmentedColormap.from_list('t', [(0.0, '#7fa5ec'), (0.55, XE), (0.85, XE), (1.0, '#f5e0dc')])
        ax.imshow(T, extent=(bx0, bx1, by0, by1), origin='lower', cmap=cmap, vmin=0, vmax=1, interpolation='bilinear', zorder=0)
        ax.add_patch(Rectangle((bx0, by0), bx1-bx0, by1-by0, fc='none', ec=WARM, lw=6, zorder=5))
        ax.text(bx1+1.6, 29.0, 'room T', ha='left', va='center', fontsize=FS, color=WARM, fontweight='bold')
        ax.add_patch(Rectangle((px0, yb0), px1-px0, yb1-yb0, fc=BOARD_C, ec=BOARD_C, zorder=6))
        ax.add_patch(Rectangle((px0, yb1), px1-px0, yp1-yb1, fc=COLD, ec=COLD, zorder=6))
        for yy in ypipe:
            ax.plot([0.8, px0], [yy, yy], color=COLD, lw=3.0, solid_capstyle='butt', zorder=7)
        ax.text(0.6, ypipe[1]+0.9, '−20 °C', ha='left', va='bottom', fontsize=FS, color=COLD, fontweight='bold')
        ax.text(px1+0.8, (yb0+yb1)/2-0.1, 'SiPM', ha='left', va='center', fontsize=FS-2, color=INK, zorder=9)
        xm = np.linspace(-9.0, 9.0, 100); R = 40.0; xc = (bx0+bx1)/2
        ax.plot(xc+xm, 4.6+R-np.sqrt(R*R-xm*xm), color=MIRROR, lw=5, solid_capstyle='butt', zorder=6)
        for x, y in ((25.0, 24.0), (35.0, 15.5), (20.5, 8.5)):
            thermometer(ax, x, y)
        cx, cy = 56.0, 12.0
        ax.text(cx, cy+7.6, 'gas ring', ha='center', va='bottom', fontsize=FS, color=INK)
        ax.add_patch(Circle((cx, cy), 6.3, fc='none', ec=COLD, lw=3.0, zorder=6))
        ax.add_patch(Circle((cx, cy), 4.2, fc='none', ec=WARM, lw=2.6, ls=(0, (3, 2)), zorder=6))
        ax.text(cx, cy+0.2, 'warm', ha='center', va='center', fontsize=FS-2, color=WARM)
        ax.text(cx, cy-7.2, 'cold', ha='center', va='top', fontsize=FS, color=COLD, fontweight='bold')

    def tile_drawing(ax, x0, y0, w, h, mode):
        nx, ny = 400, 120
        X, Y = np.meshgrid(np.linspace(0, w, nx), np.linspace(0, h, ny))
        if mode == 'faces':
            d = np.minimum(Y, h-Y); front = 0.30*h
        else:
            d = np.minimum(X, w-X); front = 0.20*w
        c = 1.0/(1.0+np.exp((d-front)/(0.10*front)))
        cmap = LinearSegmentedColormap.from_list('f', [TILE, XE_IN])
        ax.imshow(c, extent=(x0, x0+w, y0, y0+h), origin='lower', cmap=cmap, vmin=0, vmax=1, interpolation='bilinear', zorder=2)
        ax.add_patch(Rectangle((x0, y0), w, h, fc='none', ec=TILE_EDGE, lw=2.0, zorder=3))
        if mode == 'faces':
            for xa in (x0+0.17*w, x0+0.5*w, x0+0.83*w):
                arrow(ax, (xa, y0+h+3.6), (xa, y0+h+0.3))
                arrow(ax, (xa, y0-3.6), (xa, y0-0.3))
        else:
            ax.add_patch(Rectangle((x0, y0+h), w, 1.4, fc=BOARD_C, ec=BOARD_C, zorder=4))
            ax.add_patch(Rectangle((x0, y0-1.4), w, 1.4, fc=HOLDER, ec=HOLDER, zorder=4))
            for dy in (0.3*h, 0.7*h):
                arrow(ax, (x0-4.2, y0+dy), (x0-0.3, y0+dy))
                arrow(ax, (x0+w+4.2, y0+dy), (x0+w+0.3, y0+dy))

    def filling_panel(ax):
        xl = 68.0
        ax.text(xl, H-1.0, 'Xe into the pores: how fast?', ha='left', va='top', fontsize=FT, color=INK, fontweight='bold')
        x0, w, h = 76.0, 28.0, 6.0
        ya, yb = 25.0, 7.5
        ax.text(xl, ya+h+5.6, 'faces open', ha='left', va='center', fontsize=FS, color=MUTED_C, fontweight='bold')
        tile_drawing(ax, x0, ya, w, h, 'faces')
        ax.text(xl, yb+h+5.6, 'faces covered', ha='left', va='center', fontsize=FS, color=MUTED_C, fontweight='bold')
        tile_drawing(ax, x0, yb, w, h, 'edges')

    fig = plt.figure(figsize=(W/10, H/10))
    fig.patch.set_facecolor(SURF)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')
    temperature_panel(ax)
    ax.plot([66.0, 66.0], [2.0, H-2.0], color='#d1d5db', lw=1.2)
    filling_panel(ax)
    tc.save(fig, out, 'open_questions.png', 220, facecolor=SURF)


# ------------------------------------------------------------------ set-up schematic
def fig_setup(out):
    """Schematic (not to scale) of the set-up: pressure box with the SiPM board, the aerogel tile and the f = 20 cm
    mirror (the short-focus mirror of configurations 2 and 3 dashed), thermometers at three heights in the gas, trigger
    counters above and below the box, cooling lines of the board, and the gas system outside the box: Xe cylinder,
    pressure reducer on the inlet, outlet valve, pressure sensor and its feedback line to the reducer (dashed). Shows
    the October 2026 layout, board in the Xe; the planned pressure window of design record §4 is not drawn."""
    tc.style()
    BOARD_C, COOL, THERMO = '#334155', '#0e7490', '#b91c1c'
    PIPE, GAS_FILL, CYL_FILL, TILE_FILL = '#475569', '#eef4ff', '#dbe7fb', '#fde3c0'
    FS = 15
    fig = plt.figure(figsize=(12, 4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 30); ax.set_ylim(0, 10); ax.axis('off')

    def txt(x, y, s, c=INK, fs=FS, ha='left', va='center', **kw):
        ax.text(x, y, s, color=c, fontsize=fs, ha=ha, va=va, zorder=10, **kw)

    # pressure box
    BX0, BX1, BY0, BY1 = 5.0, 19.0, 1.0, 8.7
    ax.add_patch(Rectangle((BX0, BY0), BX1-BX0, BY1-BY0, fc=GAS_FILL, ec=INK, lw=3.5, zorder=1))
    txt(BX0-0.3, 4.85, 'pressure\nbox', ha='right', fontweight='bold', linespacing=1.2)
    # trigger counters
    for y in (8.95, 0.25):
        ax.add_patch(Rectangle((7.0, y), 6.0, 0.45, fc=SCINT, ec=SCINT_EDGE, lw=2, zorder=3))
    txt(13.4, 9.18, 'trigger', c=SCINT_EDGE)
    txt(13.4, 0.48, 'trigger', c=SCINT_EDGE)
    # SiPM board with its cooling lines, aerogel tile below it
    CX = 10.0
    ax.add_patch(Rectangle((CX-2.2, 7.55), 4.4, 0.45, fc=BOARD_C, ec=BOARD_C, lw=2, zorder=4))
    ax.add_patch(Rectangle((CX-2.0, 6.95), 4.0, 0.5, fc=TILE_FILL, ec=AEROGEL, lw=2.5, zorder=4))
    txt(12.5, 7.85, 'SiPM board', c=BOARD_C, fontweight='bold')
    txt(12.5, 7.05, 'aerogel tile', c=AEROGEL, fontweight='bold')
    for y in (7.9, 7.65):
        ax.plot([CX-2.2, 1.3], [y, y], color=COOL, lw=3, solid_capstyle='butt', zorder=4)
    txt(0.4, 8.45, 'cooling lines', c=COOL, fontweight='bold')

    # mirrors: f = 20 cm at the bottom, the short-focus mirror dashed
    def mirror(cx, y0, half, sag, ls, lw=7):
        xs = np.linspace(-half, half, 80)
        ax.plot(cx+xs, y0+sag*(xs/half)**2, color=MIRROR, lw=lw, ls=ls, solid_capstyle='butt', zorder=4)
    mirror(CX, 1.75, 2.6, 0.35, '-')
    txt(12.9, 1.85, 'mirror, f = 20 cm', c=MIRROR, fontweight='bold')
    mirror(CX, 4.15, 1.6, 0.45, (0, (2.2, 1.6)), lw=6)
    txt(12.0, 4.25, 'short-focus mirror\n(2" or 3")', c=MIRROR, fontweight='bold', linespacing=1.1)
    # thermometers at three heights in the gas
    TS = 0.7

    def thermometer(x, y):
        ax.add_patch(FancyBboxPatch((x-0.17*TS, y), 0.34*TS, 1.1*TS, boxstyle='round,pad=0,rounding_size=%g' % (0.17*TS), fc='white',
                                    ec=THERMO, lw=1.6, zorder=8))
        ax.add_patch(Rectangle((x-0.06*TS, y), 0.12*TS, 0.65*TS, fc=THERMO, ec='none', zorder=9))
        ax.add_patch(Circle((x, y), 0.3*TS, fc=THERMO, ec=THERMO, lw=1, zorder=9))
    for x, y in ((5.8, 5.9), (6.5, 4.6), (7.2, 3.4)):
        thermometer(x, y)
    txt(5.3, 2.68, 'thermometers', c=THERMO, fontweight='bold')

    # gas system
    def valve(x, y, h=0.42, w=0.6):
        ax.add_patch(Polygon([[x-w, y+h], [x-w, y-h], [x+w, y+h], [x+w, y-h]], closed=True, fc=INK, ec=INK, lw=2, zorder=6))

    def pipe(pts):
        p = np.array(pts)
        ax.plot(p[:, 0], p[:, 1], color=PIPE, lw=3.5, solid_capstyle='butt', zorder=3)
        ax.annotate('', xy=p[-1], xytext=p[-2], arrowprops=dict(arrowstyle='-|>', mutation_scale=28, color=PIPE, lw=0), zorder=5)
    CYX0, CYX1, CYY0, CYY1 = 26.8, 29.2, 5.7, 9.3
    ax.add_patch(FancyBboxPatch((CYX0, CYY0), CYX1-CYX0, CYY1-CYY0, boxstyle='round,pad=0,rounding_size=0.8', fc=CYL_FILL, ec=GAS, lw=3, zorder=4))
    txt((CYX0+CYX1)/2, 9.62, 'Xe cylinder', c=GAS, ha='center', fontweight='bold')
    YI = 6.5                                          # inlet: cylinder, pressure reducer, box
    pipe([(CYX0, YI), (BX1, YI)])
    valve(23.6, YI)
    txt(23.6, 7.4, 'pressure reducer', ha='center', fontweight='bold')
    YO = 3.0                                          # outlet: box, outlet valve
    pipe([(BX1, YO), (26.0, YO)])
    valve(22.4, YO)
    txt(22.4, 2.25, 'outlet valve', ha='center', fontweight='bold')
    YS = 4.75                                         # pressure sensor, feedback to the reducer
    ax.plot([BX1, 20.6], [YS, YS], color=PIPE, lw=3.5, zorder=3)
    ax.add_patch(Circle((21.1, YS), 0.5, fc='white', ec=INK, lw=3, zorder=6))
    txt(21.1, YS, 'P', ha='center', fontweight='bold')
    txt(21.55, YS-0.85, 'pressure sensor', ha='center', fontweight='bold')
    ax.plot([21.1, 21.1, 23.6], [YS+0.5, 5.75, 5.75], color=MUTED, lw=3, ls=(0, (3, 2)), zorder=5)
    ax.annotate('', xy=(23.6, YI-0.45), xytext=(23.6, 5.75), arrowprops=dict(arrowstyle='-|>', mutation_scale=24, color=MUTED, lw=0), zorder=5)
    txt(24.1, 5.15, 'feedback', c=MUTED, fontweight='bold')
    tc.save(fig, out, 'setup_schematic.png', 200)


def main():
    args = tc.parser(__doc__, FIGURES).parse_args()
    out = tc.outdir(args)
    for name in tc.selected(args, FIGURES):
        globals()['fig_'+name](out)


if __name__ == '__main__':
    main()
