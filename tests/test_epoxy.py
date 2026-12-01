"""SiPM epoxy window (layout.Phase1Layout.epoxy, cosmic origin 'epoxy', cosmic_rates.py --epoxy-light) and the per-pad photon
maps (trace_batch(pad_maps=True), cosmic_rates.py --pad-maps)."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from xerich import cli, cosmic, sim, tracer
from xerich.cherenkov import PhotonSpectrum, qe_arc, qe_band
from xerich.constants import AEROGEL_N_AIR, HC, MIRROR_D, MIRROR_R, WINDOW_T
from xerich.layout import Aerogel, Mirror, Phase1Layout, Sensor, Window
from xerich.media import Rayleigh, air, fused_silica, xenon

T, GAP, HALF = 5.0, 1.0, 40.0
EPOXY = Window()


def load_driver(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1]/'studies'/('%s.py' % name))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def layout(pwindow=True, epoxy=EPOXY, model='square'):
    """Configuration 5 at Xe 2 bar with the epoxy, with or without the pressure window of test_pwindow.py."""
    kw = dict(window=Window(thickness=T, gap=GAP, half=HALF, glass=fused_silica(), outer=air()), gap=2*GAP+T) if pwindow else {}
    return Phase1Layout(Mirror(MIRROR_R, MIRROR_D), Sensor(25.4, model=model), xenon(2.0), Aerogel(AEROGEL_N_AIR), epoxy=epoxy, **kw)


def geometry(slabs):
    """Box and index at 400 nm of each slab."""
    return [(sl.lo, sl.hi, float(sl.medium.n(np.array([400.0]))[0])) for sl in slabs]


def vertical(lay, x=0.0, y=0.0):
    return np.array([[x, y, lay.z_sensor]]), np.array([[0.0, 0.0, -1.0]])


@pytest.mark.parametrize('pwindow', [True, False])
def test_scene_epoxy_slab(pwindow):
    """scene() has no epoxy slab; scene('epoxy') adds it last, directly below the sensor plane, and the slabs do not overlap."""
    lay = layout(pwindow); z = lay.z_sensor
    plain = geometry(lay.scene().slabs); ep = lay.scene('epoxy').slabs
    assert plain == geometry(layout(pwindow, None).scene().slabs) == geometry(lay.scene(None).slabs)
    assert len(ep) == len(plain)+1 and geometry(ep)[:len(plain)-pwindow] == plain[:len(plain)-pwindow]
    assert (ep[-1].lo[2], ep[-1].hi[2]) == pytest.approx((z-WINDOW_T, z)) and ep[-1].hi[0] == lay.sensor.plane_half
    assert ep[-1].medium.n(np.array([400.0]))[0] == pytest.approx(EPOXY.n)
    if pwindow:   # the outer air slab ends at the epoxy bottom face
        assert (ep[-2].lo, ep[-2].hi[:2]) == (plain[-1][0], plain[-1][1][:2]) and ep[-2].hi[2] == ep[-1].lo[2]
    z_lo = sorted((s.lo[2], s.hi[2]) for s in ep)
    assert all(b <= c for (_, b), (c, _) in zip(z_lo, z_lo[1:]))


def test_epoxy_refusals():
    with pytest.raises(ValueError):    # a window without gap is the SiPM window itself
        Phase1Layout(Mirror(MIRROR_R, MIRROR_D), Sensor(25.4), xenon(2.0), window=Window(), epoxy=EPOXY).scene()
    with pytest.raises(ValueError):    # thicker than the air gap of the pressure window
        layout(True, Window(thickness=GAP)).scene()
    with pytest.raises(ValueError):    # thicker than the gas gap to the tile
        Phase1Layout(Mirror(MIRROR_R, MIRROR_D), Sensor(25.4), xenon(2.0), Aerogel(AEROGEL_N_AIR), gap=0.5, epoxy=Window(thickness=0.5)).scene()
    with pytest.raises(ValueError):    # the epoxy has no gap
        layout(False, Window(gap=0.1)).scene()
    Phase1Layout(Mirror(MIRROR_R, MIRROR_D), Sensor(25.4), xenon(2.0), epoxy=Window(thickness=2.0)).scene('epoxy')   # no tile: no limit


@pytest.mark.parametrize('pwindow', [True, False])
def test_track_segments_epoxy(pwindow):
    """A vertical track from the sensor plane: WINDOW_T in the epoxy, taken out of the outer air gap or of the gas; without
    the epoxy the segments are those of the layout without it."""
    lay = layout(pwindow); z = lay.z_sensor; p0, u = vertical(lay, 1.0, 2.0)
    seg = sim.track_segments(lay, p0[0], u[0]); ref = sim.track_segments(layout(pwindow, None), p0[0], u[0])
    assert [b-a for a, b in seg['epoxy']] == pytest.approx([WINDOW_T]) and seg['epoxy'][0][0] == pytest.approx(0.0)
    assert ref['epoxy'] == [] and seg['tile'] == ref['tile'] and seg['window'] == ref['window']
    if pwindow:
        assert len(seg['outer']) == 1 and seg['outer'][0] == pytest.approx((WINDOW_T, GAP)) and seg['gas'] == ref['gas']
    else:
        assert seg['gas'][0] == pytest.approx((WINDOW_T, GAP)) and seg['gas'][1:] == ref['gas'][1:] and seg['outer'] == []
    off = sim.track_segments(lay, np.array([30.0, 0.0, z]), u[0])     # outside the epoxy (sensor plane half side 25.4 mm)
    assert off['epoxy'] == [] and off['outer'] == sim.track_segments(layout(pwindow, None), np.array([30.0, 0.0, z]), u[0])['outer']


@pytest.mark.parametrize('pwindow', [True, False])
def test_epoxy_light_matches_window_cluster(pwindow):
    """Vertical on-axis muon: the epoxy light of emit_batch traced in scene('epoxy') and summed by trace_batch agrees with
    sim.window_cluster (the SiPM window as a slab of the scene, its own emission and spectrum sampling) in photons on
    the sensor (FT and FT x QE) and in their radial spread."""
    lay = layout(pwindow); p0, u = vertical(lay); n = 100000
    spec = PhotonSpectrum(EPOXY.medium.index, *qe_band())
    ph, e = sim.window_cluster(layout(pwindow=False, epoxy=None), np.random.default_rng(1), spec, n, EPOXY)
    ref = {'ft': sim.cluster_stats(ph, e), 'qe': sim.cluster_stats(ph, e, lambda lam: qe_arc(HC/lam))}
    rng = np.random.default_rng(2)
    p = cosmic.emit_batch(lay, rng, p0, u, np.ones(1), n, ('epoxy',))
    assert np.all(p['origin'] == cosmic.ORIGINS.index('epoxy')) and np.all(p['reg'] == len(lay.scene('epoxy').slabs)-1)
    ends = tracer.trace(lay.scene('epoxy'), p['p'], p['d'], p['lam'], p['reg'], None, 2, rng=rng)
    det = ends['reason'] == tracer.REASONS.index('detected'); i = ends['i'][det]; r = np.hypot(*ends['p'][det, :2].T)
    for k, w in (('ft', p['w_ft'][i]*ends['w'][det]), ('qe', p['w_ft'][i]*ends['w'][det]*p['qe'][i])):
        assert w.sum() == pytest.approx(ref[k]['n'], rel=0.01)
        assert np.average(r, weights=w) == pytest.approx(ref[k]['r_mean'], rel=0.01)
        assert np.sqrt(np.average(r**2, weights=w)) == pytest.approx(ref[k]['r_rms'], rel=0.01)
        assert r.max() == pytest.approx(ref[k]['r_max'], rel=0.01)
    res = cosmic.trace_batch(lay, np.random.default_rng(3), p0, u, np.ones(1), n, ('epoxy',))
    o = cosmic.ORIGINS.index('epoxy')
    assert res['det_ft'][0, o] == pytest.approx(ref['ft']['n'], rel=0.01) and res['det_qe'][0, o] == pytest.approx(ref['qe']['n'], rel=0.01)


def test_epoxy_after_the_other_origins():
    """The sums of the other origins do not depend on whether the epoxy emits (no Rayleigh draws); with a pressure window (epoxy in the air gap, not in the gas) and without the epoxy origin the outputs equal those of
    the layout without the epoxy bit for bit."""
    lay = layout(True); s = np.random.default_rng(4).uniform(-0.02, 0.02, (20, 2)); f = lay.z_sensor
    U = np.c_[s, -np.ones(20)]/np.sqrt(1+(s*s).sum(1))[:, None]; P0 = np.c_[-f*s, np.full(20, f)]; b = np.ones(20)
    a = cosmic.trace_batch(lay, np.random.default_rng(5), P0, U, b, 72, ('gas', 'tile', 'epoxy'))
    g = cosmic.trace_batch(lay, np.random.default_rng(5), P0, U, b, 72, ('gas', 'tile'))
    r = cosmic.trace_batch(layout(True, None), np.random.default_rng(5), P0, U, b, 72, ('gas', 'tile'))
    assert all(np.array_equal(g[k], r[k]) for k in r)
    o = [cosmic.ORIGINS.index(x) for x in ('gas', 'tile')]
    assert all(np.array_equal(a[k][:, o], g[k][:, o]) for k in g)
    assert np.all(a['det_qe'][:, cosmic.ORIGINS.index('epoxy')] > 0)


def test_pad_maps():
    """Pad maps (board): the unscattered map without the muon's pad sums to det_qe_ring, both maps to det_qe; pad_maps off
    adds no key and changes nothing; refused without the board."""
    lay = Phase1Layout(Mirror(MIRROR_R, MIRROR_D), Sensor(25.4, model='board'), xenon(2.0), Aerogel(AEROGEL_N_AIR),
                       tile_scatter=Rayleigh(), epoxy=EPOXY)
    M = 40; s = np.random.default_rng(6).uniform(-0.03, 0.03, (M, 2)); f = lay.z_sensor
    U = np.c_[s, -np.ones(M)]/np.sqrt(1+(s*s).sum(1))[:, None]; P0 = np.c_[-f*s, np.full(M, f)]; b = np.ones(M)
    a = cosmic.trace_batch(lay, np.random.default_rng(5), P0, U, b, 180, pad_maps=True)
    r = cosmic.trace_batch(lay, np.random.default_rng(5), P0, U, b, 180)
    assert set(a)-set(r) == {'pad_mu', 'pad_mu_scat', 'mupad'} and all(np.array_equal(a[k], r[k]) for k in r)
    npad = lay.sensor.board.npads; no = len(cosmic.ORIGINS)
    assert a['pad_mu'].shape == a['pad_mu_scat'].shape == (M, no, npad) and a['mupad'].shape == (M,)
    assert np.array_equal(a['mupad'], lay.sensor.board.pad_index(P0[:, 0], P0[:, 1]))
    keep = np.ones((M, 1, npad)); hit = a['mupad'] >= 0; keep[hit, 0, a['mupad'][hit]] = 0
    assert np.allclose((a['pad_mu']*keep).sum(2), a['det_qe_ring'], rtol=1e-10, atol=1e-12)
    assert np.allclose((a['pad_mu']+a['pad_mu_scat']).sum(2), a['det_qe'], rtol=1e-10, atol=1e-12)
    assert a['pad_mu_scat'].sum() > 0 and a['pad_mu'][:, cosmic.ORIGINS.index('epoxy')].sum() > 0
    ep = cosmic.ORIGINS.index('epoxy')   # the epoxy light (radius < 0.24 mm) lands mostly on the muon's own pad
    assert a['pad_mu'][hit, ep, a['mupad'][hit]].sum() > 0.7*a['det_qe'][:, ep].sum()
    with pytest.raises(ValueError):
        cosmic.trace_batch(layout(False, model='square'), np.random.default_rng(5), P0, U, b, 72, pad_maps=True)


def test_driver_epoxy_runs_and_refusals(tmp_path, monkeypatch):
    """cosmic_rates.py: the _win runs emit window and epoxy light with --pwindow-t, epoxy light alone with --epoxy-light; only
    their layouts have the epoxy; --epoxy-light refused outside c1, c5 and without an epoxy-light run in the selection."""
    cr = load_driver('cosmic_rates')
    cr._G.update(inputs=cli.preset('baseline-board'))
    assert {r['name']: r for r in cr.runs(0.01, window=True)}['c5_xe2_plain_win']['origins'] == ('window', 'epoxy')
    ep = {r['name']: r for r in cr.runs(0.01, epoxy=True)}
    assert ep['c5_xe2_plain_win']['origins'] == ('epoxy',) and 'c5_xe2_plain_win' not in {r['name'] for r in cr.runs(0.01)}
    assert cr.layout_of(ep['c5_xe2_plain_win']).epoxy == Window() and cr.layout_of(ep['c5_xe2_plain_geo']).epoxy is None
    for argv in (['--epoxy-light'], ['--epoxy-light', '--groups', 'c5', 'c23'], ['--epoxy-light', '--groups', 'c4'],
                 ['--epoxy-light', '--groups', 'c1'], ['--epoxy-light', '--groups', 'c5', '--only', 'plain_ray$']):
        monkeypatch.setattr(sys, 'argv', ['cosmic_rates.py', '--outdir', str(tmp_path), '--nmu-scale', '0.001', '--nseed', '1',
                                          '--nproc', '1']+argv)   # tiny, should a refusal regress
        with pytest.raises(SystemExit):
            cr.main()


def test_driver_pad_maps(tmp_path):
    """cosmic_rates.py --pad-maps: per emitted origin br_<origin>_padmu(_scat) (float32, telescope muons x pads), their
    indices into the run's arrays (over seeds) and the muon's pad; nothing for b1."""
    subprocess.run([sys.executable, str(Path(__file__).parents[1]/'studies'/'cosmic_rates.py'), '--outdir', str(tmp_path), '--groups', 'c5',
                    '--only', 'c5_xe2_plain_(ray|win)$', '--epoxy-light', '--pad-maps', '--nmu-scale', '0.001', '--nseed', '2',
                    '--nphot', '72', '--nphot-window', '36', '--nproc', '2'], check=True, capture_output=True, cwd=tmp_path)
    z = np.load(tmp_path/'cosmic_rates_c5.npz')
    for run, origins in (('c5_xe2_plain_ray', ('gas',)), ('c5_xe2_plain_win', ('epoxy',))):
        tel = z[run+'/top']&z[run+'/bot']; idx = z[run+'/br_padmu_idx']
        assert len(tel) == 100 and np.array_equal(idx, np.flatnonzero(tel)) and z[run+'/br_mupad'].shape == (tel.sum(),)
        for o in origins:
            for x in ('', '_scat'):
                a = z['%s/br_%s_padmu%s' % (run, o, x)]
                assert a.dtype == np.float32 and a.shape == (tel.sum(), 256)
            assert np.allclose(z['%s/br_%s_padmu' % (run, o)].sum(1)+z['%s/br_%s_padmu_scat' % (run, o)].sum(1),
                               z['%s/br_%s_det_qe' % (run, o)][idx], rtol=1e-5)
        assert not any(k.startswith(run+'/b1_') and 'padmu' in k for k in z.files)
    assert z['c5_xe2_plain_ray/br_gas_padmu_scat'].sum() > 0


def test_chunk_of_counts_the_epoxy():
    cr = load_driver('cosmic_rates')
    cr._G.update(ngas=72, ntile=180, nwin=720, chunk_photons=72000)
    runs = {r['name']: r for r in cr.runs(1, window=True)}
    assert cr.chunk_of(runs['c5_xe2_plain_win']) == 72000//1440 and cr.n_per()['epoxy'] == 720
    cr._G.pop('nwin'); cr._G.pop('chunk_photons')
    assert cr.n_per()['epoxy'] == cr.NPHOT_WINDOW and cr.chunk_of(runs['c5_xe2_plain_win']) == cr.CHUNK

