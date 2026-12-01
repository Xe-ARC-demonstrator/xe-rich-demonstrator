# Talk figures (October 2026)

Scripts that redraw the figures shown in a status talk on the Xe pre-demonstrator in October 2026, from the library and the outputs of the study drivers. Each script writes into `--outdir` (default as the studies: `$XERICH_OUT`, else `xerich-output/` next to the checkout); `--only NAME ...` draws a subset; every PNG carries the provenance record (main README, Provenance). Run from any directory, e.g. `python scripts/talk_figures/sketches.py --outdir out/`.

| Script | Content | Inputs |
|---|---|---|
| `sketches.py` | set-up sketches | none (constants and layouts) |
| `model_plots.py` | Xe and C₄F₁₀ index, detection efficiency, toy acceptance, Rayleigh scattering in the tile | `--hitmap`, `--toy`; `rayleigh` runs the Monte Carlo of `studies/sketch_effects.py` figure 9 (`--seed`, `--nproc`, 8) |
| `rates.py` | ring rates | `--summary` |
| `mirror_decision.py` | 2" or 3" short-focus mirror: rings and hours for a 5σ Xe − air shift of the aerogel ring | `--summary`; its own Monte Carlo and pseudo-experiments (`--parts mc,pseudo,plot`, `--data`, `--nproc`, 16; about 30 min on one core) |
| `tile_hits.py` | effect of the tile on the board hits, configuration 5 | its own Monte Carlo (`--nproc`, 8; about 20 min on one core); `--replot` redraws from `--input` |
| `crops.py` | figures cut from driver figures | `--event-displays`, `--short-f` |
| `talk_common.py` | shared command line, matplotlib style reset, PNG writer, ring threshold (7 expected photons) and trigger acceptance | |

Inputs (each default `<outdir>/<file>`) and the drivers that write them, with their default options:

| Input | Driver |
|---|---|
| `hitmap_onaxis.npz` | `studies/hitmap_onaxis.py` |
| `toy_76.npz` | `studies/toy_aerogel.py` |
| `cosmic_rates_summary.json` | `studies/cosmic_rates.py --outdir D`, then `studies/cosmic_rates_plots.py --input D` |
| `event_displays_<tag>.png` | `studies/event_displays.py`, then `studies/event_displays_plots.py` |
| `short_f_gas_ring.png` | `studies/short_f_mirrors.py` |

From the same inputs the scripts reproduce the talk figures pixel for pixel, except where the matplotlib version changes the rendering (some talk figures were drawn with matplotlib 3.10.8), where a value is now computed instead of typed (the ARC indices, the gas-ring radius and the trigger acceptance, rounded in the talk), and in two sketches: the open questions without fill times and the set-up schematic without the talk version's colour legend. Not included: photographs and figures taken from the literature.

| Content | Output | Script (`--only`) |
|---|---|---|
| ARC central-barrel cell (C₄F₁₀ and aerogel): rays and the two rings on the sensor plane | `arc_cell_rings.png` | `sketches.py arc_cell` |
| refractive index of Xe vs pressure and of C₄F₁₀; gas-ring profile, Xe 2 bar vs C₄F₁₀ | `xe_vs_c4f10.png` | `model_plots.py xe_c4f10` |
| SiPM board: pads, pitch and the gap between the arrays | `sipm_board.png` | `sketches.py sipm_board` |
| detection efficiency vs wavelength of the ARC simulation SiPM and of the board. "DRD4 WP3.3 board": the ARC prototype board (design record §4), developed in task 3.3 of work package 3 ("RICH and other imaging detectors") of DRD4, the CERN R&D collaboration on photon detectors and particle identification ([proposal CERN-DRDC-2024-001](https://cds.cern.ch/record/2884872), where it is task 4.3.3; R. Cardinale, RICH2025, slide 8) | `qe_vs_pde.png` | `model_plots.py qe_pde` |
| configuration 5: gas and aerogel rings on the board; the aerogel light misses the mirror | `aerogel_footprint.png` | `sketches.py footprint` |
| configuration 5: side view of the board region (cooling plate, SiPM, gap, tile) | `board_tile_zoom.png` | `sketches.py board_tile_zoom` |
| side views of the five configurations | `configurations.png` | `sketches.py configurations` |
| simulation chain, steps 1–6 | `sim_chain.png` | `sketches.py sim_chain` |
| trigger counters and their angular acceptance | `trigger.png` | `sketches.py trigger` |
| gas and aerogel photons on the board vs muon zenith angle | `acceptance_vs_angle.png` | `model_plots.py acceptance` |
| Rayleigh scattering in the tile: photon paths and where the light lands | `rayleigh_tile.png` | `model_plots.py rayleigh` |
| the muon's own Cherenkov light in the SiPM window | `window_cherenkov.png` | `sketches.py window` |
| event displays of configurations 1–5 and of the 2" or 3" mirror | `event_displays_<tag>.png` | `studies/event_displays_plots.py` |
| ring rates vs the minimum expected photons per ring | `rates_vs_min_photons.png` | `rates.py vs_min_photons` |
| ring rates per configuration, ≥ 7 expected photons | `rates_per_config.png` | `rates.py per_config` |
| two open questions: the Xe temperature in the box, the Xe filling of the tile pores (the October 2026 layout, board in the Xe; the planned pressure window of design record §4 is not drawn) | `open_questions.png` | `sketches.py open_questions` |
| set-up schematic: pressure box, board, tile, mirrors, trigger, cooling, gas system (the October 2026 layout, board in the Xe; the planned pressure window of design record §4 is not drawn) | `setup_schematic.png` | `sketches.py setup` |
| one event per configuration, board panels of the event displays | `summary_strip.png` | `crops.py summary_strip` |
| short-focus mirror, 2" or 3": rates and the hours for a 5σ Xe − air shift | `mirror_decision.png` | `mirror_decision.py` |
| configuration 5, the tile and the board hits: refraction of the gas light, ghosts from the tile faces, aerogel light reflected at the bottom face, total internal reflection vs zenith | `tile_hits_refraction.png`, `tile_hits_ghosts.png`, `tile_hits_aerogel_reflection.png`, `tile_hits_tir.png` | `tile_hits.py` |
| configurations 2 and 3: the small gas ring on the board | `short_f_onaxis_maps.png` | `studies/short_f_mirrors.py` |
| | `small_gas_ring_pixels.png` | `crops.py gas_ring_pixels` |
| configuration 4: ring size, air vs Xe | `prox_maps.png`, `prox_signal.png` | `studies/proximity_config4.py` |
| chromatic dispersion, spherical aberration, polarisation | `sketch_effects_{5_chromatic,6_spherical_aberration,8_polarisation}.png` | `studies/sketch_effects.py` |
| cosmic muons: spectrum, thresholds, angle vs momentum; aerogel-ring shift at each muon's velocity | `cosmic_spectrum_{zenith,thresholds,angle_vs_p}.png`, `cosmic_rates_aerogel_shift.png` | `studies/cosmic_spectrum.py`, `studies/cosmic_rates_plots.py` |
