# AntennaSim — Design and implementation plan

An electromagnetic antenna simulator built from scratch, with in-house solvers, GPU-accelerated 2D/3D visualization and validation against theory and reference software.

**Status (December 2026):** Phases 0, 1 and 2 complete. Development is done with Claude Opus.

### Agreed priorities
1. **Antennas:** dipoles, dipole arrays and Yagi-Uda. The rest of the catalogue comes later.
2. **Graphics early:** a minimal viewer (Phase 2) right after the analytical theory.
3. **No lab:** validation relies on theory, NEC-2, literature and physical invariants.

---

## 0. Summary of decisions

| Topic | Proposal |
|---|---|
| Language | **Rust** |
| Main solver | Thin-wire **Method of Moments (MoM)**, mixed-potential EFIE |
| Later solvers | Surface MoM (RWG), GPU FDTD, Physical Optics |
| Linear algebra | CPU in `f64` (`faer` + `rayon`) |
| GPU | `wgpu` (Vulkan / DX12) with WGSL shaders |
| Interface | `egui` / `eframe` |
| Project format | Human-readable text (TOML) |
| Golden rule | **No result is accepted without a test that compares it against a reference** |

### Development machine

| Component | Detected | Consequence for the design |
|---|---|---|
| CPU | i5-12500H, 12 cores / 16 threads | Parallel MoM matrix fill |
| RAM | 15.7 GB | A dense complex `f64` matrix with N = 10 000 takes 1.6 GB: plenty for wire antennas |
| GPU | GTX 1650, 4 GB, no RT cores | Excellent for fields and visualization in `f32`; `f64` very slow; FDTD limited by VRAM |
| Toolchain | Rust 1.99.1, VS Community 2022, CMake, Python 3.12 | Ready to start; CUDA (`nvcc`) is not on the PATH and is not needed |

---

## 1. Choice of language

| Criterion | Rust | C++ | Julia | Python + NumPy |
|---|---|---|---|---|
| Performance | Very high | Very high | High | Low outside libraries |
| Reliability (memory, threads) | Guaranteed by the compiler (except `unsafe`) | Depends on discipline | Good | Good |
| Executable footprint | Single binary | Binary + DLLs | Heavy runtime | Interpreter + packages |
| Numerical ecosystem | Sufficient and growing | The most mature | Excellent | Excellent |
| GPU + interface | `wgpu` + `egui`, integrated | CUDA + Qt/ImGui | Possible, less convenient | Third-party dependent |

**Recommendation: Rust.** It is lightweight, fast, and rules out the classes of bugs that are hardest to debug in parallel numerical code.

**Accuracy does not come from the language**, but from the formulation, numerical integration, meshing and validation. That is where most of the effort goes.

Python is used only as an auxiliary tool: generating reference data and comparing curves.

### Candidate dependencies

`num-complex`, `faer` (dense complex LU), `rayon`, `glam`, `wgpu`, `eframe`/`egui`, `egui_plot`, `serde` + `toml`, `clap`, `approx`, `criterion`. Versions are pinned in Phase 0, after checking `wgpu`/`egui` compatibility.

**Pinned in Phase 0:** `eframe`/`egui`/`egui-wgpu` 0.38.0 (with `wgpu` 30.0.2), `num-complex` 0.4.6, `approx` 0.7.0. **Phase 1:** `clap` 4.6.10. **Phase 2:** `glam` 0.34.3, `bytemuck` 1.25.2, `rayon` 1.12.0. The rest are pinned when introduced.

---

## 2. Realism: fidelity levels

No method is good for everything. The program will have several engines and will always report which one was used and whether the case is within its range of validity.

| Level | Engine | Good for | Limitations |
|---|---|---|---|
| L0 | Analytical formulas | Dipoles, loops, array factor; reference and preview | Assumed current, no real coupling |
| L1 | **Wire MoM** | Dipoles, monopoles, loops, Yagis, helices, arrays, LPDA | Radius ≪ λ, no volumetric dielectrics |
| L2 | L1 + ground and materials | Losses, real ground, loads, lines | Real ground needs Sommerfeld to be accurate near the ground |
| L3 | Surface MoM (RWG) | Finite ground planes, slots, small reflectors | O(N²) memory, O(N³) solve |
| L4 | **GPU FDTD** | Patches, dielectrics, wideband, time-domain animation | Staircased geometry, domain limited by VRAM |
| L5 | Physical Optics / aperture | Dishes, horns, electrically large structures | High-frequency approximation |

---

## 3. Physical and numerical foundations

Conventions: phasors with `e^{+jωt}`, SI units, spherical coordinates (θ from +Z, φ from +X), peak amplitudes.

### 3.1 Thin-wire MoM (core of the program)

- **Equation:** mixed-potential EFIE (MPIE). The tangential component of `E_inc + E_scattered` on the conductor equals `Z_s · I`.
- **Basis functions:** triangular (piecewise-linear current) with Galerkin testing. As a second option, piecewise sinusoidal, to compare convergence.
- **Junctions:** split basis functions satisfying Kirchhoff's current law at nodes with 2 or more wires.
- **Kernel:** reduced kernel for far terms; singularity extraction or exact kernel (elliptic integrals) for self and neighbouring terms.
- **Integration:** Gauss-Legendre quadrature with order adapted to distance.
- **Excitation:** delta-gap, magnetic frill, incident plane wave (receive mode).
- **Losses:** internal impedance per unit length of a round wire with skin effect:
  `Z' = γ/(2πaσ) · I₀(γa)/I₁(γa)`, with `γ = √(jωμσ)`.
- **Loads:** series/parallel R, L, C, traps, distributed loads.
- **Networks:** transmission lines and two-ports between segments (needed for LPDAs and fed arrays).
- **Solve:** dense LU with pivoting; condition number estimate.

### 3.2 Ground

1. Free space.
2. Infinite PEC plane via image theory.
3. Real ground with Fresnel reflection coefficients (ε_r, σ).
4. Sommerfeld integrals with interpolation tables (advanced).
5. Radials: buried or elevated.

### 3.3 Far field and near field

- Far: `E(r) = −jωμ e^{−jkr}/(4πr) ∫ [J − (J·r̂) r̂] e^{jk r̂·r'} dv'`
- Near: full E and H from potentials (1/r, 1/r², 1/r³ terms), with no far-field approximations, evaluated on the GPU.

### 3.4 Validity rules (checked automatically)

- Segment length between λ/40 and λ/10.
- Sufficiently large segment/radius ratio; warning if Δ/a is small.
- Radius ≪ λ.
- Warning for wires that cross or nearly touch without a junction.
- Warning for low-frequency breakdown (electrically very small loops).
- **One-click convergence study:** refines the mesh until Z_in and gain settle.

---

## 4. Catalogue of computed parameters

### Port and circuit
Input impedance and admittance, S11, VSWR, return loss, reflection coefficient, resonance and anti-resonance frequencies, bandwidth (by VSWR or S11), Q factor (and Chu limit), multiport Z/Y/S matrices, active impedance in arrays, mutual coupling.

### Radiation
Radiation intensity, power density, directivity, gain, realized gain (dBi, dBd), accepted, radiated and dissipated power, radiation and loss resistance, radiation and total efficiency, beam solid angle, beam efficiency.

### Pattern
HPBW and FNBW in E and H planes, side-lobe level and position, nulls, front-to-back and front-to-side ratios, direction of maximum, take-off angle over ground, grating lobes.

### Polarization
Axial ratio, ellipse tilt, sense of rotation, RHCP/LHCP components, co-polar and cross-polar (Ludwig-3), cross-polar discrimination, polarization mismatch factor, Poincaré sphere.

### Reception and system
Effective area, vector effective length, antenna factor, link budget (Friis), two-ray model, antenna noise temperature, G/T, monostatic and bistatic RCS.

### Fields and currents
Current distribution (magnitude and phase), charge, near E and H, real and reactive Poynting vector, stored energy, reactive, Fresnel and Fraunhofer region distances, phase centre.

### Exposure
Safety distances against ICNIRP limits for E field, H field and power density in free space.

---

## 5. Antenna catalogue

| Priority | Family | Models | Engine | Phase |
|---|---|---|---|---|
| **1** | Dipoles | Hertzian, short, λ/2, arbitrary length | L0 → L1 | 1–3 |
| **1** | Dipoles (variants) | Folded, V, inverted V, off-centre fed, trapped | L1 | 4 |
| **1** | Dipole arrays | Linear, collinear, planar, circular, turnstile, curtain with PEC reflector | L0 → L1 | 1, 4, 5 |
| **1** | Yagi-Uda | Parametric design, simple or folded driven dipole, long boom, stacked Yagis | L1 | 4 |
| 2 | Dipole derivatives | LPDA, Moxon | L1 | 4 |
| 3 | Monopoles | λ/4, 5λ/8, ground plane with radials, inverted L, J-pole | L1/L2 | 9 |
| 3 | Loops | Small, circular, square, delta, quad and cubical quad | L1 | 9 |
| 3 | Other wire antennas | Helices, spirals, rhombic, discone, fractals | L1 | 9 |
| 4 | Surface | Corner reflector, finite ground plane, slot | L3 | 10 |
| 4 | Planar | Rectangular and circular patch, PIFA, Vivaldi | L4 | 11 |
| 4 | Aperture | Horns, dish (prime focus, Cassegrain) | L5 | 12 |

Also: a **free-form geometry editor** based on wires and points, with variables and expressions (`L = 0.47*lambda`).

---

## 6. Visualization and interface

### 6.1 Antenna drawings (plan, elevation and side views)
- Three synchronized orthographic views plus an isometric one.
- Automatic dimensions in metres and in λ.
- Visible segmentation, ports, loads and ground.
- Current overlaid as colour or thickness.
- Export to SVG, DXF and PDF with title block.

### 6.2 Plots
- **Polar:** E and H planes, azimuth, elevation and arbitrary cuts; linear, dB and ARRL-style log scales.
- **Cartesian:** pattern versus θ or φ, with HPBW, SLL and null markers.
- **Maps:** θ–φ and u–v projection.
- Interactive **Smith chart**.
- Curves versus frequency: Z, VSWR, S11, gain, F/B, efficiency.
- Overlay of several simulations, "ghost" curves and markers.

### 6.3 3D viewer (GPU)
- Deformed, coloured 3D pattern (gain, co-polar, cross-polar, axial ratio).
- Antenna and pattern overlaid, with transparency.
- Real-time near-field cut planes.
- **Time-domain animation** `Re{E·e^{jωt}}`: watch the wave detach from the antenna.
- Field lines, arrows, isosurfaces, Poynting flow lines.
- Animated polarization ellipses on the sphere.
- Ray-marched volume rendering.
- Orbit camera, high-resolution screenshots and video export.

### 6.4 User experience
- Geometry and frequency sliders with **live recomputation**.
- Fast preview (coarse mesh) while dragging, fine result on release.
- Computation on separate threads: the interface never freezes and jobs can be cancelled.
- Permanent validity and convergence indicator.

---

## 7. Architecture

```
AntennaSim/
├─ Cargo.toml                 # workspace
├─ crates/
│  ├─ em-core/                # constants, units, complex vectors, special functions, quadratures
│  ├─ em-geometry/            # wires, surfaces, meshing, parametric primitives, validation
│  ├─ em-analytic/            # L0
│  ├─ em-mom-wire/            # L1 and L2
│  ├─ em-mom-surface/         # L3
│  ├─ em-fdtd/                # L4
│  ├─ em-asymptotic/          # L5
│  ├─ em-post/                # fields and all parameters
│  ├─ em-arrays/              # array factor and synthesis
│  ├─ em-optim/               # optimization and tolerances
│  ├─ em-io/                  # projects, NEC, Touchstone, CSV, DXF, SVG, VTK
│  ├─ em-gpu/                 # wgpu compute pipelines
│  ├─ app-cli/                # batch execution
│  └─ app-gui/                # interface and rendering
├─ validation/                # reference cases and tolerances
├─ examples/                  # example antennas
└─ docs/                      # theory and derivations
```

Principles:
- Physics separated from the interface: everything can be run and tested from the CLI.
- All engines implement a common interface: *geometry + excitation + frequency → currents/fields → parameters*.
- GPU optional: there is always a CPU `f64` path that serves as the reference for the GPU.

### CPU / GPU split

| Task | Where | Precision |
|---|---|---|
| MoM fill and solve | CPU | `f64` |
| Far and near field on dense grids | GPU | `f32` |
| FDTD | GPU | `f32` |
| Rendering | GPU | — |

On the GPU, positions and phases are rescaled in units of λ so as not to lose precision in `f32`.

---

## 8. Implementation phases

Each phase ends with something that works and with its tests green. Durations are rough estimates for part-time work (about 10 h/week).

### Phase 0 — Foundations (1 week)
- [x] `git init`, Cargo workspace, formatting, `clippy`, tests.
- [x] Verify the MSVC toolchain and a minimal `eframe` + `wgpu` window running on the GTX 1650.
- [x] `em-core`: constants, complex numbers, quadratures, special functions (complex Bessel, Si/Ci).

**Acceptance:** special functions and quadratures match tabulated values; the window starts on the NVIDIA GPU.

### Phase 1 — Analytical theory: dipoles and arrays (1–2 weeks)
- [x] Hertzian dipole and arbitrary-length dipole with sinusoidal current.
- [x] Array factor and pattern multiplication for dipole arrays (linear and planar).
- [x] Integration over the sphere: directivity, radiated power, HPBW, side lobes.
- [x] Self and mutual impedance by the induced EMF method.
- [x] CLI that exports CSV.

**Acceptance:** the analytical cases in section 9.

*Done:* crates `em-post` (common `Radiator` interface, sphere quadrature, cut analysis), `em-analytic` (Hertzian/short/sinusoidal dipoles, monopole over PEC, uniform loop, isotropic source, induced EMF), `em-arrays` (array factor, layouts, steering) and `app-cli` (`antennasim` binary). Also added, because the §9.1 cases need them: the λ/4 monopole and the small loop. Every row of §9.1 is checked by `crates/em-analytic/tests/acceptance_9_1.rs`; tighter checks compare with 30-digit mpmath references (`validation/reference/gen_analytic_dipoles.py`) and with closed forms for arrays of isotropic sources, and an invariant ties far field and induced EMF together (P_rad = ½ Re IᴴZI, agreement 10⁻¹¹).

### Phase 2 — Minimal viewer (1–2 weeks)
The goal is to see results as soon as possible, without building the final interface yet.

- [x] 3D view with orbit camera: dipoles drawn and 3D pattern coloured in dB.
- [x] Polar plot of the E and H planes.
- [x] Live sliders: length, number of elements, spacing, uniform amplitude and progressive phase.
- [x] Panel with directivity, HPBW and side-lobe level.

**Pending:** interface polish (layout, sizes, labels, general look). The viewer meets the acceptance criterion and is usable as is; the polish is tracked in Phase 6 so it does not block Phase 3.

Out of scope in this phase: dimensions, Smith chart, animations, geometry editor and compute shaders.

**Acceptance:** moving a slider updates the pattern smoothly, and the displayed values match those of the CLI.

> The viewer is designed to consume the common engine interface: when the MoM arrives it plugs in without being rewritten.

*Done:* `em-post` gained `PatternSummary`, the single function that decides which cuts are analysed (principal cuts, cuts through the maximum and the **E- and H-planes** through the beam maximum, IEEE Std 145, as great-circle cuts) and that both the CLI and the viewer report; its E/H planes are checked against closed-form beamwidths (`crates/em-post/tests/principal_planes.rs`). `app-gui` is now the viewer: a wgpu 3D view inside egui (orbit camera, pattern coloured and scaled in dB over an adjustable range, single-layer transparency over the antenna, MSAA), E- and H-plane polar plots, sliders for every parameter of `antennasim array`, and a results panel with the equivalent CLI command. The physics runs in two "latest wins" background threads (3D grid in parallel with `rayon`; summary with the CLI's code), with a coarser grid while a slider is held and the full one on release. The viewer also opens the model of a CLI command (`app-gui --n1 8 --beta1 -45 …`).

*Acceptance:* (1) `crates/app-cli/tests/gui_parity.rs` runs the `antennasim` binary with the command generated by the viewer for six configurations (λ/2 dipoles, 8 × 4 steered planar array, isotropic line, endfire Hertzian dipoles, 3 × 3 short dipoles along x, long dipoles with grating lobes) and checks that directivity, direction of the maximum and HPBW/FNBW/SLL in both planes are printed identically. (2) `app-gui --smoke` drags the β1 slider one step per frame for 120 frames on the GTX 1650: default array, 119 new 3D patterns drawn, frames 10 ms mean, 11–13 ms max; worst case (16 × 16 dipoles at 2 λ, 256 elements) 45 new patterns during the drag with frames ≤ 17 ms, then the full 361 × 720 grid on release.

### Phase 3 — Straight-wire MoM (3–4 weeks)
- [ ] Geometry, meshing, triangular basis functions, Z matrix, LU.
- [ ] Delta-gap and magnetic frill.
- [ ] Currents, Z_in, far field.
- [ ] Power balance and convergence study.
- [ ] In the viewer: current along the wire and Z_in.

**Acceptance:** dipole compared with NEC-2; input power = radiated power (error < 1 %) without losses.

### Phase 4 — Multiple elements: Yagis and real arrays (3–4 weeks)
- [ ] Multiple wires, parasitic elements, several excitations, mutual coupling.
- [ ] Junctions (folded dipole, V).
- [ ] Infinite PEC ground and reflector, finite conductivity, loads, transmission lines.
- [ ] Parametric templates: Yagi-Uda, dipole arrays, dipole variants, LPDA, Moxon.
- [ ] Frequency sweep with adaptive interpolation.
- [ ] Import and export `.nec` files.

**Milestone:** first Yagi simulated and visible in 3D.
**Acceptance:** battery of dipoles, arrays and Yagis against NEC-2.

### Phase 5 — Parameters and arrays (2–3 weeks)
- [ ] Full catalogue from section 4.
- [ ] S matrix, active impedance, beam steering, grating lobes.
- [ ] Synthesis: uniform, binomial, Dolph-Chebyshev, Taylor, Schelkunoff, Woodward-Lawson.
- [ ] Touchstone export.

**Milestone:** complete numerical simulator for dipoles, arrays and Yagis.

### Phase 6 — Full interface and 2D graphics (3–4 weeks)
- [ ] Polish of the Phase 2 viewer interface (pending from Phase 2).
- [ ] Parametric editor, plan/elevation/side views with dimensions.
- [ ] Full polar, Cartesian, Smith, sweeps.
- [ ] Save and load projects; export figures.

### Phase 7 — Advanced 3D viewer and GPU (2–3 weeks)
- [ ] Compute shaders for fields; near-field cuts and time-domain animation.
- [ ] Field lines, Poynting, polarization, ray marching.

**Acceptance:** GPU versus CPU `f64` with relative error < 0.1 % outside regions of near-zero field.

### Phase 8 — Assisted design (2–3 weeks)
- [ ] Optimizers: Nelder-Mead, differential evolution, PSO, CMA-ES, NSGA-II (gain / F-B / bandwidth Pareto front for a Yagi).
- [ ] L, π and T matching networks, stubs, λ/4, gamma match, baluns.
- [ ] Monte Carlo tolerance analysis.
- [ ] Real ground (Fresnel, then Sommerfeld).

### Phase 9 — Remaining wire antennas (2–3 weeks)
- [ ] Monopoles, loops, helices, spirals, rhombic, discone, fractals.

### Phase 10 — Surface MoM (4–6 weeks)
- [ ] Triangular meshing, RWG basis functions, wire-surface junction.
- [ ] Mesh import (STL, Gmsh).

### Phase 11 — GPU FDTD (4–6 weeks)
- [ ] Yee grid, CPML, lossy dielectrics.
- [ ] Lumped ports, Gaussian pulse, wideband S11.
- [ ] Near-field to far-field transformation.
- [ ] Patches on FR-4 and Rogers.

With 4 GB of VRAM, the prudent target is on the order of 20–30 million cells.

### Phase 12 — High frequency (3–4 weeks)
- [ ] Aperture integration for horns.
- [ ] Physical Optics for reflectors, spillover, blockage, aperture efficiency, surface tolerance (Ruze).

### Phase 13 — Nerdy extras (no deadline)
- [ ] **Characteristic mode analysis** (`X·J = λ·R·J`).
- [ ] Time domain: pulse radiation.
- [ ] Pattern reconstruction from near field (NF-FF) and spherical wave expansion.
- [ ] Fundamental limits for small antennas.
- [ ] MIMO: envelope correlation, diversity gain, capacity.
- [ ] Adaptive beamforming (MVDR, LMS) and DoA estimation (MUSIC, ESPRIT).
- [ ] Radio link over a terrain profile, Fresnel zones, diffraction.
- [ ] Satellite links from TLEs and antenna pointing.
- [ ] Sonification or "oscilloscope" mode for the received signal.
- [ ] Import external Touchstone files to overlay them on the simulation.
- [ ] Teaching mode: shows the equations and the Z matrix with each result.
- [ ] Python bindings.

---

## 9. Validation

### 9.1 Analytical cases (level L0)

| Case | Reference |
|---|---|
| Hertzian dipole | D = 1.5 (1.76 dBi); R_r = 80π²(l/λ)² Ω |
| λ/2 dipole, sinusoidal current | D = 4/Cin(2π) ≈ 1.641 (2.15 dBi; Balanis rounds it to 1.643); HPBW ≈ 78°; Z ≈ 73.1 + j42.5 Ω (very thin wire) |
| λ dipole, sinusoidal current | D ≈ 2.41 (3.82 dBi); HPBW ≈ 47.8° |
| λ/4 monopole over infinite PEC | Z ≈ 36.5 + j21.3 Ω; D ≈ 5.16 dBi |
| Small loop | R_r = 20π²(C/λ)⁴ Ω; D = 1.5 |
| Two parallel λ/2 dipoles at d = λ/2 | Z₁₂ ≈ −12.5 − j29.9 Ω |

These values assume an ideal current distribution. The MoM, with a finite radius, **does not have to match them exactly**, especially in impedance.

### 9.2 Numerical cross-check
- NEC-2 (e.g. `nec2c` or 4nec2) as the external reference program, with the same geometry and segmentation.
- Initial tolerances, to be tuned: gain ±0.1 dB; resistance and reactance ±3 % or ±2 Ω.
- NEC-2 has limitations too; a discrepancy is investigated, not settled by assuming who is right.

### 9.3 Experimental and literature cross-check
- Yagi designs from NBS Technical Note 688 (Viezbicke).
- Examples from Balanis, *Antenna Theory*.
- Measurements published in papers and handbooks, noting their uncertainty when known.

There is no lab access, so there will be no measurements of our own: the program can be thoroughly verified numerically, but not experimentally validated by ourselves.

### 9.4 Physical invariants (automatic tests in every case)
- Reciprocity: `Z_ij = Z_ji`.
- Conservation: `P_in = P_rad + P_loss`.
- Average gain over the sphere = radiation efficiency.
- Positive input resistance for passive one-port antennas.
- Pattern symmetry consistent with the geometry's symmetry.
- Convergence under mesh refinement.

---

## 10. Performance targets

Targets to be measured with `criterion`, not guaranteed figures.

| Operation | Target |
|---|---|
| MoM, N = 200, one frequency | < 20 ms (interactive) |
| MoM, N = 2000 | < 2 s |
| 101-point sweep, N = 200 | < 2 s |
| 1° × 1° 3D pattern on the GPU | < 50 ms |
| 512 × 512 near-field cut | ≥ 30 fps with moderate N |

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| Poorly integrated kernel singularities | Analytical extraction and convergence tests from Phase 3 |
| Junctions with different radii or tight angles | Validity warnings and dedicated test cases |
| Sommerfeld is hard | Start with PEC and Fresnel; flag the result as approximate |
| `f32` precision on the GPU | CPU reference and automatic comparison |
| 4 GB VRAM and buffer size limits | Split the domain into several buffers; estimate memory before launching |
| Huge scope | Close the MVP (Phases 0–7: dipoles, arrays and Yagis) before extending the catalogue, surfaces or FDTD |

---

## 12. Core references

- C. A. Balanis, *Antenna Theory: Analysis and Design*.
- W. L. Stutzman and G. A. Thiele, *Antenna Theory and Design*.
- R. F. Harrington, *Field Computation by Moment Methods*.
- W. C. Gibson, *The Method of Moments in Electromagnetics*.
- G. J. Burke and A. J. Poggio, *Numerical Electromagnetics Code (NEC) — Method of Moments*.
- S. M. Rao, D. R. Wilton and A. W. Glisson, "Electromagnetic scattering by surfaces of arbitrary shape", *IEEE TAP*, 1982.
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The FDTD Method*.
- IEEE Std 145, definitions of terms for antennas.

---

## 13. Next steps

1. Phase 0: foundations. ✅
2. Phase 1: pattern and directivity of dipoles and arrays. ✅
3. Phase 2: **first result on screen** (minimal viewer). ✅
4. Phase 3: impedance of a dipole computed with our own MoM and compared with NEC-2.
5. Phase 4: first Yagi.

### How to resume work
Read this whole document, start with the first phase that has unchecked boxes, tick them off as they are completed, and do not consider a phase closed until its acceptance criterion is met.
