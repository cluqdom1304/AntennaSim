# AntennaSim

An electromagnetic antenna simulator written from scratch in Rust: in-house solvers, GPU-accelerated 2D/3D graphics and, above all, **results checked against theory and reference software**.

This is a personal project, built for fun and out of a genuine love for antennas and electromagnetics (yes, I'm a bit of a nerd). There's no rush and no commercial intent: the idea is to enjoy building it properly, understand every equation behind it, and end up with a tool for playing around with dipoles, arrays and Yagis while watching how they radiate. It is free software, and contributions are welcome.

> **Current status (December 2026): Phase 2 complete.** A command-line tool computes the patterns, directivity, beamwidths, side lobes and impedances of ideal dipoles, monopoles, loops and dipole arrays (analytical models with an assumed current), and exports them as CSV. A GPU viewer shows dipole arrays and their 3D pattern live while you move sliders, with E- and H-plane polar plots and the same numbers as the CLI. There is no numerical solver (MoM) yet: that is the next step (Phase 3). The full plan is in [`PLAN.md`](PLAN.md).

---

## Contents

1. [What the program will do](#what-the-program-will-do)
2. [What works today](#what-works-today)
3. [Installation and usage](#installation-and-usage)
4. [Repository layout](#repository-layout)
5. [Development](#development)
6. [Validation](#validation)
7. [Documentation](#documentation)
8. [Roadmap](#roadmap)
9. [License](#license)

---

## What the program will do

- **Priority antennas:** dipoles (and variants: folded, V, inverted V, trapped…), dipole arrays and Yagi-Uda antennas. Monopoles, loops, helices, LPDAs, patches, horns and dishes will come later.
- **Several numerical engines**, each one reporting its range of validity:

  | Level | Engine | Used for |
  |---|---|---|
  | L0 | Analytical formulas | Ideal dipoles, array factor; reference and quick preview |
  | L1–L2 | Thin-wire Method of Moments (MoM) | Dipoles, Yagis, real arrays, ground, loads, losses |
  | L3 | Surface MoM (RWG) | Finite ground planes, small reflectors |
  | L4 | GPU FDTD | Patches, dielectrics, wideband, time-domain animation |
  | L5 | Physical Optics / aperture | Dishes and horns |

- **Parameters:** impedance, VSWR, S11, gain, directivity, efficiency, HPBW, side lobes, front-to-back ratio, polarization, effective area and much more (full catalogue in `PLAN.md`, §4).
- **Visualization:** polar and Cartesian patterns, Smith chart, 3D pattern, dimensioned antenna drawings, real-time near field and an animation of the wave leaving the antenna.
- **Nerdy extras:** optimizers (Yagi with a gain / F-B / bandwidth Pareto front), characteristic modes, beamforming, MIMO and more (`PLAN.md`, Phase 13).

## What works today

**`em-core` crate**, the numerical foundation:

- CODATA 2022 physical constants (c₀, μ₀, ε₀, η₀) and wavelength / wavenumber helpers.
- Complex numbers (`C64`) and real and complex 3D vectors, including the spherical basis (r̂, θ̂, φ̂).
- Quadratures: Gauss-Legendre of any order and adaptive Gauss-Kronrod 7-15 with error estimation.
- Special functions:
  - Bessel J₀, J₁, Y₀, Y₁, I₀, I₁ with **complex argument**, plus scaled versions that do not overflow (needed for the skin effect in wires).
  - Sine and cosine integrals Si, Ci and Cin.

**`em-post` crate**, shared by every engine:

- `Radiator`: the common far-field interface. Analytical models and arrays implement it today; the MoM solver will implement it too, so everything downstream (parameters, CLI, viewer) works unchanged.
- Integration over the sphere (Gauss-Legendre × trapezoidal rule, sized from the electrical size of the source so it converges to round-off): radiated power, pattern maximum and directivity.
- Pattern-cut analysis: half-power and first-null beamwidths, main lobes (including symmetric and grating lobes) and side-lobe level.
- `PatternSummary`: the standard set of analysed cuts (principal cuts and the **E- and H-planes** through the beam maximum) that both the CLI and the viewer report, so they always agree.

**`em-analytic` crate**, analytical models (level L0, assumed current distribution):

- Dipoles with uniform (Hertzian), triangular (short) or sinusoidal current, any length, position and orientation.
- λ/4 (or any height) monopole over an infinite perfect ground, by image theory.
- Circular loop with uniform current (small loop as its limit) and an isotropic point source.
- Self and mutual impedance of sinusoidal dipoles by the **induced EMF method**, for any relative position and orientation, from the exact near field of a sinusoidal filament.

**`em-arrays` crate**: array factor and pattern multiplication; linear, rectangular and circular layouts; progressive phase and beam steering.

**`antennasim` command (`app-cli`)**: summaries and CSV export for all of the above (see [Run](#run)).

**`app-gui`**, the viewer (`eframe` + `wgpu`, on the dedicated GPU when there is one):

- 3D view with an orbit camera: the dipoles (or isotropic sources) and the radiation pattern, scaled and coloured in dB over an adjustable dynamic range, semi-transparent over the antenna.
- E- and H-plane polar plots, with a read-out under the pointer.
- Live sliders for element type and length, element axis, grid plane, number of elements, spacing and progressive phase (uniform amplitude), plus broadside/endfire shortcuts.
- Panel with directivity, direction of the maximum, HPBW, FNBW and side-lobe level in both planes, and the equivalent `antennasim` command.
- The physics runs in background threads, so the interface never freezes; while a slider is held the 3D pattern uses a coarser grid, and the full one when it is released.

## Installation and usage

### Requirements

| What | Details |
|---|---|
| **Rust** | 1.90 or newer. Install it with [rustup](https://rustup.rs/). |
| **System C/C++ toolchain** | **Windows:** Visual Studio Build Tools with the "Desktop development with C++" workload. **Linux:** `gcc` or `clang`. **macOS:** `xcode-select --install`. |
| **GPU** | Anything with Vulkan, DirectX 12 or Metal. If there are two (e.g. integrated + NVIDIA on a laptop), the program uses the dedicated one. |
| **Linux, for the window** | X11/Wayland development packages. On Debian/Ubuntu: `sudo apt install libxkbcommon-dev libwayland-dev libx11-dev libxcursor-dev libxrandr-dev libxi-dev libvulkan-dev` |
| **Python 3 + mpmath** *(optional)* | Only to regenerate the test reference data: `pip install mpmath`. |

### Download and build

```bash
git clone https://github.com/cluqdom1304/AntennaSim.git
cd AntennaSim
cargo build --release
```

The first build takes a few minutes because it downloads and compiles the dependencies.

### Run

The `antennasim` command-line tool:

```bash
# Half-wave dipole: power, directivity, impedance and beam parameters
cargo run --release -p app-cli -- dipole --length 0.5 --radius 1e-6

# Same, exporting the principal cuts and the full 3D pattern as CSV
cargo run --release -p app-cli -- dipole --cuts-csv cuts.csv --grid-csv grid.csv

# Quarter-wave monopole over perfect ground, and a small loop
cargo run --release -p app-cli -- monopole --height 0.25
cargo run --release -p app-cli -- loop --circumference 0.05

# 8 × 4 array of vertical half-wave dipoles in the XY plane, beam steered to θ = 30°, φ = 45°
cargo run --release -p app-cli -- array --n1 8 --n2 4 --plane xy --steer 30,45

# Mutual impedance of two parallel half-wave dipoles versus spacing
cargo run --release -p app-cli -- mutual --spacing 0.05:3:0.01 --csv mutual.csv
```

Lengths are in wavelengths unless they carry a unit (`1.2m`, `30cm`, `5mm`); the default frequency (299.792458 MHz) makes λ = 1 m. `antennasim help <command>` lists every option. Example output:

```text
AntennaSim — analytical model (level L0: assumed current distribution)
  Model                   : dipole (sinusoidal current), L = 0.5 λ (0.5 m), axis z
  Frequency               : 299.792458 MHz (λ = 1 m)
  Reference               : maximum current I_m = 1 A
  Radiated power          : 36.539505 W
  Directivity             : 1.6409224 (2.1509 dBi) at θ = 90.000°, φ = 0.000°
  Radiation resistance    : 73.079010 Ω (from P_rad; closed form 73.079010 Ω)
  Impedance (induced EMF) : 73.0790 + j42.5147 Ω referred to I_m; wire radius 1e-6 λ (1e-6 m)
  Input impedance         : 73.0790 + j42.5147 Ω
  Pattern cut             peak dBi   at (°) beams  HPBW (°)  FNBW (°)  SLL (dB)
  elevation φ=0°            2.1509   90.000     2    78.078   180.000         —
  elevation φ=90°           2.1509   90.000     2    78.078   180.000         —
  azimuth θ=90°             2.1509     omni     —         —         —         —
  E-plane                   2.1509    0.000     2    78.078   180.000         —
  H-plane                   2.1509     omni     —         —         —         —
```

The E- and H-planes are the cuts through the beam maximum that contain the electric and the magnetic field there (IEEE Std 145); their angles are measured from the maximum.

The viewer:

```bash
# Open the viewer (four vertical half-wave dipoles, λ/2 apart, by default)
cargo run --release -p app-gui

# Open it with the model of an `antennasim array` command (same options)
cargo run --release -p app-gui -- --n1 8 --n2 4 --beta1 -60 --beta2 45

# Quick check: computes and draws the pattern, drags the β1 slider for 120 frames
# measuring frame times, prints the GPU in use and exits.
# Exits with code 0 only if everything was drawn on a dedicated GPU.
cargo run --release -p app-gui -- --smoke
```

In the 3D view, drag to rotate, use the wheel to zoom and double-click to reset the camera. The **Copy command** button copies the equivalent CLI command, which prints the same values as the panel.

To force a specific backend, use the `wgpu` environment variables, e.g. `WGPU_BACKEND=dx12` or `WGPU_BACKEND=vulkan`.

The detected adapters are logged to the console by default (`RUST_LOG=app_gui=info`).

### Run the tests

```bash
cargo test --workspace
```

And to see the errors against the reference values:

```bash
cargo test -p em-core --test special_reference -- --nocapture
cargo test -p em-analytic --test acceptance_9_1 -- --nocapture   # PLAN §9.1 table
cargo test -p em-analytic --test reference_dipoles -- --nocapture
cargo test -p em-arrays --test arrays -- --nocapture
cargo test -p app-cli --test gui_parity -- --nocapture         # Phase 2: viewer = CLI
```

## Repository layout

```
AntennaSim/
├─ Cargo.toml              # workspace, dependency versions and shared lint rules
├─ PLAN.md                 # full design plan: physics, phases, validation, risks
├─ crates/
│  ├─ em-core/             # constants, complex numbers, quadratures, special functions
│  │  ├─ src/
│  │  └─ tests/            # tests against tables and against mpmath
│  ├─ em-post/             # Radiator interface, sphere integration, pattern cuts
│  ├─ em-analytic/         # analytical models (L0) and induced EMF impedances
│  ├─ em-arrays/           # array factor, layouts, steering
│  ├─ app-cli/             # `antennasim` command-line tool
│  └─ app-gui/             # viewer: 3D pattern, polar plots, sliders (eframe + wgpu)
├─ validation/
│  └─ reference/           # reference data and the scripts that generate it
└─ scripts/
   └─ check.ps1            # full check: format, clippy, tests and window
```

The crates for the other engines (`em-geometry`, `em-mom-wire`, `em-io`…) will be created in the phase that needs them; the planned architecture is in `PLAN.md`, §7.

## Development

### Principles

1. **Golden rule: no result is accepted without a test that compares it against a reference** (theory, tables, NEC-2, literature or physical invariants).
2. **Physics separated from the interface:** every computation lives in library crates that can be tested without a window.
3. **Accuracy before speed:** the solvers run in `f64` on the CPU; the GPU (`f32`) is used for visualization and fields, and always has a CPU path to be checked against.
4. **Every phase ends with its acceptance criterion met**; the next one doesn't start until it is.

### Physical conventions

- Phasors with `e^{+jωt}` time dependence.
- SI units throughout the code (metres, hertz, ohms…).
- Spherical coordinates: θ measured from +Z, φ from +X.
- Peak amplitudes, not RMS.

### Checks before pushing changes

```powershell
pwsh scripts/check.ps1          # format, clippy, tests and window smoke test
pwsh scripts/check.ps1 -NoGui   # same, without opening the window
```

Or by hand, on any system:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

The code is kept free of `clippy` warnings and formatted with `rustfmt` (settings in `rustfmt.toml`). `unsafe` code is forbidden at workspace level.

### Regenerating the reference data

Reference values are computed with mpmath and stored as CSV files under `validation/reference/`, which the tests embed at compile time:

```bash
python validation/reference/gen_special_functions.py   # Bessel, Si/Ci (50 digits)
python validation/reference/gen_analytic_dipoles.py    # dipole D, R, HPBW and mutual Z (30 digits)
```

### Main dependencies

| Crate | Purpose |
|---|---|
| `num-complex` 0.4 | Complex arithmetic |
| `eframe` / `egui` / `egui-wgpu` 0.38 (`wgpu` 30) | Window, interface and GPU |
| `approx` 0.7 | Comparisons in tests |
| `clap` 4.6 | Command-line parsing |
| `glam` 0.34, `bytemuck` 1.25 | Camera matrices and GPU vertex buffers |
| `rayon` 1.12 | Parallel sampling of the 3D pattern |

`faer` (linear algebra), `serde` + `toml` and `criterion` will be added as the phases need them.

### Contributing

Issues and pull requests are welcome. Before opening a pull request, run the checks above and add a test that compares any new result against a reference. Documentation is written in English.

## Validation

Checked automatically on every `cargo test`.

**Phase 2** (viewer):

| What | How | Result |
|---|---|---|
| Viewer values = CLI values | `gui_parity` test: runs `antennasim` with the command generated by the viewer for 6 configurations (λ/2 dipoles, 8 × 4 steered planar array, isotropic line, endfire Hertzian dipoles, 3 × 3 short dipoles along x, long dipoles with grating lobes) | Directivity, direction of the maximum and HPBW/FNBW/SLL in both planes printed identically |
| E- and H-planes | Synthetic beams with closed-form beamwidths (cos^m patterns, monopole on ground) | 10⁻⁸ rad |
| Smooth live update | `app-gui --smoke` drags β1 one step per frame for 120 frames (GTX 1650) | Default array: 119 new 3D patterns, frames 10 ms mean; 16 × 16 dipoles at 2 λ: 45 new patterns, frames ≤ 17 ms |

**Phase 1** (analytical models), the cases of `PLAN.md` §9.1 plus tighter references:

| Case | Computed | Reference | Agreement |
|---|---|---|---|
| Hertzian dipole: D | 1.5 | 1.5 | 5·10⁻¹³ |
| λ/2 dipole: D, HPBW | 1.640922 (2.1509 dBi), 78.0777° | mpmath, 30 digits | 10⁻¹⁰ rel., 10⁻⁷ ° |
| λ/2 dipole, a = 10⁻⁶ λ: Z | 73.0790 + j42.5147 Ω | Balanis: 73.1 + j42.5 Ω | ✔ |
| λ dipole: D, HPBW | 2.410998 (3.8220 dBi), 47.8351° | Balanis: 2.41, 47.8° | ✔ |
| Dipoles from 0.01 λ to 2 λ: D, R_rad, HPBW | — | mpmath, 30 digits | ≤ 10⁻¹⁰ rel. |
| λ/4 monopole on PEC: D, Z | 5.1612 dBi, 36.540 + j21.257 Ω | Balanis: 5.16 dBi, 36.5 + j21.3 Ω | ✔ |
| Small loop, C = 0.01 λ: D, R_r | 1.49999, 1.9725·10⁻⁶ Ω | 1.5, 20π²(C/λ)⁴ | O((ka)²) |
| Two λ/2 dipoles at d = λ/2: Z₁₂ | −12.5234 − j29.9079 Ω | Balanis: −12.5 − j29.9 Ω; mpmath | 10⁻⁸ Ω |
| Mutual Z, side by side and collinear (13 spacings) | — | mpmath and Balanis (8-71) | 10⁻⁸ Ω |
| Linear and planar arrays of isotropic sources: D | — | Closed form Σ wₘwₙ* sinc(k rₘₙ) | 10⁻¹⁰ rel. |
| Uniform arrays: HPBW, FNBW, SLL | e.g. N = 10: 10.2092°, −12.966 dB | Brute force; −13.26 dB limit | 10⁻⁹ rad, 10⁻⁶ dB |
| Power balance, dipole sets (incl. non-parallel) | P_rad from the pattern | ½ Re(IᴴZI) from induced EMF | 10⁻¹¹ rel. |
| Reciprocity of skewed dipoles | Z₁₂ | Z₂₁ | 10⁻¹⁵ rel. |

**Phase 0** (numerical foundations):

| What | Against | Maximum error |
|---|---|---|
| Complex J₀, J₁, Y₀, Y₁ (1088 points, \|z\| from 10⁻⁶ to 300) | mpmath, 50 digits | 2.5·10⁻¹⁴ |
| Scaled I₀, I₁ (146 points, up to \|z\| = 10⁵) | mpmath, 50 digits | 4.9·10⁻¹⁵ |
| Si, Ci, Cin (60 points, x from 10⁻⁸ to 10⁶) | mpmath, 50 digits | 2.5·10⁻¹⁵ |
| Bessel, Si/Ci, Gauss nodes and weights | Abramowitz & Stegun tables (5.1, 9.1, 9.5, 9.8, 25.4) | ≤ 10⁻¹⁴ relative |
| Wronskian J₁Y₀ − J₀Y₁ = 2/(πz) | Exact identity over the whole complex plane | ≤ 10⁻¹³ |
| Half-wave dipole R_r = η/(4π)·Cin(2π) | Balanis: 73.08 Ω | < 0.01 Ω |

Later phases will add comparisons with NEC-2. There is no access to a lab, so the program is **verified numerically** (theory, NEC-2, literature and invariants such as reciprocity and power conservation), but not validated against measurements of its own.

## Documentation

- **[`PLAN.md`](PLAN.md):** the design document. It covers the choice of Rust, the fidelity levels, the physical formulation (thin-wire MoM, ground, fields), the parameter and antenna catalogues, the architecture, the phases with their acceptance criteria, the validation strategy, performance targets, risks and references.
- **Code documentation:** each module explains in its header the numerical method it uses and where the formulas come from (for example, the region-based method selection for the Bessel functions). Build it and open it in the browser with:

  ```bash
  cargo doc --workspace --no-deps --open
  ```

- **`docs/`** *(coming soon)*: longer theoretical derivations that don't fit in code comments.

### Core references

- C. A. Balanis, *Antenna Theory: Analysis and Design*.
- W. L. Stutzman and G. A. Thiele, *Antenna Theory and Design*.
- R. F. Harrington, *Field Computation by Moment Methods*.
- G. J. Burke and A. J. Poggio, *Numerical Electromagnetics Code (NEC)*.
- M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*.

The full list is in `PLAN.md`, §12.

## Roadmap

| Phase | Content | Status |
|---|---|---|
| 0 | Foundations: workspace, `em-core`, window on the GPU | ✅ Done |
| 1 | Analytical theory: dipoles, arrays, directivity, mutual impedance, CLI | ✅ Done |
| 2 | Minimal viewer: 3D pattern, polar plots, live sliders | ✅ Done (interface polish pending, in Phase 6) |
| 3 | Straight-wire MoM, compared with NEC-2 | ⏳ Next |
| 4 | Multiple wires: **first Yagi**, junctions, ground, loads, `.nec` files | |
| 5 | Full parameter catalogue, array synthesis, Touchstone | |
| 6 | Full interface: editor, Smith chart, dimensioned drawings, projects | |
| 7 | Advanced 3D GPU viewer: near field and time-domain animation | |
| 8 | Optimization, matching networks, tolerances, real ground | |
| 9–12 | Remaining wire antennas, surface MoM, GPU FDTD, high frequency | |
| 13 | Nerdy extras: characteristic modes, MIMO, beamforming, satellites… | |

## License

AntennaSim is free software, dual-licensed under either of

- the MIT License ([`LICENSE-MIT`](LICENSE-MIT)), or
- the Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE)),

at your option. This is the same licensing used by Rust itself and most of its ecosystem.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this project by you, as defined in the Apache-2.0 license, shall be dual-licensed as above, without any additional terms or conditions.
