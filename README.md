# AntennaSim

An electromagnetic antenna simulator written from scratch in Rust: in-house solvers, GPU-accelerated 2D/3D graphics and, above all, **results checked against theory and reference software**.

This is a personal project, built for fun and out of a genuine love for antennas and electromagnetics (yes, I'm a bit of a nerd). There's no rush and no commercial intent: the idea is to enjoy building it properly, understand every equation behind it, and end up with a tool for playing around with dipoles, arrays and Yagis while watching how they radiate. It is free software, and contributions are welcome.

> **Current status (December 2026): Phase 0 complete.** The numerical foundations are in place and a window starts up on the GPU, but **it does not simulate antennas yet**. Next up are the analytical formulas for dipoles and arrays (Phase 1) and a first viewer (Phase 2). The full plan is in [`PLAN.md`](PLAN.md).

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

**`app-gui`**: a minimal `eframe` + `wgpu` window that automatically picks the dedicated GPU and shows which adapter it is using.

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

```bash
# Open the AntennaSim window
cargo run --release -p app-gui

# Quick check: draws a few frames, prints the GPU in use and exits.
# Exits with code 0 only if a dedicated GPU is being used.
cargo run --release -p app-gui -- --smoke
```

To force a specific backend, use the `wgpu` environment variables, e.g. `WGPU_BACKEND=dx12` or `WGPU_BACKEND=vulkan`.

The detected adapters are logged to the console by default (`RUST_LOG=app_gui=info`).

### Run the tests

```bash
cargo test --workspace
```

And to see the errors against the reference values:

```bash
cargo test -p em-core --test special_reference -- --nocapture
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
│  └─ app-gui/             # graphical interface (eframe + wgpu)
├─ validation/
│  └─ reference/           # reference data and the scripts that generate it
└─ scripts/
   └─ check.ps1            # full check: format, clippy, tests and window
```

The crates for the other engines (`em-geometry`, `em-analytic`, `em-mom-wire`, `em-post`, `app-cli`…) will be created in the phase that needs them; the planned architecture is in `PLAN.md`, §7.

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

The special-function reference values are computed with mpmath at 50 digits and stored in `validation/reference/special_functions.csv`, which the tests embed at compile time:

```bash
python validation/reference/gen_special_functions.py
```

### Main dependencies

| Crate | Purpose |
|---|---|
| `num-complex` 0.4 | Complex arithmetic |
| `eframe` / `egui` / `egui-wgpu` 0.38 (`wgpu` 30) | Window, interface and GPU |
| `approx` 0.7 | Comparisons in tests |

`faer` (linear algebra), `rayon` (parallelism), `egui_plot`, `serde` + `toml`, `clap` and `criterion` will be added as the phases need them.

### Contributing

Issues and pull requests are welcome. Before opening a pull request, run the checks above and add a test that compares any new result against a reference. Documentation is written in English.

## Validation

Phase 0 results, checked automatically on every `cargo test`:

| What | Against | Maximum error |
|---|---|---|
| Complex J₀, J₁, Y₀, Y₁ (1088 points, \|z\| from 10⁻⁶ to 300) | mpmath, 50 digits | 2.5·10⁻¹⁴ |
| Scaled I₀, I₁ (146 points, up to \|z\| = 10⁵) | mpmath, 50 digits | 4.9·10⁻¹⁵ |
| Si, Ci, Cin (60 points, x from 10⁻⁸ to 10⁶) | mpmath, 50 digits | 2.5·10⁻¹⁵ |
| Bessel, Si/Ci, Gauss nodes and weights | Abramowitz & Stegun tables (5.1, 9.1, 9.5, 9.8, 25.4) | ≤ 10⁻¹⁴ relative |
| Wronskian J₁Y₀ − J₀Y₁ = 2/(πz) | Exact identity over the whole complex plane | ≤ 10⁻¹³ |
| Half-wave dipole R_r = η/(4π)·Cin(2π) | Balanis: 73.08 Ω | < 0.01 Ω |

Later phases will add comparisons with the analytical cases in `PLAN.md` §9.1 and with NEC-2. There is no access to a lab, so the program is **verified numerically** (theory, NEC-2, literature and invariants such as reciprocity and power conservation), but not validated against measurements of its own.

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
| 1 | Analytical theory: dipoles, arrays, directivity, mutual impedance, CLI | ⏳ Next |
| 2 | Minimal viewer: 3D pattern, polar plots, live sliders | |
| 3 | Straight-wire MoM, compared with NEC-2 | |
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
