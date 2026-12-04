//! # app-gui
//!
//! The AntennaSim viewer (Phase 2): a 3D view of the antenna and its radiation pattern,
//! E- and H-plane polar plots, live sliders and a panel with directivity, beamwidths and
//! side-lobe levels.
//!
//! - [`model`]: parameters → radiator, the equivalent CLI command and the computed results.
//!   No interface types: it is what the parity test against the CLI uses.
//! - [`worker`]: background threads ("latest wins") so the interface never waits.
//! - [`mesh`]: CPU-built triangle meshes; [`render`]: the wgpu pipelines that draw them.
//! - [`polar`]: polar plots drawn with egui's painter.
//! - [`app`]: the window; [`gpu`]: adapter selection (dedicated GPU first).
//!
//! The viewer only talks to [`em_post::Radiator`] and [`em_post::PatternSummary`], so the
//! MoM engine of later phases plugs in through the same interface.

pub mod app;
pub mod gpu;
pub mod mesh;
pub mod model;
pub mod polar;
pub mod render;
pub mod worker;
