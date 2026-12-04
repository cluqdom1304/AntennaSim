//! The viewer window: parameter sliders and results on the left, the 3D view in the
//! centre and the E- and H-plane polar plots at the bottom.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{self, Align2, Color32, FontId, Pos2, RichText, Sense, Vec2};
use em_core::Vec3;

use crate::gpu::AdapterSummary;
use crate::mesh::{self, Mesh, colormap};
use crate::model::{
    Axis, Element, GridPlane, GridQuality, LENGTH_RANGE, MAX_ELEMENTS, Params, PatternGrid,
    PlaneStats, SPACING_RANGE, ViewSummary, fmt3,
};
use crate::polar::PolarPlot;
use crate::render::{SceneCallback, SceneRenderer, Uniforms, VersionedMesh};
use crate::worker::{Output, Workers};

const E_COLOR: Color32 = Color32::from_rgb(90, 170, 255);
const H_COLOR: Color32 = Color32::from_rgb(255, 140, 70);

/// What `--smoke` reports back to `main`.
#[derive(Debug, Clone, Default)]
pub struct SmokeReport {
    pub adapter: Option<AdapterSummary>,
    /// Vertices of the pattern mesh that was drawn.
    pub pattern_vertices: usize,
    /// Directivity shown in the panel at the end, dBi.
    pub directivity_dbi: Option<f64>,
    /// Simulated slider drag, if it completed.
    pub sweep: Option<SweepStats>,
}

/// Measurements of the simulated slider drag of `--smoke`.
#[derive(Debug, Clone, Copy)]
pub struct SweepStats {
    /// Frames during which the slider moved (one new value per frame).
    pub frames: u32,
    pub mean_frame_ms: f64,
    pub max_frame_ms: f64,
    /// New 3D patterns that arrived and were drawn during the drag.
    pub pattern_updates: u64,
}

/// Frames of the simulated drag of β1 in `--smoke` (from −180° in 3° steps).
pub const SWEEP_FRAMES: u32 = 120;

#[derive(Debug, Clone, Copy)]
enum SmokePhase {
    /// Waiting for the first pattern and summary.
    Warmup,
    /// Moving β1 one step per frame, like a slider being dragged.
    Sweep {
        k: u32,
        last: Instant,
        sum_ms: f64,
        max_ms: f64,
        first_grid: u64,
    },
    /// Waiting for the results of the final position.
    Settle,
}

/// Smoke-test configuration.
#[derive(Debug, Clone)]
pub struct Smoke {
    pub report: Arc<Mutex<SmokeReport>>,
    /// Minimum number of frames to draw.
    pub min_frames: u32,
    /// Give up after this many frames.
    pub max_frames: u32,
}

/// Orbit camera around the origin, +Z up.
#[derive(Debug, Clone, Copy)]
struct Camera {
    /// Azimuth of the eye, rad.
    yaw: f32,
    /// Elevation of the eye, rad.
    pitch: f32,
    /// Distance relative to the scene radius.
    zoom: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 35f32.to_radians(),
            pitch: 25f32.to_radians(),
            zoom: 1.0,
        }
    }
}

impl Camera {
    fn eye(&self, scene_radius: f32) -> glam::Vec3 {
        let d = self.zoom * 3.4 * scene_radius;
        glam::Vec3::new(
            d * self.pitch.cos() * self.yaw.cos(),
            d * self.pitch.cos() * self.yaw.sin(),
            d * self.pitch.sin(),
        )
    }

    fn view_proj(&self, scene_radius: f32, aspect: f32) -> glam::Mat4 {
        let eye = self.eye(scene_radius);
        let d = eye.length();
        let view = glam::camera::rh::view::look_at_mat4(eye, glam::Vec3::ZERO, glam::Vec3::Z);
        let proj = glam::camera::rh::proj::directx::perspective(
            30f32.to_radians(),
            aspect,
            0.02 * d,
            4.0 * d,
        );
        proj * view
    }
}

pub struct ViewerApp {
    params: Params,
    /// Last pattern request (parameters and grid quality).
    submitted_pattern: Option<(Params, GridQuality)>,
    submitted_summary: Option<Params>,
    workers: Workers,

    grid: Option<(Params, GridQuality, PatternGrid)>,
    grid_time: Duration,
    summary: Option<(Params, Option<Box<ViewSummary>>)>,
    summary_time: Duration,

    range_db: f32,
    opacity: f32,
    show_axes: bool,
    show_pattern: bool,
    camera: Camera,

    version: u64,
    grid_version: u64,
    pattern_mesh: Option<VersionedMesh>,
    pattern_key: Option<(u64, u32, u32)>,
    solid_mesh: VersionedMesh,
    solid_key: Option<(Params, bool, u32)>,

    adapter: Option<AdapterSummary>,
    smoke: Option<Smoke>,
    smoke_phase: SmokePhase,
    frames: u32,
}

impl std::fmt::Debug for ViewerApp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ViewerApp")
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

impl ViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>, params: Params, smoke: Option<Smoke>) -> Self {
        let adapter = cc.wgpu_render_state.as_ref().map(|rs| {
            SceneRenderer::install(rs);
            AdapterSummary::from_info(&rs.adapter.get_info())
        });
        if let Some(a) = &adapter {
            log::info!("chosen adapter: {}", a.line());
        }
        if let Some(s) = &smoke {
            s.report.lock().expect("poisoned mutex").adapter = adapter.clone();
        }
        let ctx = cc.egui_ctx.clone();
        Self {
            params,
            submitted_pattern: None,
            submitted_summary: None,
            workers: Workers::spawn(move || ctx.request_repaint()),
            grid: None,
            grid_time: Duration::ZERO,
            summary: None,
            summary_time: Duration::ZERO,
            range_db: 30.0,
            opacity: 0.75,
            show_axes: true,
            show_pattern: true,
            camera: Camera::default(),
            version: 0,
            grid_version: 0,
            pattern_mesh: None,
            pattern_key: None,
            solid_mesh: VersionedMesh {
                version: 0,
                mesh: Arc::new(Mesh::default()),
            },
            solid_key: None,
            adapter,
            smoke,
            smoke_phase: SmokePhase::Warmup,
            frames: 0,
        }
    }

    fn next_version(&mut self) -> u64 {
        self.version += 1;
        self.version
    }

    /// Radius of the 3D scene (and of the 0 dB pattern surface), λ.
    fn scene_radius(&self) -> f32 {
        let r = (1.25 * self.params.extent()).max(1.0);
        // Quantized so that small changes do not rebuild the pattern mesh.
        ((r * 8.0).ceil() / 8.0) as f32
    }

    fn receive(&mut self) {
        for out in self.workers.poll() {
            match out {
                Output::Pattern {
                    params,
                    quality,
                    grid,
                    elapsed,
                } => {
                    self.grid = Some((params, quality, grid));
                    self.grid_time = elapsed;
                    self.grid_version += 1;
                }
                Output::Summary {
                    params,
                    summary,
                    elapsed,
                } => {
                    self.summary = Some((params, summary));
                    self.summary_time = elapsed;
                }
            }
        }
    }

    fn summary_is_current(&self) -> bool {
        matches!(&self.summary, Some((p, _)) if *p == self.params)
    }

    fn update_meshes(&mut self) {
        let radius = self.scene_radius();
        let key = (self.params, self.show_axes, radius.to_bits());
        if self.solid_key != Some(key) {
            let mut m = mesh::antenna_mesh(&self.params, f64::from(radius));
            if self.show_axes {
                let axes = mesh::axes_mesh(1.15 * f64::from(radius), 0.0035 * f64::from(radius));
                let base = m.vertices.len() as u32;
                m.vertices.extend(axes.vertices);
                m.indices.extend(axes.indices.into_iter().map(|i| i + base));
            }
            self.solid_mesh = VersionedMesh {
                version: self.next_version(),
                mesh: Arc::new(m),
            };
            self.solid_key = Some(key);
        }
        if let Some((_, _, grid)) = &self.grid {
            let key = (self.grid_version, self.range_db.to_bits(), radius.to_bits());
            if self.pattern_key != Some(key) {
                let m = mesh::pattern_mesh(grid, self.range_db, radius);
                self.pattern_mesh = Some(VersionedMesh {
                    version: self.next_version(),
                    mesh: Arc::new(m),
                });
                self.pattern_key = Some(key);
            }
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let p = &mut self.params;
        ui.heading("Antenna");
        egui::ComboBox::from_label("Element")
            .selected_text(p.element.label())
            .show_ui(ui, |ui| {
                for e in Element::ALL {
                    ui.selectable_value(&mut p.element, e, e.label());
                }
            });
        ui.add_enabled_ui(p.element.has_length(), |ui| {
            ui.add(
                egui::Slider::new(&mut p.length, LENGTH_RANGE.0..=LENGTH_RANGE.1)
                    .text("length (λ)")
                    .step_by(0.005),
            );
            ui.horizontal(|ui| {
                ui.label("Element axis");
                for a in Axis::ALL {
                    ui.radio_value(&mut p.axis, a, a.letter());
                }
            });
        });

        ui.separator();
        ui.heading("Array");
        let (a1, a2) = p.plane.axes();
        egui::ComboBox::from_label("Grid plane")
            .selected_text(p.plane.cli_name())
            .show_ui(ui, |ui| {
                for g in GridPlane::ALL {
                    let (x, y) = g.axes();
                    ui.selectable_value(
                        &mut p.plane,
                        g,
                        format!(
                            "{} (n1 along {}, n2 along {})",
                            g.cli_name(),
                            x.letter(),
                            y.letter()
                        ),
                    );
                }
            });
        ui.add(
            egui::Slider::new(&mut p.n1, 1..=MAX_ELEMENTS)
                .text(format!("n1 (along {})", a1.letter())),
        );
        ui.add(
            egui::Slider::new(&mut p.n2, 1..=MAX_ELEMENTS)
                .text(format!("n2 (along {})", a2.letter())),
        );
        ui.add_enabled(
            p.n1 > 1,
            egui::Slider::new(&mut p.d1, SPACING_RANGE.0..=SPACING_RANGE.1)
                .text("d1 (λ)")
                .step_by(0.005),
        );
        ui.add_enabled(
            p.n2 > 1,
            egui::Slider::new(&mut p.d2, SPACING_RANGE.0..=SPACING_RANGE.1)
                .text("d2 (λ)")
                .step_by(0.005),
        );
        ui.label("Amplitude: uniform");
        ui.add_enabled(
            p.n1 > 1,
            egui::Slider::new(&mut p.beta1, -180.0..=180.0)
                .text("β1 (°)")
                .step_by(1.0),
        );
        ui.add_enabled(
            p.n2 > 1,
            egui::Slider::new(&mut p.beta2, -180.0..=180.0)
                .text("β2 (°)")
                .step_by(1.0),
        );
        ui.horizontal(|ui| {
            if ui
                .button("Broadside")
                .on_hover_text("β1 = β2 = 0")
                .clicked()
            {
                p.beta1 = 0.0;
                p.beta2 = 0.0;
            }
            if ui
                .add_enabled(p.n1 > 1, egui::Button::new("Endfire +n1"))
                .on_hover_text("β1 = −k·d1: beam along +axis 1 (β2 = 0)")
                .clicked()
            {
                p.beta1 = wrap_deg(-360.0 * p.d1);
                p.beta2 = 0.0;
            }
            if ui.button("Defaults").clicked() {
                *p = Params::default();
            }
        });
        // Keep slider values on round decimals so the CLI command reads cleanly (the
        // values written to the command still round-trip exactly).
        p.length = round_to(p.length, 1e-3);
        p.d1 = round_to(p.d1, 1e-3);
        p.d2 = round_to(p.d2, 1e-3);
        p.beta1 = round_to(p.beta1, 1e-2);
        p.beta2 = round_to(p.beta2, 1e-2);

        ui.separator();
        ui.heading("View");
        ui.add(
            egui::Slider::new(&mut self.range_db, 10.0..=60.0)
                .text("dynamic range (dB)")
                .step_by(5.0),
        );
        ui.add(egui::Slider::new(&mut self.opacity, 0.2..=1.0).text("pattern opacity"));
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_pattern, "pattern");
            ui.checkbox(&mut self.show_axes, "axes");
            if ui.button("Reset camera").clicked() {
                self.camera = Camera::default();
            }
        });
    }

    fn results(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        ui.horizontal(|ui| {
            ui.heading("Results");
            if !self.summary_is_current() {
                ui.spinner();
            }
        });
        let current = self.summary_is_current();
        let Some((_, summary)) = &self.summary else {
            ui.label("computing…");
            return;
        };
        let Some(s) = summary else {
            ui.colored_label(Color32::RED, "the array radiates no power");
            return;
        };
        let weak = |t: String| {
            if current {
                RichText::new(t)
            } else {
                RichText::new(t).weak()
            }
        };
        egui::Grid::new("results")
            .num_columns(2)
            .striped(true)
            .show(ui, |ui| {
                ui.label("Directivity");
                ui.label(weak(format!("{:.4} dBi", s.directivity_dbi)).strong());
                ui.end_row();
                ui.label("");
                ui.label(weak(format!("{} (linear)", sig8(s.directivity))));
                ui.end_row();
                ui.label("Maximum at");
                ui.label(weak(format!(
                    "θ = {:.3}°, φ = {:.3}°",
                    s.theta_deg, s.phi_deg
                )));
                ui.end_row();
                plane_rows(ui, "E-plane", E_COLOR, s.e, &weak);
                plane_rows(ui, "H-plane", H_COLOR, s.h, &weak);
                ui.label("Radiated power");
                ui.label(weak(format!("{} W", sig8(s.radiated_power))))
                    .on_hover_text("for a 1 A reference current per element times its weight");
                ui.end_row();
            });
        ui.label(
            RichText::new(format!(
                "3D grid{} {:.0} ms · summary {:.0} ms",
                match &self.grid {
                    Some((_, GridQuality::Preview, _)) => " (preview)",
                    _ => "",
                },
                self.grid_time.as_secs_f64() * 1e3,
                self.summary_time.as_secs_f64() * 1e3
            ))
            .small()
            .weak(),
        );
        for w in self.params.warnings() {
            ui.colored_label(Color32::from_rgb(230, 170, 40), format!("⚠ {w}"));
        }

        ui.separator();
        ui.label("Same model in the CLI:");
        let cmd = self.params.cli_command();
        ui.add(egui::Label::new(RichText::new(&cmd).monospace().small()).wrap());
        if ui.button("Copy command").clicked() {
            ui.ctx().copy_text(format!(
                "cargo run --release -p app-cli -- {}",
                &cmd["antennasim ".len()..]
            ));
        }
    }

    fn view_3d(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        if response.dragged() {
            let d = response.drag_delta();
            self.camera.yaw -= d.x * 0.008;
            self.camera.pitch = (self.camera.pitch + d.y * 0.008).clamp(-1.55, 1.55);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                self.camera.zoom = (self.camera.zoom * (-scroll * 0.002).exp()).clamp(0.15, 6.0);
            }
        }
        if response.double_clicked() {
            self.camera = Camera::default();
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::from_rgb(18, 20, 26));
        if self.adapter.is_none() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "wgpu is not available: no 3D view",
                FontId::proportional(16.0),
                Color32::RED,
            );
            return;
        }

        let radius = self.scene_radius();
        let aspect = rect.width() / rect.height().max(1.0);
        let vp = self.camera.view_proj(radius, aspect);
        let eye = self.camera.eye(radius).normalize();
        let light = (eye + glam::Vec3::new(0.0, 0.0, 0.6)).normalize();
        let uniforms = Uniforms {
            view_proj: vp.to_cols_array_2d(),
            light_dir: [light.x, light.y, light.z, 0.0],
            params: [self.opacity, 0.0, 0.0, 0.0],
        };
        let pattern = if self.show_pattern {
            self.pattern_mesh.clone()
        } else {
            None
        };
        if let Some(s) = &self.smoke
            && let Some(m) = &pattern
        {
            s.report.lock().expect("poisoned mutex").pattern_vertices = m.mesh.vertices.len();
        }
        painter.add(
            SceneCallback {
                uniforms,
                solid: self.solid_mesh.clone(),
                pattern,
            }
            .paint_callback(rect),
        );

        // Axis labels, projected to the screen.
        if self.show_axes {
            for (name, dir, color) in [
                ("x", Vec3::X, Color32::from_rgb(230, 90, 90)),
                ("y", Vec3::Y, Color32::from_rgb(100, 210, 100)),
                ("z", Vec3::Z, Color32::from_rgb(110, 150, 245)),
            ] {
                let tip = dir * (1.22 * f64::from(radius));
                let clip = vp * glam::Vec4::new(tip.x as f32, tip.y as f32, tip.z as f32, 1.0);
                if clip.w > 0.0 {
                    let ndc = clip.truncate() / clip.w;
                    let pos = Pos2::new(
                        rect.left() + (ndc.x + 1.0) * 0.5 * rect.width(),
                        rect.top() + (1.0 - ndc.y) * 0.5 * rect.height(),
                    );
                    painter.text(
                        pos,
                        Align2::CENTER_CENTER,
                        name,
                        FontId::proportional(15.0),
                        color,
                    );
                }
            }
        }

        self.legend(&painter, rect);
        painter.text(
            rect.left_bottom() + Vec2::new(8.0, -6.0),
            Align2::LEFT_BOTTOM,
            format!("drag: rotate · wheel: zoom · double-click: reset    scene radius {radius} λ"),
            FontId::proportional(11.0),
            Color32::from_gray(140),
        );
    }

    /// Colour bar of the 3D pattern, in dB relative to the maximum (and in dBi when the
    /// summary matches the current parameters).
    fn legend(&self, painter: &egui::Painter, rect: egui::Rect) {
        let h = (rect.height() * 0.45).min(260.0);
        let bar = egui::Rect::from_min_size(
            Pos2::new(rect.right() - 70.0, rect.top() + 34.0),
            Vec2::new(14.0, h),
        );
        let n = 48;
        for k in 0..n {
            let t0 = k as f32 / n as f32;
            let [r, g, b] = colormap(1.0 - t0);
            let y = bar.top() + t0 * h;
            painter.rect_filled(
                egui::Rect::from_min_max(
                    Pos2::new(bar.left(), y),
                    Pos2::new(bar.right(), y + h / n as f32 + 0.5),
                ),
                0.0,
                Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8),
            );
        }
        let dmax = match &self.summary {
            Some((p, Some(s))) if *p == self.params => Some(s.directivity_dbi),
            _ => None,
        };
        painter.text(
            Pos2::new(bar.center().x, bar.top() - 8.0),
            Align2::CENTER_BOTTOM,
            "dB",
            FontId::proportional(11.0),
            Color32::from_gray(190),
        );
        let mut level = 0.0;
        while level <= self.range_db + 1e-3 {
            let y = bar.top() + level / self.range_db * h;
            let label = match dmax {
                Some(d) => format!("{:.0}  ({:.1})", -level, d - f64::from(level)),
                None => format!("{:.0}", -level),
            };
            painter.text(
                Pos2::new(bar.right() + 4.0, y),
                Align2::LEFT_CENTER,
                label,
                FontId::proportional(10.0),
                Color32::from_gray(190),
            );
            level += 10.0;
        }
        if dmax.is_some() {
            painter.text(
                Pos2::new(bar.center().x, bar.bottom() + 6.0),
                Align2::CENTER_TOP,
                "(dBi)",
                FontId::proportional(10.0),
                Color32::from_gray(150),
            );
        }
    }

    fn polar_plots(&self, ui: &mut egui::Ui) {
        let Some((p, Some(s))) = &self.summary else {
            ui.centered_and_justified(|ui| ui.label("computing…"));
            return;
        };
        let stale = *p != self.params;
        let size = (ui.available_height() - 4.0)
            .min(0.5 * ui.available_width() - 8.0)
            .max(120.0);
        let plots = [
            ("E-plane", &s.e_polar, s.e, E_COLOR),
            ("H-plane", &s.h_polar, s.h, H_COLOR),
        ];
        ui.columns(2, |cols| {
            for (ui, (title, cut, stats, color)) in cols.iter_mut().zip(plots) {
                ui.vertical_centered(|ui| {
                    PolarPlot {
                        title,
                        cut,
                        stats,
                        max_dbi: s.directivity_dbi,
                        range_db: self.range_db,
                        color,
                        stale,
                    }
                    .show(ui, size);
                });
            }
        });
    }

    /// Sends new requests to the workers. While a slider is held (or during the simulated
    /// drag of `--smoke`), changed parameters get a preview-quality 3D grid; on release the
    /// same parameters are requested again at full quality.
    fn submit(&mut self, ctx: &egui::Context) {
        let dragging = ctx.input(|i| i.pointer.any_down())
            || matches!(self.smoke_phase, SmokePhase::Sweep { .. });
        match self.submitted_pattern {
            Some((p, q)) if p == self.params => {
                if q == GridQuality::Preview && !dragging {
                    self.workers.submit_pattern(self.params, GridQuality::Full);
                    self.submitted_pattern = Some((self.params, GridQuality::Full));
                }
            }
            _ => {
                let q = if dragging {
                    GridQuality::Preview
                } else {
                    GridQuality::Full
                };
                self.workers.submit_pattern(self.params, q);
                self.submitted_pattern = Some((self.params, q));
            }
        }
        if self.submitted_summary != Some(self.params) {
            self.workers.submit_summary(self.params);
            self.submitted_summary = Some(self.params);
        }
    }

    /// `--smoke`: wait for the first results, drag β1 for [`SWEEP_FRAMES`] frames while
    /// measuring frame times and pattern updates, then wait for the final results and close.
    fn smoke_step(&mut self, ctx: &egui::Context) {
        let Some(s) = &self.smoke else { return };
        let done = self.summary_is_current()
            && matches!(&self.grid, Some((p, GridQuality::Full, _)) if *p == self.params)
            && self.pattern_mesh.is_some();
        let mut close = self.frames >= s.max_frames;
        match &mut self.smoke_phase {
            SmokePhase::Warmup => {
                if done && self.frames >= s.min_frames {
                    self.smoke_phase = SmokePhase::Sweep {
                        k: 0,
                        last: Instant::now(),
                        sum_ms: 0.0,
                        max_ms: 0.0,
                        first_grid: self.grid_version,
                    };
                }
            }
            SmokePhase::Sweep {
                k,
                last,
                sum_ms,
                max_ms,
                first_grid,
            } => {
                let now = Instant::now();
                let dt = now.duration_since(*last).as_secs_f64() * 1e3;
                *last = now;
                if *k > 0 {
                    *sum_ms += dt;
                    *max_ms = max_ms.max(dt);
                }
                if *k == SWEEP_FRAMES {
                    s.report.lock().expect("poisoned mutex").sweep = Some(SweepStats {
                        frames: SWEEP_FRAMES,
                        mean_frame_ms: *sum_ms / f64::from(SWEEP_FRAMES),
                        max_frame_ms: *max_ms,
                        pattern_updates: self.grid_version - *first_grid,
                    });
                    self.smoke_phase = SmokePhase::Settle;
                } else {
                    // Next slider position, submitted on the next frame.
                    self.params.beta1 = -180.0 + 3.0 * f64::from(*k);
                    *k += 1;
                }
            }
            SmokePhase::Settle => {
                if done {
                    if let Some((_, Some(sum))) = &self.summary {
                        s.report.lock().expect("poisoned mutex").directivity_dbi =
                            Some(sum.directivity_dbi);
                    }
                    close = true;
                }
            }
        }
        if close {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        } else {
            ctx.request_repaint();
        }
    }
}

impl eframe::App for ViewerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.receive();

        egui::Panel::left("controls")
            .resizable(true)
            .default_size(330.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.controls(ui);
                    self.results(ui);
                    if let Some(a) = &self.adapter {
                        ui.separator();
                        ui.label(
                            RichText::new(format!("GPU: {} ({})", a.name, a.backend))
                                .small()
                                .weak(),
                        );
                    }
                });
            });

        let ctx = ui.ctx().clone();
        self.submit(&ctx);
        self.update_meshes();

        egui::Panel::bottom("polar")
            .resizable(true)
            .default_size(300.0)
            .show(ui, |ui| self.polar_plots(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.view_3d(ui));

        self.frames += 1;
        self.smoke_step(&ctx);
    }
}

fn plane_rows(
    ui: &mut egui::Ui,
    name: &str,
    color: Color32,
    s: PlaneStats,
    weak: &dyn Fn(String) -> RichText,
) {
    ui.label(RichText::new(name).color(color));
    if s.flat {
        ui.label(weak("omnidirectional".into()));
        ui.end_row();
        return;
    }
    ui.label(weak(format!("HPBW {}°", fmt3(s.hpbw_deg))));
    ui.end_row();
    ui.label("");
    ui.label(weak(format!("FNBW {}°", fmt3(s.fnbw_deg))));
    ui.end_row();
    ui.label("");
    ui.label(weak(match s.sll_db {
        Some(_) => format!("SLL {} dB", fmt3(s.sll_db)),
        None => "SLL — (no side lobes)".into(),
    }));
    ui.end_row();
}

fn wrap_deg(d: f64) -> f64 {
    (d + 180.0).rem_euclid(360.0) - 180.0
}

fn round_to(v: f64, q: f64) -> f64 {
    // Division by the reciprocal keeps decimal steps exact (0.47, not 0.47000000000000003).
    let inv = (1.0 / q).round();
    (v * inv).round() / inv
}

/// Eight significant digits, like the CLI.
fn sig8(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let mag = x.abs().log10().floor() as i32;
    if !(-4..6).contains(&mag) {
        return format!("{x:.7e}");
    }
    let decimals = (7 - mag).max(0) as usize;
    let s = format!("{x:.decimals$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}
