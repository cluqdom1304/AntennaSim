//! AntennaSim — interfaz gráfica.
//!
//! Fase 0: ventana mínima `eframe` + `wgpu` que muestra qué adaptador gráfico se usa.
//! Se fuerza la GPU dedicada cuando existe (en portátiles con Optimus, la NVIDIA).
//!
//! Uso:
//! - `app-gui`           abre la ventana.
//! - `app-gui --smoke`   abre la ventana, dibuja unos fotogramas, imprime el adaptador y se cierra.
//!   Código de salida 0 solo si el adaptador es una GPU dedicada.

use std::sync::{Arc, Mutex};

use eframe::egui;
use egui_wgpu::wgpu;

/// Fotogramas que se dibujan en modo `--smoke` antes de cerrar.
const SMOKE_FRAMES: u32 = 10;

/// Datos del adaptador elegido, en forma imprimible.
#[derive(Debug, Clone)]
struct AdapterSummary {
    name: String,
    backend: String,
    device_type: wgpu::DeviceType,
    vendor: u32,
    driver: String,
}

impl AdapterSummary {
    fn from_info(info: &wgpu::AdapterInfo) -> Self {
        Self {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: info.device_type,
            vendor: info.vendor,
            driver: format!("{} {}", info.driver, info.driver_info)
                .trim()
                .to_owned(),
        }
    }

    fn vendor_name(&self) -> &'static str {
        match self.vendor {
            0x10DE => "NVIDIA",
            0x8086 => "Intel",
            0x1002 => "AMD",
            0x1414 => "Microsoft (software)",
            _ => "desconocido",
        }
    }

    fn line(&self) -> String {
        format!(
            "{} | {} | {:?} | vendor {:#06x} ({}) | driver {}",
            self.name,
            self.backend,
            self.device_type,
            self.vendor,
            self.vendor_name(),
            self.driver
        )
    }
}

/// Elige adaptador: GPU dedicada > integrada > resto; entre iguales, la primera que
/// pueda presentar en la superficie de la ventana.
fn select_adapter(
    adapters: &[wgpu::Adapter],
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter, String> {
    let rank = |t: wgpu::DeviceType| match t {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 4,
    };
    for a in adapters {
        log::info!(
            "adaptador disponible: {}",
            AdapterSummary::from_info(&a.get_info()).line()
        );
    }
    adapters
        .iter()
        .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
        .min_by_key(|a| rank(a.get_info().device_type))
        .cloned()
        .ok_or_else(|| "ningún adaptador wgpu puede presentar en esta ventana".to_owned())
}

struct App {
    adapter: Option<AdapterSummary>,
    smoke: bool,
    frames: u32,
}

impl App {
    fn new(
        cc: &eframe::CreationContext<'_>,
        smoke: bool,
        report: Arc<Mutex<Option<AdapterSummary>>>,
    ) -> Self {
        let adapter = cc
            .wgpu_render_state
            .as_ref()
            .map(|rs| AdapterSummary::from_info(&rs.adapter.get_info()));
        if let Some(a) = &adapter {
            log::info!("adaptador elegido: {}", a.line());
        }
        *report.lock().expect("mutex envenenado") = adapter.clone();
        Self {
            adapter,
            smoke,
            frames: 0,
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.heading("AntennaSim");
            ui.label("Fase 0 — ventana mínima eframe + wgpu");
            ui.separator();
            match &self.adapter {
                Some(a) => {
                    egui::Grid::new("adapter")
                        .num_columns(2)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label("Adaptador");
                            ui.strong(&a.name);
                            ui.end_row();
                            ui.label("Fabricante");
                            ui.label(a.vendor_name());
                            ui.end_row();
                            ui.label("Tipo");
                            ui.label(format!("{:?}", a.device_type));
                            ui.end_row();
                            ui.label("Backend");
                            ui.label(&a.backend);
                            ui.end_row();
                            ui.label("Driver");
                            ui.label(&a.driver);
                            ui.end_row();
                        });
                }
                None => {
                    ui.colored_label(egui::Color32::RED, "No se está usando wgpu");
                }
            }
        });

        self.frames += 1;
        if self.smoke {
            if self.frames >= SMOKE_FRAMES {
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                ui.ctx().request_repaint();
            }
        }
    }
}

fn main() -> std::process::ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("app_gui=info"))
        .init();
    let smoke = std::env::args().any(|a| a == "--smoke");

    let mut wgpu_options = egui_wgpu::WgpuConfiguration::default();
    if let egui_wgpu::WgpuSetup::CreateNew(create) = &mut wgpu_options.wgpu_setup {
        create.power_preference = wgpu::PowerPreference::HighPerformance;
        create.native_adapter_selector = Some(Arc::new(select_adapter));
    }

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        viewport: egui::ViewportBuilder::default()
            .with_title("AntennaSim")
            .with_inner_size([520.0, 260.0]),
        ..Default::default()
    };

    let report = Arc::new(Mutex::new(None));
    let report_app = Arc::clone(&report);
    let result = eframe::run_native(
        "AntennaSim",
        options,
        Box::new(move |cc| Ok(Box::new(App::new(cc, smoke, report_app)))),
    );
    if let Err(e) = result {
        eprintln!("error al arrancar la ventana: {e}");
        return std::process::ExitCode::FAILURE;
    }

    if smoke {
        let chosen = report.lock().expect("mutex envenenado").clone();
        match chosen {
            Some(a) => {
                println!("ADAPTADOR: {}", a.line());
                if a.device_type == wgpu::DeviceType::DiscreteGpu {
                    println!(
                        "SMOKE OK: la ventana se dibujó {SMOKE_FRAMES} fotogramas sobre GPU dedicada"
                    );
                    return std::process::ExitCode::SUCCESS;
                }
                println!("SMOKE FALLO: el adaptador no es una GPU dedicada");
            }
            None => println!("SMOKE FALLO: no se obtuvo estado wgpu"),
        }
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}
