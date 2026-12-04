//! AntennaSim viewer.
//!
//! Usage:
//! - `app-gui`           opens the viewer with the default array.
//! - `app-gui [array] --n1 8 --beta1 -45 …` opens it with the model of an
//!   `antennasim array` command (the options the viewer has sliders for).
//! - `app-gui --smoke [options]` opens the viewer, waits until the pattern and summary have
//!   been computed and drawn, drags the β1 slider for 120 frames (one step per frame) while
//!   measuring frame times and pattern updates, waits for the final results and exits.
//!   Exit code 0 only if everything was drawn on a dedicated GPU.

use std::sync::{Arc, Mutex};

use app_gui::app::{Smoke, SmokeReport, ViewerApp};
use app_gui::model::Params;
use app_gui::{gpu, render};
use eframe::egui;
use egui_wgpu::wgpu;

fn main() -> std::process::ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("app_gui=info"))
        .init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let smoke_mode = args.iter().any(|a| a == "--smoke");
    let model_args: Vec<&String> = args.iter().filter(|a| *a != "--smoke").collect();
    let params = match Params::from_cli_args(&model_args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };

    let mut wgpu_options = egui_wgpu::WgpuConfiguration::default();
    if let egui_wgpu::WgpuSetup::CreateNew(create) = &mut wgpu_options.wgpu_setup {
        create.power_preference = wgpu::PowerPreference::HighPerformance;
        create.native_adapter_selector = Some(Arc::new(gpu::select_adapter));
    }

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        multisampling: render::MSAA_SAMPLES as u16,
        depth_buffer: render::DEPTH_BITS,
        viewport: egui::ViewportBuilder::default()
            .with_title("AntennaSim")
            .with_inner_size([1280.0, 800.0])
            .with_maximized(true),
        ..Default::default()
    };

    let report = Arc::new(Mutex::new(SmokeReport::default()));
    let smoke = smoke_mode.then(|| Smoke {
        report: Arc::clone(&report),
        min_frames: 10,
        max_frames: 3000,
    });
    let result = eframe::run_native(
        "AntennaSim",
        options,
        Box::new(move |cc| Ok(Box::new(ViewerApp::new(cc, params, smoke)))),
    );
    if let Err(e) = result {
        eprintln!("failed to start the window: {e}");
        return std::process::ExitCode::FAILURE;
    }

    if smoke_mode {
        let r = report.lock().expect("poisoned mutex").clone();
        let Some(a) = r.adapter else {
            println!("SMOKE FAILED: no wgpu render state was obtained");
            return std::process::ExitCode::FAILURE;
        };
        println!("ADAPTER: {}", a.line());
        match r.directivity_dbi {
            Some(d) if r.pattern_vertices > 0 => println!(
                "PATTERN: {} vertices drawn; directivity {d:.4} dBi",
                r.pattern_vertices
            ),
            _ => {
                println!("SMOKE FAILED: the default pattern was not computed and drawn");
                return std::process::ExitCode::FAILURE;
            }
        }
        match r.sweep {
            Some(sw) => println!(
                "DRAG: β1 moved on {} consecutive frames; frame time mean {:.1} ms, max {:.1} ms; {} new 3D patterns drawn during the drag",
                sw.frames, sw.mean_frame_ms, sw.max_frame_ms, sw.pattern_updates
            ),
            None => {
                println!("SMOKE FAILED: the simulated slider drag did not complete");
                return std::process::ExitCode::FAILURE;
            }
        }
        if a.device_type != wgpu::DeviceType::DiscreteGpu {
            println!("SMOKE FAILED: the adapter is not a dedicated GPU");
            return std::process::ExitCode::FAILURE;
        }
        println!("SMOKE OK: the viewer drew the array on a dedicated GPU");
    }
    std::process::ExitCode::SUCCESS
}
