//! Graphics adapter selection and reporting.
//!
//! The dedicated GPU is forced when present (on Optimus laptops, the NVIDIA one).

use egui_wgpu::wgpu;

/// Printable summary of the chosen adapter.
#[derive(Debug, Clone)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: wgpu::DeviceType,
    pub vendor: u32,
    pub driver: String,
}

impl AdapterSummary {
    pub fn from_info(info: &wgpu::AdapterInfo) -> Self {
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

    pub fn vendor_name(&self) -> &'static str {
        match self.vendor {
            0x10DE => "NVIDIA",
            0x8086 => "Intel",
            0x1002 => "AMD",
            0x1414 => "Microsoft (software)",
            _ => "unknown",
        }
    }

    pub fn line(&self) -> String {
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

/// Picks the adapter: dedicated GPU > integrated > others; among equals, the first one
/// that can present to the window surface.
pub fn select_adapter(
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
            "available adapter: {}",
            AdapterSummary::from_info(&a.get_info()).line()
        );
    }
    adapters
        .iter()
        .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
        .min_by_key(|a| rank(a.get_info().device_type))
        .cloned()
        .ok_or_else(|| "no wgpu adapter can present to this window".to_owned())
}
