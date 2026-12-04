//! wgpu renderer of the 3D view, drawn inside egui's render pass through an
//! `egui_wgpu` paint callback.
//!
//! Draw order, which gives the pattern a single-layer transparency over the antenna without
//! sorting triangles:
//!
//! 1. Opaque geometry (antenna and axes), writing depth.
//! 2. Pattern, depth only (no colour): keeps the depth of the nearest pattern surface.
//! 3. Pattern again, colour with alpha blending, only where its depth equals the stored
//!    one: each pixel gets exactly one pattern layer blended over whatever is behind it.
//!
//! When the pattern is fully opaque, step 3 simply overwrites the colour.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::egui;
use egui_wgpu::wgpu;
use egui_wgpu::wgpu::util::DeviceExt;

use crate::mesh::{Mesh, Vertex};

/// MSAA sample count requested from eframe (must match `NativeOptions::multisampling`).
pub const MSAA_SAMPLES: u32 = 4;
/// Depth buffer requested from eframe (must match `NativeOptions::depth_buffer`).
pub const DEPTH_BITS: u8 = 24;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24Plus;

const SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
    // x: pattern opacity; y: 1 if the framebuffer is sRGB (colours must be linearized).
    params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var o: VsOut;
    o.clip = u.view_proj * vec4<f32>(v.pos, 1.0);
    o.normal = v.normal;
    o.color = v.color;
    return o;
}

fn shade(n_in: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let l = normalize(u.light_dir.xyz);
    var d = 1.0;
    if (dot(n_in, n_in) > 1e-12) {
        d = abs(dot(normalize(n_in), l));
    }
    let lit = c * (0.38 + 0.62 * d);
    if (u.params.y > 0.5) {
        return pow(lit, vec3<f32>(2.2));
    }
    return lit;
}

@fragment
fn fs_opaque(i: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(shade(i.normal, i.color.rgb), 1.0);
}

@fragment
fn fs_blend(i: VsOut) -> @location(0) vec4<f32> {
    let a = u.params.x;
    // Premultiplied alpha, like the rest of egui.
    return vec4<f32>(shade(i.normal, i.color.rgb) * a, a);
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Uniforms {
    pub view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 4],
    pub params: [f32; 4],
}

/// A mesh with a version number: the GPU copy is replaced when the version changes.
#[derive(Debug, Clone)]
pub struct VersionedMesh {
    pub version: u64,
    pub mesh: Arc<Mesh>,
}

struct GpuMesh {
    version: u64,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
}

impl GpuMesh {
    fn upload(device: &wgpu::Device, m: &VersionedMesh, label: &str) -> Option<Self> {
        if m.mesh.indices.is_empty() {
            return None;
        }
        Some(Self {
            version: m.version,
            vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&m.mesh.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&m.mesh.indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            count: m.mesh.indices.len() as u32,
        })
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.count, 0, 0..1);
    }
}

/// GPU resources, stored in egui-wgpu's callback resources.
pub struct SceneRenderer {
    opaque: wgpu::RenderPipeline,
    depth_only: wgpu::RenderPipeline,
    blend: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    srgb_target: bool,
    solid: Option<GpuMesh>,
    pattern: Option<GpuMesh>,
}

impl std::fmt::Debug for SceneRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneRenderer").finish_non_exhaustive()
    }
}

impl SceneRenderer {
    /// Creates the pipelines and registers the renderer with egui-wgpu.
    pub fn install(rs: &egui_wgpu::RenderState) {
        let device = &rs.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene_uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene_bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = |label: &str,
                        fs: &str,
                        blend: Option<wgpu::BlendState>,
                        write_mask: wgpu::ColorWrites,
                        depth_write: bool,
                        compare: wgpu::CompareFunction| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3, 1 => Float32x3, 2 => Float32x4
                        ],
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(compare),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: MSAA_SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: rs.target_format,
                        blend,
                        write_mask,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let opaque = pipeline(
            "scene_opaque",
            "fs_opaque",
            None,
            wgpu::ColorWrites::ALL,
            true,
            wgpu::CompareFunction::Less,
        );
        let depth_only = pipeline(
            "scene_pattern_depth",
            "fs_opaque",
            None,
            wgpu::ColorWrites::empty(),
            true,
            wgpu::CompareFunction::Less,
        );
        let blend = pipeline(
            "scene_pattern_blend",
            "fs_blend",
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            wgpu::ColorWrites::ALL,
            false,
            wgpu::CompareFunction::LessEqual,
        );

        let renderer = Self {
            opaque,
            depth_only,
            blend,
            uniforms,
            bind_group,
            srgb_target: rs.target_format.is_srgb(),
            solid: None,
            pattern: None,
        };
        rs.renderer
            .write()
            .callback_resources
            .insert::<SceneRenderer>(renderer);
    }
}

/// What one frame of the 3D view draws.
#[derive(Debug)]
pub struct SceneCallback {
    pub uniforms: Uniforms,
    /// Antenna and axes.
    pub solid: VersionedMesh,
    pub pattern: Option<VersionedMesh>,
}

impl SceneCallback {
    pub fn paint_callback(self, rect: egui::Rect) -> egui::PaintCallback {
        egui_wgpu::Callback::new_paint_callback(rect, self)
    }
}

impl egui_wgpu::CallbackTrait for SceneCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(r) = resources.get_mut::<SceneRenderer>() else {
            return Vec::new();
        };
        let mut u = self.uniforms;
        u.params[1] = if r.srgb_target { 1.0 } else { 0.0 };
        queue.write_buffer(&r.uniforms, 0, bytemuck::bytes_of(&u));
        if r.solid.as_ref().map(|m| m.version) != Some(self.solid.version) {
            r.solid = GpuMesh::upload(device, &self.solid, "scene_solid");
        }
        match &self.pattern {
            Some(p) if r.pattern.as_ref().map(|m| m.version) != Some(p.version) => {
                r.pattern = GpuMesh::upload(device, p, "scene_pattern");
            }
            None => r.pattern = None,
            _ => {}
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(r) = resources.get::<SceneRenderer>() else {
            return;
        };
        pass.set_bind_group(0, &r.bind_group, &[]);
        if let Some(m) = &r.solid {
            pass.set_pipeline(&r.opaque);
            m.draw(pass);
        }
        if let Some(m) = &r.pattern {
            pass.set_pipeline(&r.depth_only);
            m.draw(pass);
            pass.set_pipeline(&r.blend);
            m.draw(pass);
        }
    }
}
