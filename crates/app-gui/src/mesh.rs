//! Triangle meshes for the 3D view, built on the CPU: the radiation pattern surface, the
//! antenna (wires as thin cylinders, isotropic sources as small octahedra) and the axes.
//!
//! Scene units are wavelengths; +Z is up.

use bytemuck::{Pod, Zeroable};
use em_core::Vec3;

#[cfg(test)]
use crate::model::GridQuality;
use crate::model::{Params, PatternGrid};

/// Vertex layout shared by every pipeline of the 3D view.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

/// Indexed triangle list.
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Mesh {
    fn append(&mut self, other: Mesh) {
        let base = self.vertices.len() as u32;
        self.vertices.extend(other.vertices);
        self.indices
            .extend(other.indices.into_iter().map(|i| i + base));
    }
}

fn f3(v: Vec3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

/// "Turbo" colour map (Google, polynomial approximation), `t` ∈ [0, 1] → sRGB.
///
/// Only the [0.08, 0.92] part of the map is used, so that both ends stay visible on a
/// dark background: blue at the bottom of the dynamic range, red at the maximum.
pub fn colormap(t: f32) -> [f32; 3] {
    let t = 0.08 + 0.84 * t.clamp(0.0, 1.0);
    let r = 0.135_721_38
        + t * (4.615_392_6
            + t * (-42.660_323 + t * (132.131_08 + t * (-152.942_4 + t * 59.286_38))));
    let g = 0.091_402_61
        + t * (2.194_188_4
            + t * (4.842_966_6 + t * (-14.185_033 + t * (4.277_298_5 + t * 2.829_566))));
    let b = 0.106_673_3
        + t * (12.641_946 + t * (-60.582_05 + t * (110.362_77 + t * (-89.903_11 + t * 27.348_25))));
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

/// Normalized radius of a pattern level: 1 at 0 dB, 0 at −`range_db` and below.
pub fn level_radius(relative_db: f32, range_db: f32) -> f32 {
    ((relative_db + range_db) / range_db).clamp(0.0, 1.0)
}

/// 3D pattern surface: the radius and the colour of each direction encode the relative
/// level in dB over a dynamic range of `range_db`; `radius` is the radius at 0 dB.
pub fn pattern_mesh(grid: &PatternGrid, range_db: f32, radius: f32) -> Mesh {
    let (nt, np) = (grid.n_theta, grid.n_phi);
    let mut vertices = Vec::with_capacity(nt * np);
    for i in 0..nt {
        let theta = std::f64::consts::PI * i as f64 / (nt - 1) as f64;
        for j in 0..np {
            let phi = std::f64::consts::TAU * j as f64 / np as f64;
            let t = level_radius(grid.relative_db[i * np + j], range_db);
            let dir = Vec3::r_hat(theta, phi);
            let [r, g, b] = colormap(t);
            vertices.push(Vertex {
                pos: f3(dir * f64::from(t * radius)),
                normal: [0.0; 3],
                color: [r, g, b, 1.0],
            });
        }
    }
    let mut indices = Vec::with_capacity(6 * (nt - 1) * np);
    for i in 0..nt - 1 {
        for j in 0..np {
            let j1 = (j + 1) % np;
            let (a, b) = ((i * np + j) as u32, (i * np + j1) as u32);
            let (c, d) = (((i + 1) * np + j) as u32, ((i + 1) * np + j1) as u32);
            indices.extend([a, c, b, b, c, d]);
        }
    }
    // Smooth normals: area-weighted sum of the face normals around each vertex.
    let mut acc = vec![[0.0f32; 3]; vertices.len()];
    for tri in indices.as_chunks::<3>().0 {
        let p = |k: usize| glam::Vec3::from(vertices[tri[k] as usize].pos);
        let n = (p(1) - p(0)).cross(p(2) - p(0));
        for &k in tri {
            let a = &mut acc[k as usize];
            a[0] += n.x;
            a[1] += n.y;
            a[2] += n.z;
        }
    }
    for (v, n) in vertices.iter_mut().zip(acc) {
        let n = glam::Vec3::from(n);
        // Collapsed vertices (below the dynamic range) have no surface: use the radial
        // direction, which also orients the normals outwards.
        let radial = glam::Vec3::from(v.pos);
        v.normal = if n.length_squared() > 1e-20 {
            n.normalize().to_array()
        } else if radial.length_squared() > 0.0 {
            radial.normalize().to_array()
        } else {
            [0.0, 0.0, 1.0]
        };
    }
    Mesh { vertices, indices }
}

/// Unit vectors perpendicular to `axis` (unit), forming a right-handed frame with it.
fn frame(axis: Vec3) -> (Vec3, Vec3) {
    let helper = if axis.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let u = axis.cross(helper).normalized();
    (u, axis.cross(u))
}

/// Open cylinder from `a` to `b` with flat colour.
pub fn cylinder(a: Vec3, b: Vec3, radius: f64, sides: usize, color: [f32; 4]) -> Mesh {
    let axis = (b - a).normalized();
    let (u, v) = frame(axis);
    let mut m = Mesh::default();
    for k in 0..sides {
        let ang = std::f64::consts::TAU * k as f64 / sides as f64;
        let n = u * ang.cos() + v * ang.sin();
        for end in [a, b] {
            m.vertices.push(Vertex {
                pos: f3(end + n * radius),
                normal: f3(n),
                color,
            });
        }
    }
    for k in 0..sides {
        let k1 = (k + 1) % sides;
        let (a0, b0, a1, b1) = (2 * k, 2 * k + 1, 2 * k1, 2 * k1 + 1);
        m.indices
            .extend([a0, a1, b0, b0, a1, b1].into_iter().map(|i| i as u32));
    }
    m
}

/// Octahedron of "radius" `r` centred at `c`.
pub fn octahedron(c: Vec3, r: f64, color: [f32; 4]) -> Mesh {
    let dirs = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
    let faces = [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    let mut m = Mesh::default();
    for f in faces {
        let n = (dirs[f[0]] + dirs[f[1]] + dirs[f[2]]).normalized();
        for &k in &f {
            m.vertices.push(Vertex {
                pos: f3(c + dirs[k] * r),
                normal: f3(n),
                color,
            });
        }
        let base = m.vertices.len() as u32 - 3;
        m.indices.extend([base, base + 1, base + 2]);
    }
    m
}

/// Wire colour (copper).
pub const WIRE_COLOR: [f32; 4] = [0.85, 0.55, 0.25, 1.0];
/// Feed-point marker colour.
pub const FEED_COLOR: [f32; 4] = [0.95, 0.95, 0.95, 1.0];

/// The antenna: wires and feed points (or isotropic sources). `size` sets the thickness
/// of the drawing (it is the radius of the scene).
pub fn antenna_mesh(params: &Params, size: f64) -> Mesh {
    let mut m = Mesh::default();
    let wire_r = 0.006 * size;
    for (a, b) in params.wires() {
        m.append(cylinder(a, b, wire_r, 12, WIRE_COLOR));
    }
    let marker = if params.element.has_length() {
        2.2 * wire_r
    } else {
        0.02 * size
    };
    let color = if params.element.has_length() {
        FEED_COLOR
    } else {
        WIRE_COLOR
    };
    for c in params.centres() {
        m.append(octahedron(c, marker, color));
    }
    m
}

/// Coordinate axes of length `len`: x red, y green, z blue.
pub fn axes_mesh(len: f64, radius: f64) -> Mesh {
    let mut m = Mesh::default();
    for (dir, color) in [
        (Vec3::X, [0.90, 0.25, 0.25, 1.0]),
        (Vec3::Y, [0.30, 0.80, 0.30, 1.0]),
        (Vec3::Z, [0.30, 0.50, 0.95, 1.0]),
    ] {
        m.append(cylinder(Vec3::ZERO, dir * len, radius, 8, color));
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_mesh_shape() {
        let grid = PatternGrid::compute(&Params::default().radiator(), GridQuality::Full);
        let m = pattern_mesh(&grid, 30.0, 2.0);
        assert_eq!(m.vertices.len(), grid.n_theta * grid.n_phi);
        assert_eq!(m.indices.len(), 6 * (grid.n_theta - 1) * grid.n_phi);
        assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
        // The farthest vertex is at the 0 dB radius.
        let rmax = m
            .vertices
            .iter()
            .map(|v| glam::Vec3::from(v.pos).length())
            .fold(0.0, f32::max);
        assert!((rmax - 2.0).abs() < 1e-5);
        for v in &m.vertices {
            assert!((glam::Vec3::from(v.normal).length() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn antenna_mesh_counts() {
        let p = Params::default();
        let m = antenna_mesh(&p, 1.0);
        // 4 cylinders of 12 sides (24 vertices) and 4 octahedra (24 vertices).
        assert_eq!(m.vertices.len(), 4 * 24 + 4 * 24);
        assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
    }

    #[test]
    fn colormap_ends() {
        let lo = colormap(0.0);
        let hi = colormap(1.0);
        assert!(lo[2] > lo[0] && hi[0] > hi[2]); // blue → red
    }
}
