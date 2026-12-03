//! World probes: the light arriving at points spread over the scene, from every direction, baked
//! once from the scene's geometry.
//!
//! The probes sit on a regular grid over the scene's bounds (its size and a probe budget choose the
//! spacing). Each probe fires rays over the sphere. A ray that escapes sees the sky; a ray that
//! hits a surface records the light falling on that surface (the sun and the point lights, each
//! checked by a shadow ray, so the probe already knows about shadows). Those values are projected
//! onto the first three bands of spherical harmonics (9 coefficients per colour). Shading a point
//! reads the eight probes around it, trilinearly, and evaluates the irradiance from the coefficients.
//!
//! Each probe also stores the free distance it can see along the six axis directions. A probe
//! whose view is blocked towards a point (a wall between them) gets little weight, so light does
//! not leak through walls.
//!
//! The bake is a single bounce: a surface's own light is recorded as lit, not as bounced from other
//! surfaces. The probes are static: they are baked again when the scene changes.
//!
//! The GPU layout (see `shaders/post_gi_blur.frag`) is one texture [`PROBE_COLUMNS`] texels wide:
//! - row 0, texel 0: origin (xyz) and spacing (w); texel 1: grid dimensions (xyz).
//! - row `1 + i` (probe `i`, x fastest, then y, then z): texels 0 to 8 hold the nine SH coefficients
//!   (rgb); texel 9 holds (valid, free +x, free -x, free +y); texel 10 holds (free -y, free +z,
//!   free -z, unused).

use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use ash::{Device, vk};
use glam::{Mat4, Vec2, Vec3};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use super::Result;
use crate::scene::{LightData, LightKind, Mesh, SceneGraph};
use crate::Graphics;

/// Texels per row of the probe texture (see the module docs).
pub const PROBE_COLUMNS: u32 = 11;

/// Free distance stored for a ray that escapes the scene.
const FREE_FAR: f32 = 1.0e4;

/// Settings of a bake.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakeOptions {
    /// The most probes the grid may hold.
    pub budget: usize,
    /// Rays fired from each probe.
    pub rays: usize,
    /// The light a ray that escapes the scene carries (linear RGB). Zero by default: the scene's
    /// environment already lights it from every direction, so the probes carry only the light
    /// bounced between surfaces.
    pub sky: Vec3,
    /// Scales the bounced light the probes give (1 leaves it as baked).
    pub strength: f32,
    /// Passes of the bake. The first gives the direct light; each later one also takes the light
    /// the previous pass gives the surfaces the rays hit (so light bounces between surfaces).
    pub bounces: usize,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self { budget: 512, rays: 128, sky: Vec3::ZERO, strength: 1.0, bounces: 2 }
    }
}

/// One probe: whether it sees any surface, its SH coefficients (radiance, per colour) and its
/// free distance along the six axes (+x, -x, +y, -y, +z, -z).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Probe {
    pub valid: bool,
    pub sh: [[f32; 3]; 9],
    pub free: [f32; 6],
}

impl Default for Probe {
    fn default() -> Self {
        Self { valid: false, sh: [[0.0; 3]; 9], free: [FREE_FAR; 6] }
    }
}

/// The sky as the probes see it: an HDR environment cube read on the CPU, shrunk to a small size.
/// Used only by the bake's sky rays; the scene's own lighting is not changed by it.
pub struct SkyMap {
    size: usize,
    /// Faces in the engine's cube order: +x, -x, +y, -y, +z, -z, each `size` x `size` texels.
    faces: Vec<Vec<Vec3>>,
}

/// The face names of an environment folder, in cube order.
const SKY_FACES: [&str; 6] = ["px", "nx", "py", "ny", "pz", "nz"];
/// The side of each face the probes read (the environment is shrunk to this).
const SKY_SIZE: usize = 64;

impl SkyMap {
    /// Loads the six `.hdr` faces of an environment folder: its own faces, or the sharpest level (`mip0`)
    /// of a prefiltered one.
    pub fn load(folder: &Path) -> Result<Self> {
        let folder = if folder.join("px.hdr").exists() { folder.to_path_buf() } else { folder.join("mip0") };
        let mut faces = Vec::with_capacity(6);
        for name in SKY_FACES {
            let path = folder.join(format!("{name}.hdr"));
            let img = image::open(&path).map_err(|e| format!("failed to load sky face '{}': {e}", path.display()))?.into_rgba32f();
            let (w, h) = img.dimensions();
            if w != h || w == 0 {
                return Err(format!("sky face '{}' is {w}x{h}, faces must be square", path.display()).into());
            }
            let src = w as usize;
            let size = SKY_SIZE.min(src);
            let cell = src / size;
            let mut face = vec![Vec3::ZERO; size * size];
            for y in 0..size {
                for x in 0..size {
                    let mut sum = Vec3::ZERO;
                    for sy in 0..cell {
                        for sx in 0..cell {
                            let px = img.get_pixel((x * cell + sx) as u32, (y * cell + sy) as u32);
                            sum += Vec3::new(px[0], px[1], px[2]);
                        }
                    }
                    face[y * size + x] = sum / (cell * cell) as f32;
                }
            }
            faces.push(face);
        }
        Ok(Self { size: SKY_SIZE.min((faces[0].len() as f32).sqrt() as usize), faces })
    }

    /// The light the sky gives along direction `d` (world space, from the probe outwards). The cube
    /// is read with the same face layout the GPU uses.
    pub fn sample(&self, d: Vec3) -> Vec3 {
        let (ax, ay, az) = (d.x.abs(), d.y.abs(), d.z.abs());
        let (face, sc, tc, ma) = if ax >= ay && ax >= az {
            if d.x > 0.0 { (0, -d.z, -d.y, ax) } else { (1, d.z, -d.y, ax) }
        } else if ay >= az {
            if d.y > 0.0 { (2, d.x, d.z, ay) } else { (3, d.x, -d.z, ay) }
        } else if d.z > 0.0 {
            (4, d.x, -d.y, az)
        } else {
            (5, -d.x, -d.y, az)
        };
        let u = 0.5 * (sc / ma + 1.0);
        let v = 0.5 * (tc / ma + 1.0);
        let n = self.size;
        let x = ((u * n as f32) as usize).min(n - 1);
        let y = ((v * n as f32) as usize).min(n - 1);
        self.faces[face][y * n + x]
    }
}

/// The baked probes of one scene: a regular grid of them.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeGrid {
    pub origin: Vec3,
    pub spacing: f32,
    pub dims: [u32; 3],
    /// Row-major with x fastest, then y, then z.
    pub probes: Vec<Probe>,
}

/// Real spherical harmonics, bands 0 to 2, of a unit direction. The order matches the shader.
pub fn sh_basis(d: Vec3) -> [f32; 9] {
    let (x, y, z) = (d.x, d.y, d.z);
    [
        0.282_095,
        0.488_603 * y,
        0.488_603 * z,
        0.488_603 * x,
        1.092_548 * x * y,
        1.092_548 * y * z,
        0.315_392 * (3.0 * z * z - 1.0),
        1.092_548 * x * z,
        0.546_274 * (x * x - y * y),
    ]
}

/// The factors that turn radiance coefficients into the irradiance over `pi`, per band: the cosine
/// lobe's band weights (pi, 2pi/3, pi/4) divided by pi.
pub const IRRADIANCE_WEIGHTS: [f32; 9] = [1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25];

/// The grid's spacing and dimensions for a box of `extent`, with at most `budget` probes.
pub fn grid_for(extent: Vec3, budget: usize) -> (f32, [u32; 3]) {
    let extent = extent.max(Vec3::splat(0.1));
    let budget = budget.max(1);
    let mut spacing = (extent.x * extent.y * extent.z / budget as f32).cbrt().max(1e-3);
    loop {
        let dims = [0, 1, 2].map(|a| (extent[a] / spacing).ceil() as u32 + 1);
        if dims.iter().map(|&d| d as usize).product::<usize>() <= budget {
            return (spacing, dims);
        }
        spacing *= 1.05;
    }
}

/// Directions spread evenly over the sphere (a Fibonacci spiral).
fn sphere_directions(n: usize) -> Vec<Vec3> {
    let golden = PI * (3.0 - 5f32.sqrt());
    (0..n)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f32;
            Vec3::new(theta.cos() * r, y, theta.sin() * r)
        })
        .collect()
}

/// Albedo used where a surface has no colour texture.
const DEFAULT_ALBEDO: Vec3 = Vec3::splat(0.7);
/// Texture size the probes read: the colour texture is shrunk to this (a probe needs an average
/// colour, not detail).
const ALBEDO_SIZE: u32 = 64;
/// Marks a triangle with no colour texture.
const NO_TEXTURE: u32 = u32::MAX;

/// A colour texture, shrunk and in linear light.
struct Texture {
    size: u32,
    pixels: Vec<Vec3>,
}

/// Loads (once per path) a colour texture shrunk for the probes. `None` if it cannot be read.
fn load_texture(path: &Path, textures: &mut Vec<Texture>, cache: &mut HashMap<PathBuf, u32>) -> Option<u32> {
    if let Some(&index) = cache.get(path) {
        return (index != NO_TEXTURE).then_some(index);
    }
    let index = match image::open(path) {
        Ok(img) => {
            let small = image::imageops::resize(&img.into_rgba8(), ALBEDO_SIZE, ALBEDO_SIZE, image::imageops::FilterType::Triangle);
            let linear = |c: u8| {
                let c = c as f32 / 255.0;
                if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
            };
            let pixels = small.pixels().map(|px| Vec3::new(linear(px[0]), linear(px[1]), linear(px[2]))).collect();
            textures.push(Texture { size: ALBEDO_SIZE, pixels });
            (textures.len() - 1) as u32
        }
        Err(_) => NO_TEXTURE,
    };
    cache.insert(path.to_path_buf(), index);
    (index != NO_TEXTURE).then_some(index)
}

/// Triangles of the scene in world space, with their texture coordinates and colour texture, and a
/// uniform grid over them for ray casts.
struct Geometry {
    tris: Vec<[Vec3; 3]>,
    uvs: Vec<[Vec2; 3]>,
    tex: Vec<u32>,
    /// The light each triangle emits (its emissive colour times strength; zero for most).
    emit: Vec<Vec3>,
    /// Whether each triangle casts shadows (its node's flag; see `SceneGraph::set_casts_shadows`).
    casts: Vec<bool>,
    textures: Vec<Texture>,
    lo: Vec3,
    hi: Vec3,
    cell: Vec3,
    res: usize,
    cells: Vec<Vec<u32>>,
}

/// What a ray hit: its distance, the surface normal facing back along the ray, and the albedo there.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hit {
    t: f32,
    n: Vec3,
    albedo: Vec3,
    /// The light the surface emits itself.
    emission: Vec3,
}

/// Ray-triangle intersection (Möller-Trumbore): the distance along the ray and the barycentric
/// coordinates (u, v) of the hit, if it is ahead.
fn hit_triangle(o: Vec3, d: Vec3, t: &[Vec3; 3]) -> Option<(f32, f32, f32)> {
    let e1 = t[1] - t[0];
    let e2 = t[2] - t[0];
    let h = d.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = o - t[0];
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * d.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let distance = f * e2.dot(q);
    (distance > 1e-3).then_some((distance, u, v))
}

/// The part of the ray `o + d t` inside the box `[lo, hi]`, as (enter, exit) distances.
fn clip_to_box(o: Vec3, d: Vec3, lo: Vec3, hi: Vec3) -> Option<(f32, f32)> {
    let mut t0 = f32::NEG_INFINITY;
    let mut t1 = f32::INFINITY;
    for a in 0..3 {
        if d[a].abs() < 1e-12 {
            if o[a] < lo[a] || o[a] > hi[a] {
                return None;
            }
        } else {
            let ta = (lo[a] - o[a]) / d[a];
            let tb = (hi[a] - o[a]) / d[a];
            t0 = t0.max(ta.min(tb));
            t1 = t1.min(ta.max(tb));
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

impl Geometry {
    fn new(meshes: &[(Rc<Mesh>, Mat4, bool)]) -> Option<Self> {
        let mut tris = Vec::new();
        let mut uvs = Vec::new();
        let mut tex = Vec::new();
        let mut textures = Vec::new();
        let mut cache = HashMap::new();
        let mut emit = Vec::new();
        let mut casts = Vec::new();
        for (mesh, world, casts_shadows) in meshes {
            // The texture and the emission of each triangle, from the submesh that covers it.
            let mut tri_tex = vec![NO_TEXTURE; mesh.indices.len() / 3];
            let mut tri_emit = vec![Vec3::ZERO; mesh.indices.len() / 3];
            for sub in &mesh.submeshes {
                let index = sub.maps.as_ref().and_then(|m| load_texture(&m.base_color, &mut textures, &mut cache)).unwrap_or(NO_TEXTURE);
                let material = sub.material();
                let factors = material.factors;
                let mut light = Vec3::from(factors.emissive) * factors.emissive_strength;
                // An emission map with no factor: it emits, at the strength (its colour is not sampled).
                if light == Vec3::ZERO && sub.maps.as_ref().is_some_and(|m| m.emissive.is_some()) {
                    light = Vec3::splat(factors.emissive_strength);
                }
                let first = sub.first_index as usize / 3;
                let count = sub.index_count as usize / 3;
                for slot in tri_tex.iter_mut().skip(first).take(count) {
                    *slot = index;
                }
                for slot in tri_emit.iter_mut().skip(first).take(count) {
                    *slot = light;
                }
            }
            for (k, tri) in mesh.indices.chunks_exact(3).enumerate() {
                let vertex = |i: u32| &mesh.vertices[i as usize];
                tris.push([0, 1, 2].map(|j| world.transform_point3(Vec3::from(vertex(tri[j]).position))));
                uvs.push([0, 1, 2].map(|j| Vec2::from(vertex(tri[j]).uv)));
                tex.push(tri_tex[k]);
                emit.push(tri_emit[k]);
                casts.push(*casts_shadows);
            }
        }
        if tris.is_empty() {
            return None;
        }
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for t in &tris {
            for v in t {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
        }
        let res = ((tris.len() as f32).cbrt().ceil() as usize).clamp(4, 128);
        let cell = (hi - lo).max(Vec3::splat(1e-3)) / res as f32;
        let mut geometry = Self { tris: Vec::new(), uvs, tex, emit, casts, textures, lo, hi, cell, res, cells: vec![Vec::new(); res * res * res] };
        for (i, t) in tris.iter().enumerate() {
            let tlo = t[0].min(t[1]).min(t[2]);
            let thi = t[0].max(t[1]).max(t[2]);
            let a = geometry.cell_of(tlo);
            let b = geometry.cell_of(thi);
            for z in a[2]..=b[2] {
                for y in a[1]..=b[1] {
                    for x in a[0]..=b[0] {
                        geometry.cells[x + res * (y + res * z)].push(i as u32);
                    }
                }
            }
        }
        geometry.tris = tris;
        Some(geometry)
    }

    /// The cell holding `p`, clamped into the grid.
    fn cell_of(&self, p: Vec3) -> [usize; 3] {
        let c = ((p - self.lo) / self.cell).floor();
        let max = (self.res - 1) as f32;
        [0, 1, 2].map(|a| c[a].clamp(0.0, max) as usize)
    }

    /// The albedo of triangle `ti` at barycentric (u, v): its texture's texel there, or the default.
    fn albedo_at(&self, ti: usize, u: f32, v: f32) -> Vec3 {
        let tex = self.tex[ti];
        if tex == NO_TEXTURE {
            return DEFAULT_ALBEDO;
        }
        let [a, b, c] = self.uvs[ti];
        let uv = a * (1.0 - u - v) + b * u + c * v;
        let texture = &self.textures[tex as usize];
        let size = texture.size as usize;
        let x = ((uv.x.rem_euclid(1.0) * size as f32) as usize).min(size - 1);
        let y = ((uv.y.rem_euclid(1.0) * size as f32) as usize).min(size - 1);
        texture.pixels[y * size + x]
    }

    /// The nearest surface along `o + d t` up to `tmax`. With `any`, stops at the first surface
    /// found (for shadows) and skips the albedo.
    fn cast(&self, o: Vec3, d: Vec3, tmax: f32, any: bool) -> Option<Hit> {
        let (t_enter, t_exit) = clip_to_box(o, d, self.lo, self.hi)?;
        let t_start = t_enter.max(0.0);
        let t_end = t_exit.min(tmax);
        if t_start > t_end {
            return None;
        }
        let p = o + d * t_start;
        let mut cell = self.cell_of(p).map(|c| c as i32);
        let mut step = [0i32; 3];
        let mut next = [f32::INFINITY; 3];
        let mut delta = [f32::INFINITY; 3];
        for a in 0..3 {
            if d[a] > 0.0 {
                step[a] = 1;
            } else if d[a] < 0.0 {
                step[a] = -1;
            }
            if step[a] != 0 {
                let boundary = self.lo[a] + (cell[a] + (step[a] > 0) as i32) as f32 * self.cell[a];
                next[a] = t_start + (boundary - p[a]) / d[a];
                delta[a] = self.cell[a] / d[a].abs();
            }
        }
        let mut best: Option<(f32, usize, f32, f32)> = None;
        loop {
            let index = cell[0] as usize + self.res * (cell[1] as usize + self.res * cell[2] as usize);
            for &ti in &self.cells[index] {
                // Shadow rays pass through emitters: a lamp's own fixture does not shadow its light.
                if any && (self.emit[ti as usize] != Vec3::ZERO || !self.casts[ti as usize]) {
                    continue;
                }
                if let Some((t, u, v)) = hit_triangle(o, d, &self.tris[ti as usize]) {
                    if t <= t_end && best.is_none_or(|(b, ..)| t < b) {
                        best = Some((t, ti as usize, u, v));
                        if any {
                            break;
                        }
                    }
                }
            }
            if any && best.is_some() {
                break;
            }
            let axis = (0..3).min_by(|&a, &b| next[a].total_cmp(&next[b])).unwrap_or(0);
            let exit = next[axis];
            if let Some((t, ..)) = best {
                if t <= exit {
                    break;
                }
            }
            if exit > t_end {
                break;
            }
            cell[axis] += step[axis];
            if cell[axis] < 0 || cell[axis] >= self.res as i32 {
                break;
            }
            next[axis] += delta[axis];
        }
        best.map(|(t, ti, u, v)| {
            let [a, b, c] = self.tris[ti];
            let mut n = (b - a).cross(c - a).normalize_or_zero();
            if n.dot(d) > 0.0 {
                n = -n;
            }
            let albedo = if any { Vec3::ONE } else { self.albedo_at(ti, u, v) };
            let emission = if any { Vec3::ZERO } else { self.emit[ti] };
            Hit { t, n, albedo, emission }
        })
    }
}

impl ProbeGrid {
    /// Bakes the probes of `scene`. `None` when the scene draws nothing.
    pub fn bake(scene: &SceneGraph, options: &BakeOptions, sky: Option<&SkyMap>) -> Option<Self> {
        let (lo, hi) = scene.world_bounds()?;
        let geometry = Geometry::new(&scene.drawn_meshes_flagged())?;
        let lights = scene.drawn_lights();
        let (spacing, dims) = grid_for(hi - lo, options.budget);
        let miss = |d: Vec3| sky.map_or(options.sky, |s| s.sample(d));
        let mut grid = Self::bake_pass(&geometry, &lights, lo, spacing, dims, options, &miss, None);
        for _ in 1..options.bounces.max(1) {
            grid = Self::bake_pass(&geometry, &lights, lo, spacing, dims, options, &miss, Some(&grid));
        }
        for probe in &mut grid.probes {
            for c in &mut probe.sh {
                for channel in c.iter_mut() {
                    *channel *= options.strength;
                }
            }
        }
        Some(grid)
    }

    /// A grid with no probes: the scene is lit without them (the texture holds a zero spacing, and
    /// the shader reads nothing from it).
    pub fn none() -> Self {
        Self { origin: Vec3::ZERO, spacing: 0.0, dims: [0, 0, 0], probes: Vec::new() }
    }

    /// One pass over the grid. With `bounce`, the surfaces the rays hit take the light the previous
    /// pass gives them.
    fn bake_pass(geometry: &Geometry, lights: &[LightData], lo: Vec3, spacing: f32, dims: [u32; 3], options: &BakeOptions, miss: &dyn Fn(Vec3) -> Vec3, bounce: Option<&ProbeGrid>) -> Self {
        let directions = sphere_directions(options.rays.max(1));
        let weight = 4.0 * PI / directions.len() as f32;
        let mut probes = Vec::with_capacity(dims.iter().map(|&d| d as usize).product());
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let p = lo + Vec3::new(x as f32, y as f32, z as f32) * spacing;
                    probes.push(bake_probe(geometry, lights, p, &directions, weight, miss, bounce));
                }
            }
        }
        Self { origin: lo, spacing, dims, probes }
    }

    /// The number of probes.
    pub fn count(&self) -> usize {
        self.probes.len()
    }

    /// A one-line description for the console: how many probes are valid, and their mean light.
    pub fn summary(&self) -> String {
        let valid: Vec<&Probe> = self.probes.iter().filter(|p| p.valid).collect();
        let mean = if valid.is_empty() {
            Vec3::ZERO
        } else {
            valid.iter().map(|p| Vec3::new(p.sh[0][0], p.sh[0][1], p.sh[0][2])).sum::<Vec3>() / valid.len() as f32
        };
        format!("{} of {} valid, mean light {:.3} {:.3} {:.3}", valid.len(), self.probes.len(), mean.x, mean.y, mean.z)
    }

    /// The texels of the probe texture, row by row (see the module docs). Width
    /// [`PROBE_COLUMNS`].
    pub fn texels(&self) -> Vec<[f32; 4]> {
        let width = PROBE_COLUMNS as usize;
        let mut texels = vec![[0.0f32; 4]; width * (1 + self.probes.len())];
        texels[0] = [self.origin.x, self.origin.y, self.origin.z, self.spacing];
        texels[1] = [self.dims[0] as f32, self.dims[1] as f32, self.dims[2] as f32, 0.0];
        for (i, probe) in self.probes.iter().enumerate() {
            let row = &mut texels[(1 + i) * width..(2 + i) * width];
            for (k, c) in probe.sh.iter().enumerate() {
                row[k] = [c[0], c[1], c[2], 0.0];
            }
            let valid = if probe.valid { 1.0 } else { 0.0 };
            row[9] = [valid, probe.free[0], probe.free[1], probe.free[2]];
            row[10] = [probe.free[3], probe.free[4], probe.free[5], 0.0];
        }
        texels
    }

    /// The position of probe `index` (x fastest, then y, then z).
    pub fn position(&self, index: [u32; 3]) -> Vec3 {
        self.origin + Vec3::new(index[0] as f32, index[1] as f32, index[2] as f32) * self.spacing
    }

    /// The irradiance over pi that reaches a point with normal `n` at `p` (world space), from the
    /// eight probes around it. This is the CPU twin of the shader's `probe_irradiance`.
    pub fn irradiance(&self, p: Vec3, n: Vec3) -> Vec3 {
        let g = (p - self.origin) / self.spacing;
        let base = g.floor();
        let f = g - base;
        let base = [base.x as i32, base.y as i32, base.z as i32];
        let dims = self.dims.map(|d| d as i32);
        let basis = sh_basis(n);
        let mut accum = Vec3::ZERO;
        let mut total = 0.0;
        for c in 0..8 {
            let off = [c & 1, (c >> 1) & 1, (c >> 2) & 1];
            let idx = [0, 1, 2].map(|a| (base[a] + off[a] as i32).clamp(0, dims[a] - 1));
            let w = (0..3).map(|a| if off[a] == 1 { f[a] } else { 1.0 - f[a] }).product::<f32>();
            if w <= 0.0 {
                continue;
            }
            let i = idx[0] as usize + self.dims[0] as usize * (idx[1] as usize + self.dims[1] as usize * idx[2] as usize);
            let probe = &self.probes[i];
            if !probe.valid {
                continue;
            }
            let index = [idx[0] as u32, idx[1] as u32, idx[2] as u32];
            let to = p - self.position(index);
            let dist = to.length();
            let vis = if dist > 1e-4 {
                let a = to.abs();
                let axis = if a.x >= a.y && a.x >= a.z {
                    if to.x >= 0.0 { 0 } else { 1 }
                } else if a.y >= a.z {
                    if to.y >= 0.0 { 2 } else { 3 }
                } else if to.z >= 0.0 {
                    4
                } else {
                    5
                };
                if dist <= probe.free[axis] * 0.95 + 0.05 { 1.0 } else { 0.05 }
            } else {
                1.0
            };
            let mut e = Vec3::ZERO;
            for k in 0..9 {
                let c = probe.sh[k];
                e += Vec3::new(c[0], c[1], c[2]) * (IRRADIANCE_WEIGHTS[k] * basis[k]);
            }
            accum += e * (w * vis);
            total += w;
        }
        if total > 1e-4 { accum / total } else { Vec3::ZERO }
    }
}

/// Fires the rays of one probe and projects what they see onto the SH coefficients.
fn bake_probe(geometry: &Geometry, lights: &[LightData], p: Vec3, directions: &[Vec3], weight: f32, miss: &dyn Fn(Vec3) -> Vec3, bounce: Option<&ProbeGrid>) -> Probe {
    let mut probe = Probe::default();
    let mut near = 0usize;
    let axes = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z];
    for &d in directions {
        let hit = geometry.cast(p, d, f32::INFINITY, false);
        let radiance = match hit {
            None => miss(d),
            Some(hit) => {
                if hit.t < 0.25 {
                    near += 1;
                }
                // The surface's own light: what falls on it directly, and (in later passes) what the
                // previous pass gives it, all reflected by its albedo.
                let hp = p + d * hit.t + hit.n * 0.01;
                let mut incoming = Vec3::ZERO;
                for light in lights {
                    incoming += lit_by(geometry, light, hp, hit.n);
                }
                if let Some(previous) = bounce {
                    incoming += previous.irradiance(hp, hit.n);
                }
                // An emissive surface gives its own light, and reflects the light that reaches it.
                hit.emission + hit.albedo * incoming
            }
        };
        let basis = sh_basis(d);
        for k in 0..9 {
            for c in 0..3 {
                probe.sh[k][c] += radiance[c] * basis[k] * weight;
            }
        }
        let travelled = hit.map(|hit| hit.t).unwrap_or(FREE_FAR);
        for (a, axis) in axes.iter().enumerate() {
            if d.dot(*axis) > 0.7 {
                probe.free[a] = probe.free[a].min(travelled);
            }
        }
    }
    // A probe that sits inside or on a surface sees surfaces almost everywhere, very close.
    probe.valid = (near as f32) < 0.3 * directions.len() as f32;
    probe
}

/// The light one light gives a surface point `hp` with normal `n`, if no surface blocks it.
fn lit_by(geometry: &Geometry, light: &LightData, hp: Vec3, n: Vec3) -> Vec3 {
    let (to, tmax, falloff) = match light.kind {
        LightKind::Directional => (light.position_or_direction.normalize_or_zero(), f32::INFINITY, 1.0),
        LightKind::Point | LightKind::Spot => {
            let delta = light.position_or_direction - hp;
            let dist = delta.length();
            if dist <= 1e-4 || dist >= light.range {
                return Vec3::ZERO;
            }
            let ratio = (dist / light.range).powi(4);
            let window = (1.0 - ratio).max(0.0);
            // A spot light lights only inside its cone (as the lit passes: full within the inner angle).
            let cone = if light.kind == LightKind::Spot {
                let (inner, outer) = (light.cone[0], light.cone[1]);
                let t = ((-delta / dist).dot(light.direction) - outer) / (inner - outer).max(1e-4);
                let t = t.clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            } else {
                1.0
            };
            (delta / dist, dist, cone * window * window / dist.max(1.0).powi(2))
        }
    };
    let cos = n.dot(to).max(0.0);
    if cos <= 0.0 || geometry.cast(hp, to, tmax, true).is_some() {
        return Vec3::ZERO;
    }
    light.color * (light.intensity * cos * falloff)
}

/// The probe texture on the GPU: the layout described in the module docs.
pub struct ProbeTexture {
    image: vk::Image,
    view: vk::ImageView,
    sampler: vk::Sampler,
    allocation: Option<Allocation>,
}

impl ProbeTexture {
    /// Uploads `grid` into a new texture.
    pub fn upload(gfx: &Graphics, grid: &ProbeGrid) -> Result<Self> {
        let texels = grid.texels();
        let width = PROBE_COLUMNS;
        let height = (texels.len() / width as usize) as u32;
        let device = gfx.device();
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R32G32B32A32_SFLOAT)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let allocation = gfx.allocate("world probes", reqs, MemoryLocation::GpuOnly, false)?;
        unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };

        let floats: Vec<f32> = texels.iter().flat_map(|t| t.iter().copied()).collect();
        let bytes = unsafe { std::slice::from_raw_parts(floats.as_ptr() as *const u8, floats.len() * 4) };
        let staging = create_staging(gfx, bytes)?;
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width, height, depth: 1 });
        let upload = gfx.immediate_submit(|device, cmd| unsafe {
            layout_barrier(
                device,
                cmd,
                image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
            );
            device.cmd_copy_buffer_to_image(cmd, staging.0, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            layout_barrier(
                device,
                cmd,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
            );
        });
        unsafe { device.destroy_buffer(staging.0, None) };
        gfx.free(staging.1);
        if let Err(e) = upload {
            unsafe { device.destroy_image(image, None) };
            gfx.free(allocation);
            return Err(e);
        }

        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R32G32B32A32_SFLOAT)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };
        // The shaders read texels directly, so the filter is never used; nearest keeps it cheap.
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };
        Ok(Self { image, view, sampler, allocation: Some(allocation) })
    }

    /// The view to read the probes with (texel fetches).
    pub fn view(&self) -> vk::ImageView {
        self.view
    }

    /// The sampler to bind with the view.
    pub fn sampler(&self) -> vk::Sampler {
        self.sampler
    }

    /// Frees the texture. The GPU must no longer use it.
    pub fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
        }
        if let Some(allocation) = self.allocation.take() {
            gfx.free(allocation);
        }
    }
}

/// A host-visible buffer holding `bytes`, returned with its allocation.
fn create_staging(gfx: &Graphics, bytes: &[u8]) -> Result<(vk::Buffer, Allocation)> {
    let device = gfx.device();
    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(bytes.len() as u64)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?
    };
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mut allocation = gfx.allocate("probe staging", reqs, MemoryLocation::CpuToGpu, true)?;
    unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
    allocation.mapped_slice_mut().ok_or("staging memory is not host-visible")?[..bytes.len()].copy_from_slice(bytes);
    Ok((buffer, allocation))
}

/// A layout transition of the probe texture's one level.
#[allow(clippy::too_many_arguments)]
unsafe fn layout_barrier(
    device: &Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    (src_stage, src_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
    (dst_stage, dst_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_probe_grid(sh: [[f32; 3]; 9]) -> ProbeGrid {
        ProbeGrid {
            origin: Vec3::ZERO,
            spacing: 1.0,
            dims: [1, 1, 1],
            probes: vec![Probe { valid: true, sh, free: [FREE_FAR; 6] }],
        }
    }

    /// Projects a uniform sky onto the SH the way the bake does.
    fn project_uniform(radiance: [f32; 3]) -> [[f32; 3]; 9] {
        let dirs = sphere_directions(512);
        let weight = 4.0 * PI / dirs.len() as f32;
        let mut sh = [[0.0f32; 3]; 9];
        for d in &dirs {
            let b = sh_basis(*d);
            for k in 0..9 {
                for c in 0..3 {
                    sh[k][c] += radiance[c] * b[k] * weight;
                }
            }
        }
        sh
    }

    #[test]
    fn uniform_light_gives_the_same_irradiance_in_every_direction() {
        let grid = one_probe_grid(project_uniform([0.5, 0.25, 0.75]));
        for n in [Vec3::X, Vec3::NEG_Y, Vec3::new(0.3, 0.5, -0.8).normalize()] {
            let e = grid.irradiance(Vec3::ZERO, n);
            assert!((e.x - 0.5).abs() < 0.02, "{e:?}");
            assert!((e.y - 0.25).abs() < 0.02, "{e:?}");
            assert!((e.z - 0.75).abs() < 0.02, "{e:?}");
        }
    }

    #[test]
    fn a_wall_between_probe_and_point_cuts_its_weight() {
        let mut grid = one_probe_grid(project_uniform([1.0; 3]));
        grid.probes[0].free = [0.2; 6];
        // The point is 3 units away along +x, but the probe only sees 0.2 that way.
        let e = grid.irradiance(Vec3::new(3.0, 0.0, 0.0), Vec3::X);
        assert!(e.x < 0.1, "a blocked probe should give little light: {e:?}");
    }

    #[test]
    fn ray_hits_the_nearest_triangle_and_faces_the_ray() {
        let mesh = Mesh {
            name: "wall".into(),
            vertices: [[-5.0, -5.0, -5.0], [5.0, -5.0, -5.0], [0.0, 5.0, -5.0]]
                .iter()
                .map(|p| crate::scene::Vertex { position: *p, normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0] })
                .collect(),
            indices: vec![0, 1, 2],
            submeshes: Vec::new(),
        };
        let geometry = Geometry::new(&[(Rc::new(mesh), Mat4::IDENTITY, true)]).expect("geometry");
        let hit = geometry.cast(Vec3::ZERO, Vec3::NEG_Z, f32::INFINITY, false).expect("hit");
        assert!((hit.t - 5.0).abs() < 1e-3);
        assert!(hit.n.z > 0.99, "normal should face back to the ray origin: {:?}", hit.n);
        assert!(geometry.cast(Vec3::ZERO, Vec3::Z, f32::INFINITY, false).is_none());
    }

    #[test]
    fn grid_respects_the_budget() {
        for extent in [Vec3::new(20.0, 10.0, 12.0), Vec3::new(3.0, 3.0, 3.0), Vec3::new(50.0, 0.5, 50.0)] {
            let (_, dims) = grid_for(extent, 512);
            let count: usize = dims.iter().map(|&d| d as usize).product();
            assert!(count <= 512, "{dims:?}");
        }
    }

    #[test]
    fn texels_follow_the_layout() {
        let grid = ProbeGrid { origin: Vec3::new(1.0, 2.0, 3.0), spacing: 4.0, dims: [2, 1, 1], probes: vec![Probe::default(); 2] };
        let texels = grid.texels();
        assert_eq!(texels.len(), (1 + 2) * PROBE_COLUMNS as usize);
        assert_eq!(texels[0], [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(texels[1], [2.0, 1.0, 1.0, 0.0]);
        assert_eq!(texels[PROBE_COLUMNS as usize + 9][0], 0.0, "invalid probes are flagged");
    }
}
