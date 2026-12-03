//! CPU-side mesh data: the geometry a static mesh draws.

use super::textures::{MaterialFactors, PbrMaps, PbrMaterial};

/// One vertex: position, normal and texture coordinates, in the mesh's own space.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// A run of triangles drawn with one colour texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Submesh {
    /// Colour texture path as stored in the file. Empty for none.
    pub texture: String,
    /// First entry of the mesh's index list used by this submesh.
    pub first_index: u32,
    pub index_count: u32,
    /// The other PBR maps found beside the colour texture. Set when the file is loaded from
    /// disk; `None` when there is no colour texture, or the file was parsed from memory.
    pub maps: Option<PbrMaps>,
    /// An alpha mask (a cut-out): pixels whose colour texture's alpha is below the cutoff are not
    /// drawn. The cutoff in thousandths (500 is 0.5). `None` for an opaque surface.
    pub alpha_mask: Option<u16>,
    /// The material's scalar factors, when the file gives them (glTF does). `None` takes the
    /// defaults that go with the maps (see [`MaterialFactors::for_maps`]).
    pub factors: Option<MaterialFactors>,
}

impl Submesh {
    /// The material to draw this submesh with: its found maps, with defaults for anything
    /// missing or unassigned, its alpha mask and its factors.
    pub fn material(&self) -> PbrMaterial {
        let mut material = PbrMaterial::from_maps(self.maps.as_ref());
        material.alpha_mask = self.alpha_mask;
        if let Some(factors) = self.factors {
            material.factors = factors;
        }
        material
    }
}

/// Geometry of one static mesh: vertices, a triangle index list, and its submeshes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mesh {
    pub name: String,
    pub vertices: Vec<Vertex>,
    /// Triangles: three indices per triangle, each into `vertices`.
    pub indices: Vec<u32>,
    /// Consecutive runs of `indices`, one per material. Together they cover all of `indices`.
    pub submeshes: Vec<Submesh>,
}

impl Mesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// The smallest box (min, max) holding every vertex, in the mesh's own space. `None` for a
    /// mesh with no vertices.
    pub fn bounds(&self) -> Option<(glam::Vec3, glam::Vec3)> {
        let mut vertices = self.vertices.iter().map(|v| glam::Vec3::from(v.position));
        let first = vertices.next()?;
        Some(vertices.fold((first, first), |(min, max), p| (min.min(p), max.max(p))))
    }

    /// Checks that the mesh can be drawn: whole triangles, indices in range, and submeshes that
    /// cover the index list exactly, in order. Returns a description of the first problem.
    pub fn validate(&self) -> Result<(), String> {
        if self.indices.len() % 3 != 0 {
            return Err(format!("{} indices is not a whole number of triangles", self.indices.len()));
        }
        let count = self.vertices.len();
        if let Some(bad) = self.indices.iter().find(|&&i| i as usize >= count) {
            return Err(format!("index {bad} is outside the {count} vertices"));
        }
        let mut expected_start = 0u32;
        for sub in &self.submeshes {
            if sub.first_index != expected_start {
                return Err(format!("submesh starts at {}, expected {expected_start}", sub.first_index));
            }
            expected_start = expected_start
                .checked_add(sub.index_count)
                .ok_or_else(|| "submesh index counts overflow".to_string())?;
        }
        if expected_start as usize != self.indices.len() {
            return Err(format!(
                "submeshes cover {expected_start} indices, the mesh has {}",
                self.indices.len()
            ));
        }
        Ok(())
    }
}
