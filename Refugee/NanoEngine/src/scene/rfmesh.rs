//! Reader for the `.rfmesh` format written by the Blender exporter (BlenderXPort). The layout
//! is documented in `BlenderXPort/addons/refugee_xport/format.py`; keep the two in step.
//!
//! Every read is bounds-checked and every count is checked against the bytes actually present,
//! so a damaged or hostile file returns an error and never panics or allocates without limit.

use std::fmt;
use std::path::Path;

use std::rc::Rc;

use glam::Mat4;

use super::components::StaticMeshComponent;
use super::graph::{NodeId, SceneGraph, Transform};
use super::mesh::{Mesh, Submesh, Vertex};
use super::textures::{self, MaterialFactors};

const MAGIC: &[u8; 4] = b"RFMS";
/// Version 2 adds ten material factors after each submesh's index count (version 1 has none); version 3 adds the alpha cutoff
/// after them (a cut-out surface; 0 for opaque).
const FORMAT_VERSION: u32 = 3;
const FORMAT_VERSION_FACTORS: u32 = 2;
const FORMAT_VERSION_NO_FACTORS: u32 = 1;
const FACTOR_FLOATS: usize = 10;
const NO_PARENT: i32 = -1;
const FLOATS_PER_VERTEX: usize = 8;

/// One mesh node from a file: its name, where it sits in the file's hierarchy, its transform
/// relative to that parent, and its geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct RfMeshNode {
    pub name: String,
    /// Index of the parent in the same file's node list, always smaller than this node's own
    /// index (the exporter writes parents first). `None` for a root.
    pub parent: Option<usize>,
    /// Transform relative to the parent (or to the world, for a root).
    pub transform: Mat4,
    /// The geometry. Nodes that share a mesh share this `Rc` (a glTF mesh placed many times is one
    /// mesh drawn many times, which the renderer draws instanced).
    pub mesh: Rc<Mesh>,
}

#[derive(Debug)]
pub enum RfMeshError {
    Io(std::io::Error),
    Format(String),
}

impl fmt::Display for RfMeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RfMeshError::Io(e) => write!(f, "cannot read .rfmesh: {e}"),
            RfMeshError::Format(msg) => write!(f, "invalid .rfmesh: {msg}"),
        }
    }
}

impl std::error::Error for RfMeshError {}

impl From<std::io::Error> for RfMeshError {
    fn from(e: std::io::Error) -> Self {
        RfMeshError::Io(e)
    }
}

/// Reads a `.rfmesh` file from disk. Texture paths in the file are relative to the file's
/// folder, so each submesh's other maps are looked for there (see [`textures`](super::textures)).
pub fn load(path: impl AsRef<Path>) -> Result<Vec<RfMeshNode>, RfMeshError> {
    let path = path.as_ref();
    let mut nodes = parse(&std::fs::read(path)?)?;
    let folder = path.parent().unwrap_or(Path::new(""));
    for node in nodes.iter_mut() {
        // Parsing gave each node its own mesh, so it is unshared here and can be changed.
        let mesh = Rc::make_mut(&mut node.mesh);
        for sub in mesh.submeshes.iter_mut().filter(|s| !s.texture.is_empty()) {
            sub.maps = Some(textures::find_maps(&folder.join(&sub.texture)));
        }
    }
    Ok(nodes)
}

/// Parses `.rfmesh` bytes.
pub fn parse(bytes: &[u8]) -> Result<Vec<RfMeshNode>, RfMeshError> {
    let mut r = Reader { data: bytes, pos: 0 };
    let magic = r.take(4)?;
    if magic != MAGIC {
        return Err(RfMeshError::Format("bad magic, not an RFMS file".into()));
    }
    let version = r.u32()?;
    if version != FORMAT_VERSION && version != FORMAT_VERSION_FACTORS && version != FORMAT_VERSION_NO_FACTORS {
        return Err(RfMeshError::Format(format!("unsupported version {version}")));
    }
    let has_factors = version >= FORMAT_VERSION_FACTORS;
    let has_cutoff = version >= FORMAT_VERSION;
    let count = r.u32()? as usize;

    let mut nodes: Vec<RfMeshNode> = Vec::new();
    for index in 0..count {
        let name = r.string()?;
        let parent = r.i32()?;
        let parent = if parent == NO_PARENT {
            None
        } else {
            let p = usize::try_from(parent).ok().filter(|&p| p < index).ok_or_else(|| {
                RfMeshError::Format(format!("mesh {index} ({name:?}) has parent {parent}, which is not an earlier mesh"))
            })?;
            Some(p)
        };

        let mut m = [0.0f32; 16];
        for value in m.iter_mut() {
            *value = r.f32()?;
        }
        // The file stores rows (row-major); glam wants columns, so transpose after loading.
        let transform = Mat4::from_cols_array(&m).transpose();

        let submesh_count = r.u32()? as usize;
        let mut submeshes_raw = Vec::new();
        for _ in 0..submesh_count {
            let texture = r.string()?;
            let index_count = r.u32()?;
            let factors = if has_factors { Some(read_factors(&mut r)?) } else { None };
            let cutoff = if has_cutoff { r.f32()? } else { 0.0 };
            let alpha_mask = (cutoff > 0.0).then(|| (cutoff.clamp(0.0, 1.0) * 1000.0).round() as u16);
            submeshes_raw.push((texture, index_count, factors, alpha_mask));
        }

        let vertex_count = r.u32()? as usize;
        let vertex_floats = vertex_count
            .checked_mul(FLOATS_PER_VERTEX)
            .ok_or_else(|| RfMeshError::Format("vertex count overflows".into()))?;
        let vertex_bytes = r.take(vertex_floats.checked_mul(4).ok_or_else(|| RfMeshError::Format("vertex data overflows".into()))?)?;
        let vertices: Vec<Vertex> = vertex_bytes
            .chunks_exact(FLOATS_PER_VERTEX * 4)
            .map(|chunk| {
                let f = |i: usize| f32::from_le_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
                Vertex {
                    position: [f(0), f(1), f(2)],
                    normal: [f(3), f(4), f(5)],
                    uv: [f(6), f(7)],
                }
            })
            .collect();

        let index_count = r.u32()? as usize;
        let index_bytes = r.take(index_count.checked_mul(4).ok_or_else(|| RfMeshError::Format("index data overflows".into()))?)?;
        let indices: Vec<u32> = index_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let mut first = 0u32;
        let submeshes = submeshes_raw
            .into_iter()
            .map(|(texture, index_count, factors, alpha_mask)| {
                let sub = Submesh { texture, first_index: first, index_count, maps: None, alpha_mask, factors };
                first = first.saturating_add(index_count);
                sub
            })
            .collect();

        let mesh = Mesh { name: name.clone(), vertices, indices, submeshes };
        mesh.validate().map_err(|e| RfMeshError::Format(format!("mesh {index} ({name:?}): {e}")))?;
        nodes.push(RfMeshNode { name, parent, transform, mesh: Rc::new(mesh) });
    }
    if r.pos != bytes.len() {
        return Err(RfMeshError::Format(format!("{} unexpected bytes after the last mesh", bytes.len() - r.pos)));
    }
    Ok(nodes)
}

/// Adds the nodes of a loaded file to `scene`, keeping the file's hierarchy. Roots go under
/// `parent` (or to the top level for `None`). Each node gets its transform and a
/// [`StaticMeshComponent`]. Returns the new ids in file order, or `None` if `parent` is not a
/// live node.
pub fn instantiate(scene: &mut SceneGraph, nodes: Vec<RfMeshNode>, parent: Option<NodeId>) -> Option<Vec<NodeId>> {
    if let Some(p) = parent {
        scene.get(p)?;
    }
    let mut ids: Vec<NodeId> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let RfMeshNode { name, parent: file_parent, transform, mesh } = node;
        let scene_parent = match file_parent {
            Some(index) => Some(*ids.get(index)?),
            None => parent,
        };
        let id = scene.add(name, scene_parent)?;
        let graph_node = scene.get_mut(id)?;
        graph_node.transform = Transform::from_matrix(transform);
        graph_node.add_component(StaticMeshComponent::new(mesh));
        ids.push(id);
    }
    Some(ids)
}

/// The ten factor floats of a version 2 submesh: base colour rgba, emission rgb, emission strength,
/// metallic, roughness (the order `format.py` writes them in).
fn read_factors(r: &mut Reader<'_>) -> Result<MaterialFactors, RfMeshError> {
    let mut f = [0.0f32; FACTOR_FLOATS];
    for value in f.iter_mut() {
        *value = r.f32()?;
    }
    Ok(MaterialFactors {
        base_color: [f[0], f[1], f[2], f[3]],
        emissive: [f[4], f[5], f[6]],
        emissive_strength: f[7],
        metallic: f[8],
        roughness: f[9],
        transmission: 0.0,
    })
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], RfMeshError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len());
        match end {
            Some(end) => {
                let slice = &self.data[self.pos..end];
                self.pos = end;
                Ok(slice)
            }
            None => Err(RfMeshError::Format("file ends early".into())),
        }
    }

    fn u32(&mut self) -> Result<u32, RfMeshError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, RfMeshError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, RfMeshError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Result<String, RfMeshError> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| RfMeshError::Format("a name is not valid UTF-8".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The factors `triangle` writes: base colour rgba, emission rgb, emission strength, metallic, roughness.
    const FACTORS: [f32; FACTOR_FLOATS] = [0.8, 0.2, 0.1, 1.0, 0.0, 0.5, 1.0, 2.0, 1.0, 0.25];

    /// Builds a file in the documented layout, so tests can make valid and broken input.
    struct Writer(Vec<u8>);

    impl Writer {
        fn new(count: u32) -> Self {
            let mut w = Writer(Vec::new());
            w.0.extend_from_slice(b"RFMS");
            w.u32(FORMAT_VERSION);
            w.u32(count);
            w
        }
        fn u32(&mut self, v: u32) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn i32(&mut self, v: i32) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn f32(&mut self, v: f32) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn string(&mut self, s: &str) -> &mut Self {
            self.u32(s.len() as u32);
            self.0.extend_from_slice(s.as_bytes());
            self
        }
    }

    /// One triangle named `name`, at `translation`, with one submesh using `texture`.
    fn triangle(w: &mut Writer, name: &str, parent: i32, translation: [f32; 3], texture: &str) {
        w.string(name).i32(parent);
        // Row-major 4x4: translation in the last column, indices 3, 7, 11.
        let m = [
            1.0, 0.0, 0.0, translation[0],
            0.0, 1.0, 0.0, translation[1],
            0.0, 0.0, 1.0, translation[2],
            0.0, 0.0, 0.0, 1.0,
        ];
        for v in m {
            w.f32(v);
        }
        w.u32(1).string(texture).u32(3);
        for v in FACTORS {
            w.f32(v);
        }
        w.f32(0.5); // alpha cutoff (version 3)
        w.u32(3);
        let verts = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        ];
        for v in verts.iter().flatten() {
            w.f32(*v);
        }
        w.u32(3).u32(0).u32(1).u32(2);
    }

    #[test]
    fn reads_names_hierarchy_transforms_and_geometry() {
        let mut w = Writer::new(2);
        triangle(&mut w, "Crate", NO_PARENT, [1.0, 2.0, 3.0], "brick.png");
        triangle(&mut w, "Ball", 0, [-1.0, -2.0, -1.0], "");
        let nodes = parse(&w.0).expect("valid file");

        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].name, "Crate");
        assert_eq!(nodes[0].parent, None);
        assert_eq!(nodes[1].parent, Some(0));
        let t = nodes[0].transform.w_axis.truncate();
        assert_eq!((t.x, t.y, t.z), (1.0, 2.0, 3.0));
        assert_eq!(nodes[0].mesh.vertices.len(), 3);
        assert_eq!(nodes[0].mesh.indices, vec![0, 1, 2]);
        let sub = &nodes[0].mesh.submeshes[0];
        assert_eq!((sub.texture.as_str(), sub.first_index, sub.index_count), ("brick.png", 0, 3));
        let f = sub.factors.as_ref().expect("version 2 carries factors");
        assert_eq!(f.base_color, [0.8, 0.2, 0.1, 1.0]);
        assert_eq!(f.emissive, [0.0, 0.5, 1.0]);
        assert_eq!((f.emissive_strength, f.metallic, f.roughness), (2.0, 1.0, 0.25));
        assert_eq!(nodes[1].mesh.submeshes[0].texture, "");
        assert_eq!(nodes[0].mesh.vertices[1].position, [1.0, 0.0, 0.0]);
        assert_eq!(nodes[0].mesh.vertices[2].uv, [0.0, 1.0]);
    }

    #[test]
    fn rejects_bad_magic_version_and_truncation() {
        assert!(matches!(parse(b"NOPE\0\0\0\0\0\0\0\0"), Err(RfMeshError::Format(_))));
        let mut w = Writer::new(0);
        w.0[4] = 9; // version 9
        assert!(matches!(parse(&w.0), Err(RfMeshError::Format(_))));

        let mut w = Writer::new(1);
        triangle(&mut w, "A", NO_PARENT, [0.0; 3], "");
        assert!(parse(&w.0[..w.0.len() - 2]).is_err());
    }

    #[test]
    fn rejects_a_parent_that_is_not_earlier() {
        let mut w = Writer::new(1);
        triangle(&mut w, "Lonely", 0, [0.0; 3], ""); // parent 0 is itself
        assert!(parse(&w.0).is_err());
    }

    #[test]
    fn rejects_out_of_range_indices_and_bad_submesh_totals() {
        // Index 7 with only 3 vertices.
        let mut w = Writer::new(1);
        w.string("Bad").i32(NO_PARENT);
        for _ in 0..16 {
            w.f32(0.0);
        }
        w.u32(1).string("").u32(3);
        for _ in 0..FACTOR_FLOATS {
            w.f32(0.0);
        }
        w.u32(3);
        for _ in 0..24 {
            w.f32(0.0);
        }
        w.u32(3).u32(0).u32(1).u32(7);
        assert!(parse(&w.0).is_err());

        // Submesh claims 6 indices, mesh has 3.
        let mut w = Writer::new(1);
        w.string("Bad").i32(NO_PARENT);
        for _ in 0..16 {
            w.f32(0.0);
        }
        w.u32(1).string("").u32(6);
        for _ in 0..FACTOR_FLOATS {
            w.f32(0.0);
        }
        w.u32(3);
        for _ in 0..24 {
            w.f32(0.0);
        }
        w.u32(3).u32(0).u32(1).u32(2);
        assert!(parse(&w.0).is_err());
    }

    #[test]
    fn a_huge_count_fails_cleanly_without_allocating() {
        let mut w = Writer::new(1);
        w.string("Huge").i32(NO_PARENT);
        for _ in 0..16 {
            w.f32(0.0);
        }
        w.u32(0).u32(u32::MAX); // no submeshes, then an absurd vertex count
        assert!(parse(&w.0).is_err());
    }

    #[test]
    fn version_1_files_have_no_factors() {
        let mut w = Writer::new(1);
        w.0[4] = 1; // version 1: no factors after each submesh's index count
        w.string("Old").i32(NO_PARENT);
        for _ in 0..16 {
            w.f32(0.0);
        }
        w.u32(1).string("").u32(3);
        w.u32(3);
        for _ in 0..24 {
            w.f32(0.0);
        }
        w.u32(3).u32(0).u32(1).u32(2);
        let nodes = parse(&w.0).expect("a version 1 file");
        assert!(nodes[0].mesh.submeshes[0].factors.is_none());
    }

    #[test]
    fn version_3_carries_the_alpha_cutoff() {
        let mut w = Writer::new(1);
        triangle(&mut w, "Leaf", NO_PARENT, [0.0; 3], "");
        let nodes = parse(&w.0).expect("a version 3 file");
        assert_eq!(nodes[0].mesh.submeshes[0].alpha_mask, Some(500));
    }

    #[test]
    fn reads_the_file_the_blender_exporter_wrote() {
        // The early test export from Blender (crate and floor, textures beside the file).
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../RefugeeLab/assets/earlytest/test_scene.rfmesh");
        let Ok(nodes) = load(path) else {
            eprintln!("skipping: {path} not present");
            return;
        };
        let names: Vec<&str> = nodes.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names, ["Cube", "Floor"]);
        assert_eq!(nodes[0].mesh.vertices.len(), 24);
        assert_eq!(nodes[0].mesh.triangle_count(), 12);
        assert_eq!(nodes[0].mesh.submeshes[0].texture, "Steel_Brushed_BaseColor.png");
        assert_eq!(nodes[1].mesh.submeshes[0].texture, "Floor_Concrete_BaseColor.png");
    }

    #[test]
    fn instantiates_the_hierarchy_into_a_scene_graph() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../RefugeeLab/assets/earlytest/test_scene.rfmesh");
        let Ok(nodes) = load(path) else {
            eprintln!("skipping: {path} not present");
            return;
        };
        let mut scene = SceneGraph::new();
        let ids = instantiate(&mut scene, nodes, None).expect("no parent needed");
        assert_eq!(ids.len(), 2);
        assert_eq!(scene.len(), 2);
        assert_eq!(scene.get(ids[0]).unwrap().name, "Cube");
        assert!(scene.get(ids[0]).unwrap().components().iter().any(|c| c.name() == "StaticMesh"));
        scene.update(0.0);
        // The test scene puts the cube at (0, 0, 1) in Blender; its world origin must match.
        let at = scene.get(ids[0]).unwrap().world().transform_point3(glam::Vec3::ZERO);
        assert!((at - glam::Vec3::new(0.0, 0.0, 1.0)).length() < 1e-3, "{at:?}");
    }

    #[test]
    fn load_attaches_the_other_maps_to_each_submesh() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../RefugeeLab/assets/earlytest/test_scene.rfmesh");
        let Ok(nodes) = load(path) else {
            eprintln!("skipping: {path} not present");
            return;
        };
        let cube = &nodes[0].mesh.submeshes[0];
        let maps = cube.maps.as_ref().expect("cube has a colour texture");
        assert!(maps.is_complete());
        let floor = nodes[1].mesh.submeshes[0].maps.as_ref().expect("floor has a colour texture");
        assert!(floor.is_complete());
        // parse() alone does not look at the disk.
        let bytes = std::fs::read(path).unwrap();
        assert!(parse(&bytes).unwrap()[0].mesh.submeshes[0].maps.is_none());
    }
}
