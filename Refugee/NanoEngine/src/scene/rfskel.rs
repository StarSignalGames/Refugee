//! Reader for the `.rfskel` format written by the Blender exporter (BlenderXPort): one skinned
//! mesh with its skeleton and animations. The layout is documented in
//! `BlenderXPort/addons/refugee_xport/skeletal.py`; keep the two in step.
//!
//! Like the `.rfmesh` reader, every read is bounds-checked and every count is checked against the
//! bytes actually present, so a damaged file returns an error and never panics.

use std::fmt;
use std::path::Path;
use std::rc::Rc;

use glam::{Mat4, Quat, Vec3};

use super::graph::{NodeId, SceneGraph, Transform};
use super::mesh::{Mesh, Submesh, Vertex};
use super::skeletal::{AnimationClip, Bone, BonePose, SkeletalMeshComponent, SkinnedMesh, Skeleton};
use super::textures::{self, MaterialFactors};

const MAGIC: &[u8; 4] = b"RFSK";
/// Version 2 adds ten material factors after each submesh's index count (as .rfmesh), version 3 the alpha cutoff of a cut-out
/// after them (0: opaque); version 1 has neither.
const FORMAT_VERSION: u32 = 3;
const FORMAT_VERSION_NO_CUTOUT: u32 = 2;
const FORMAT_VERSION_NO_FACTORS: u32 = 1;
const NO_PARENT: i32 = -1;
/// Bytes per vertex: 8 f32 (position, normal, uv), 4 u16 joints, 4 f32 weights.
const VERTEX_BYTES: usize = 8 * 4 + 4 * 2 + 4 * 4;
const POSE_FLOATS: usize = 10;

/// A loaded `.rfskel` file: the object's name, its transform, and the skinned mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct RfSkel {
    pub name: String,
    /// The object's world transform in the file (relative to its parent once instantiated).
    pub transform: Mat4,
    pub skinned: SkinnedMesh,
}

#[derive(Debug)]
pub enum RfSkelError {
    Io(std::io::Error),
    Format(String),
}

impl fmt::Display for RfSkelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RfSkelError::Io(e) => write!(f, "cannot read .rfskel: {e}"),
            RfSkelError::Format(msg) => write!(f, "invalid .rfskel: {msg}"),
        }
    }
}

impl std::error::Error for RfSkelError {}

impl From<std::io::Error> for RfSkelError {
    fn from(e: std::io::Error) -> Self {
        RfSkelError::Io(e)
    }
}

fn bad(message: impl Into<String>) -> RfSkelError {
    RfSkelError::Format(message.into())
}

/// Reads a `.rfskel` file from disk. Texture paths are relative to the file's folder, so each
/// submesh's other maps are looked for there.
pub fn load(path: impl AsRef<Path>) -> Result<RfSkel, RfSkelError> {
    let path = path.as_ref();
    let (header, mut mesh, rest) = parse_parts(&std::fs::read(path)?)?;
    let folder = path.parent().unwrap_or(Path::new(""));
    for sub in mesh.submeshes.iter_mut().filter(|s| !s.texture.is_empty()) {
        sub.maps = Some(textures::find_maps(&folder.join(&sub.texture)));
    }
    Ok(assemble(header, mesh, rest))
}

/// Parses `.rfskel` bytes.
pub fn parse(bytes: &[u8]) -> Result<RfSkel, RfSkelError> {
    let (header, mesh, rest) = parse_parts(bytes)?;
    Ok(assemble(header, mesh, rest))
}

/// Adds the skinned mesh to `scene` as one node (under `parent`, or at the top level) with its
/// transform and a [`SkeletalMeshComponent`] playing its first clip. Returns the node, or `None`
/// if `parent` is not a live node.
pub fn instantiate(scene: &mut SceneGraph, file: RfSkel, parent: Option<NodeId>) -> Option<NodeId> {
    let id = scene.add(file.name, parent)?;
    let node = scene.get_mut(id)?;
    node.transform = Transform::from_matrix(file.transform);
    node.add_component(SkeletalMeshComponent::new(Rc::new(file.skinned)));
    Some(id)
}

struct Header {
    name: String,
    transform: Mat4,
}

struct Rest {
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    skeleton: Skeleton,
    clips: Vec<AnimationClip>,
}

fn assemble(header: Header, mesh: Mesh, rest: Rest) -> RfSkel {
    RfSkel {
        name: header.name.clone(),
        transform: header.transform,
        skinned: SkinnedMesh {
            name: header.name,
            mesh: Rc::new(mesh),
            joints: rest.joints,
            weights: rest.weights,
            skeleton: rest.skeleton,
            clips: rest.clips,
        },
    }
}

fn parse_parts(bytes: &[u8]) -> Result<(Header, Mesh, Rest), RfSkelError> {
    let mut r = Reader { data: bytes, pos: 0 };
    if r.take(4)? != MAGIC {
        return Err(bad("bad magic, not an RFSK file"));
    }
    let version = r.u32()?;
    if !(FORMAT_VERSION_NO_FACTORS..=FORMAT_VERSION).contains(&version) {
        return Err(bad(format!("unsupported version {version}")));
    }
    let name = r.string()?;
    let transform = r.matrix()?;

    let bone_count = r.u32()? as usize;
    if bone_count == 0 {
        return Err(bad("the skeleton has no bones"));
    }
    let mut bones = Vec::new();
    for index in 0..bone_count {
        let bone_name = r.string()?;
        let parent = r.i32()?;
        let parent = if parent == NO_PARENT {
            None
        } else {
            Some(
                usize::try_from(parent)
                    .ok()
                    .filter(|&p| p < index)
                    .ok_or_else(|| bad(format!("bone {index} ({bone_name:?}) has parent {parent}, which is not an earlier bone")))?,
            )
        };
        let inverse_bind = r.matrix()?;
        let rest = r.pose()?;
        bones.push(Bone { name: bone_name, parent, inverse_bind, rest });
    }

    let submesh_count = r.u32()? as usize;
    let mut submeshes = Vec::new();
    let mut first = 0u32;
    for _ in 0..submesh_count {
        let texture = r.string()?;
        let index_count = r.u32()?;
        // base colour rgba, emission rgb, emission strength, metallic, roughness.
        let factors = if version >= FORMAT_VERSION_NO_CUTOUT {
            let mut f = [0.0f32; 10];
            for value in &mut f {
                *value = r.f32()?;
            }
            Some(MaterialFactors {
                base_color: [f[0], f[1], f[2], f[3]],
                emissive: [f[4], f[5], f[6]],
                emissive_strength: f[7],
                metallic: f[8],
                roughness: f[9],
                transmission: 0.0,
            })
        } else {
            None
        };
        let cutoff = if version >= FORMAT_VERSION { r.f32()? } else { 0.0 };
        let alpha_mask = (cutoff > 0.0).then(|| (cutoff.min(1.0) * 1000.0).round() as u16);
        submeshes.push(Submesh { texture, first_index: first, index_count, maps: None, alpha_mask, factors });
        first = first.saturating_add(index_count);
    }

    let vertex_count = r.u32()? as usize;
    let vertex_data = r.take(vertex_count.checked_mul(VERTEX_BYTES).ok_or_else(|| bad("vertex data overflows"))?)?;
    let mut vertices = Vec::with_capacity(vertex_count);
    let mut joints = Vec::with_capacity(vertex_count);
    let mut weights = Vec::with_capacity(vertex_count);
    for (index, chunk) in vertex_data.chunks_exact(VERTEX_BYTES).enumerate() {
        let f = |i: usize| f32::from_le_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        vertices.push(Vertex { position: [f(0), f(1), f(2)], normal: [f(3), f(4), f(5)], uv: [f(6), f(7)] });
        let j = |i: usize| u16::from_le_bytes([chunk[32 + i * 2], chunk[33 + i * 2]]);
        let vertex_joints = [j(0), j(1), j(2), j(3)];
        if let Some(bad_joint) = vertex_joints.iter().find(|&&b| b as usize >= bone_count) {
            return Err(bad(format!("vertex {index} refers to bone {bad_joint}, but there are {bone_count}")));
        }
        let w = |i: usize| {
            let o = 40 + i * 4;
            f32::from_le_bytes([chunk[o], chunk[o + 1], chunk[o + 2], chunk[o + 3]])
        };
        let vertex_weights = [w(0), w(1), w(2), w(3)];
        let total: f32 = vertex_weights.iter().sum();
        if !(total - 1.0).abs().le(&1e-2) || vertex_weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(bad(format!("vertex {index}: weights must be positive and add up to 1 (they add up to {total})")));
        }
        joints.push(vertex_joints);
        weights.push(vertex_weights);
    }

    let index_count = r.u32()? as usize;
    let index_data = r.take(index_count.checked_mul(4).ok_or_else(|| bad("index data overflows"))?)?;
    let indices: Vec<u32> = index_data.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

    let mesh = Mesh { name: name.clone(), vertices, indices, submeshes };
    mesh.validate().map_err(|e| bad(format!("mesh: {e}")))?;

    let clip_count = r.u32()? as usize;
    let mut clips: Vec<AnimationClip> = Vec::new();
    for _ in 0..clip_count {
        let clip_name = r.string()?;
        let frame_rate = r.f32()?;
        let frame_count = r.u32()? as usize;
        if frame_count == 0 || !(frame_rate > 0.0 && frame_rate.is_finite()) {
            return Err(bad(format!("animation {clip_name:?} needs at least one frame and a positive frame rate")));
        }
        if clips.iter().any(|c| c.name == clip_name) {
            return Err(bad(format!("animation name {clip_name:?} is used twice")));
        }
        let pose_count = frame_count.checked_mul(bone_count).ok_or_else(|| bad("animation size overflows"))?;
        // Check the size up front, so a bad count cannot make us allocate without limit.
        if pose_count.checked_mul(POSE_FLOATS * 4).is_none_or(|n| n > r.remaining()) {
            return Err(bad("file ends early"));
        }
        let mut poses = Vec::with_capacity(pose_count);
        for _ in 0..pose_count {
            poses.push(r.pose()?);
        }
        clips.push(AnimationClip { name: clip_name, frame_rate, frame_count, poses });
    }
    if r.pos != bytes.len() {
        return Err(bad(format!("{} unexpected bytes after the last animation", bytes.len() - r.pos)));
    }
    Ok((Header { name, transform }, mesh, Rest { joints, weights, skeleton: Skeleton { bones }, clips }))
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], RfSkelError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len()).ok_or_else(|| bad("file ends early"))?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, RfSkelError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, RfSkelError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, RfSkelError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Result<String, RfSkelError> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| bad("a name is not valid UTF-8"))
    }

    /// A row-major 4x4 matrix (as the file stores it), returned in glam's column order.
    fn matrix(&mut self) -> Result<Mat4, RfSkelError> {
        let mut m = [0.0f32; 16];
        for value in m.iter_mut() {
            *value = self.f32()?;
        }
        Ok(Mat4::from_cols_array(&m).transpose())
    }

    /// Translation xyz, rotation xyzw, scale xyz.
    fn pose(&mut self) -> Result<BonePose, RfSkelError> {
        let mut v = [0.0f32; POSE_FLOATS];
        for value in v.iter_mut() {
            *value = self.f32()?;
        }
        Ok(BonePose {
            translation: Vec3::new(v[0], v[1], v[2]),
            rotation: Quat::from_xyzw(v[3], v[4], v[5], v[6]).normalize(),
            scale: Vec3::new(v[7], v[8], v[9]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes the documented layout, so tests can make valid and broken input.
    #[derive(Default)]
    struct Writer(Vec<u8>);

    impl Writer {
        fn u32(&mut self, v: u32) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn i32(&mut self, v: i32) -> &mut Self {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn f32s(&mut self, v: &[f32]) -> &mut Self {
            for x in v {
                self.0.extend_from_slice(&x.to_le_bytes());
            }
            self
        }
        fn u16s(&mut self, v: &[u16]) -> &mut Self {
            for x in v {
                self.0.extend_from_slice(&x.to_le_bytes());
            }
            self
        }
        fn string(&mut self, s: &str) -> &mut Self {
            self.u32(s.len() as u32);
            self.0.extend_from_slice(s.as_bytes());
            self
        }
    }

    const IDENTITY: [f32; 16] = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.];
    const REST: [f32; 10] = [0., 0., 0., 0., 0., 0., 1., 1., 1., 1.];

    /// One bone, one triangle, one two-frame clip.
    fn file() -> Vec<u8> {
        let mut w = Writer::default();
        w.0.extend_from_slice(MAGIC);
        w.u32(FORMAT_VERSION).string("Thing").f32s(&IDENTITY);
        w.u32(1).string("root").i32(NO_PARENT).f32s(&IDENTITY).f32s(&REST);
        w.u32(1).string("skin.png").u32(3).f32s(&[0.5, 0.4, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.7]).f32s(&[0.5]);
        w.u32(3);
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            w.f32s(&p).f32s(&[0.0, 0.0, 1.0, 0.0, 0.0]).u16s(&[0, 0, 0, 0]).f32s(&[1.0, 0.0, 0.0, 0.0]);
        }
        w.u32(3).u32(0).u32(1).u32(2);
        w.u32(1).string("Spin").f32s(&[10.0]).u32(2).f32s(&REST).f32s(&[0., 0., 0., 0., 0., 1., 0., 1., 1., 1.]);
        w.0
    }

    #[test]
    fn reads_a_valid_file() {
        let skel = parse(&file()).expect("valid");
        assert_eq!(skel.name, "Thing");
        assert_eq!(skel.skinned.skeleton.bones.len(), 1);
        assert_eq!(skel.skinned.mesh.submeshes[0].factors.as_ref().map(|f| f.roughness), Some(0.7));
        assert_eq!(skel.skinned.mesh.submeshes[0].alpha_mask, Some(500));
        assert_eq!(skel.skinned.mesh.vertices.len(), 3);
        assert_eq!(skel.skinned.clips[0].name, "Spin");
        assert_eq!(skel.skinned.clips[0].frame_count, 2);
        assert!((skel.skinned.clips[0].duration() - 0.1).abs() < 1e-6);
    }

    #[test]
    fn rejects_truncated_and_padded_files() {
        let bytes = file();
        for cut in [3, 20, bytes.len() / 2, bytes.len() - 1] {
            assert!(parse(&bytes[..cut]).is_err(), "cut at {cut}");
        }
        let mut padded = bytes.clone();
        padded.push(0);
        assert!(parse(&padded).is_err());
    }

    #[test]
    fn rejects_a_joint_outside_the_skeleton() {
        let mut bytes = file();
        // The first vertex's first joint sits after the header, bone and submesh records.
        let first_vertex = 4 + 4 + (4 + 5) + 64 + 4 + (4 + 4) + 4 + 64 + 40 + 4 + (4 + 8) + 4 + 40 + 4 + 4;
        bytes[first_vertex + 32] = 9;
        assert!(parse(&bytes).is_err());
    }

    /// The character the Blender exporter wrote for the skeletal test, if it is there.
    fn hero() -> Option<RfSkel> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../RefugeeLab/assets/skeletaltest/hero.rfskel");
        std::path::Path::new(path).exists().then(|| load(path).expect("the exported hero loads"))
    }

    #[test]
    fn the_exported_hero_rests_in_its_bind_pose() {
        let Some(hero) = hero() else { return };
        let skinned = &hero.skinned;
        assert_eq!(skinned.skeleton.bones.len(), 13);
        assert_eq!(skinned.clips.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["Idle", "Walk", "Wave"]);
        // The rest pose must leave every vertex where it is: the exporter's inverse bind matrices
        // and rest transforms agree.
        let mut palette = Vec::new();
        skinned.skeleton.palette(&skinned.skeleton.rest_poses(), &mut palette);
        for (bone, m) in skinned.skeleton.bones.iter().zip(&palette) {
            assert!(m.abs_diff_eq(Mat4::IDENTITY, 1e-4), "bone {} is not at rest: {m:?}", bone.name);
        }
    }

    #[test]
    fn the_exported_idle_lowers_the_arms() {
        let Some(hero) = hero() else { return };
        let skinned = &hero.skinned;
        let idle = &skinned.clips[skinned.clip_index("Idle").unwrap()];
        let mut poses = Vec::new();
        idle.sample(0.0, skinned.skeleton.bones.len(), &mut poses);
        let mut palette = Vec::new();
        skinned.skeleton.palette(&poses, &mut palette);
        // Idle lowers the arm 70 degrees about the shoulder (0.19, 0, 1.47), so the left hand's
        // tip (0.72, 0, 1.47 in Blender's space, 0.53 from the shoulder) swings down by the hip.
        let forearm = skinned.skeleton.bones.iter().position(|b| b.name == "forearm.L").unwrap();
        let hand = palette[forearm].transform_point3(Vec3::new(0.72, 0.0, 1.47));
        let angle = 70f32.to_radians();
        let expected = Vec3::new(0.19 + 0.53 * angle.cos(), 0.0, 1.47 - 0.53 * angle.sin());
        assert!((hand - expected).length() < 1e-3, "{hand:?}, expected {expected:?}");
    }
}
