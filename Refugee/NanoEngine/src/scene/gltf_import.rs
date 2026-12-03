//! Imports a glTF 2.0 scene (`.gltf` with its files beside it, or a `.glb`) into the same node
//! list a `.rfmesh` file gives ([`RfMeshNode`]), so [`rfmesh::instantiate`] puts it in a scene.
//!
//! - Every glTF node that has a mesh becomes one node, with its world transform (nodes without a
//!   mesh only pass their transform down to their children).
//! - A glTF mesh's primitives become the submeshes of one [`Mesh`]: one per primitive, each with
//!   its material's maps (base colour, normal, occlusion, and roughness and metallic).
//! - glTF keeps roughness (green) and metallic (blue) in one texture, but the engine wants a
//!   texture each. On first import they are split into `refugee_cache/` beside the glTF file, and
//!   used from there on later imports.
//!
//! - Material factors (colour, opacity, emission, metallic, roughness) and alpha cut-outs are kept.
//!
//! Not imported: skins and animations, cameras and lights, vertex colours, texture transforms.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use glam::{Mat4, Vec3};

use super::mesh::{Mesh, Submesh, Vertex};
use super::rfmesh::{RfMeshError, RfMeshNode};
use super::textures::{MaterialFactors, PbrMaps};

/// Where the split roughness and metallic textures go, beside the glTF file.
const CACHE_FOLDER: &str = "refugee_cache";

/// Reads the glTF file at `path`. See the module docs for what comes across.
pub fn load(path: impl AsRef<Path>) -> Result<Vec<RfMeshNode>, RfMeshError> {
    let path = path.as_ref();
    let folder = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let gltf = gltf::Gltf::open(path).map_err(|e| RfMeshError::Format(format!("cannot read glTF '{}': {e}", path.display())))?;
    let buffers = gltf::import_buffers(&gltf.document, Some(&folder), gltf.blob.clone())
        .map_err(|e| RfMeshError::Format(format!("cannot read the glTF's buffers: {e}")))?;

    let mut nodes = Vec::new();
    let scene = gltf.document.default_scene().or_else(|| gltf.document.scenes().next());
    let Some(scene) = scene else { return Ok(nodes) };
    // Each glTF mesh is built once, however many nodes place it.
    let mut built: HashMap<usize, Rc<Mesh>> = HashMap::new();
    for root in scene.nodes() {
        visit(&root, Mat4::IDENTITY, &folder, &buffers, &mut built, &mut nodes)?;
    }
    Ok(nodes)
}

/// Adds `node` and its children to `out`, each with its world transform.
fn visit(node: &gltf::Node, parent_world: Mat4, folder: &Path, buffers: &[gltf::buffer::Data], built: &mut HashMap<usize, Rc<Mesh>>, out: &mut Vec<RfMeshNode>) -> Result<(), RfMeshError> {
    let world = parent_world * Mat4::from_cols_array_2d(&node.transform().matrix());
    if let Some(mesh) = node.mesh() {
        let name = node.name().or_else(|| mesh.name()).unwrap_or("glTF mesh").to_string();
        let shared = match built.get(&mesh.index()) {
            Some(shared) => shared.clone(),
            None => {
                let shared = Rc::new(build_mesh(&name, &mesh, folder, buffers)?);
                built.insert(mesh.index(), shared.clone());
                shared
            }
        };
        out.push(RfMeshNode { name, parent: None, transform: world, mesh: shared });
    }
    for child in node.children() {
        visit(&child, world, folder, buffers, built, out)?;
    }
    Ok(())
}

/// One mesh: all its primitives' vertices in one list, a submesh per primitive.
fn build_mesh(name: &str, mesh: &gltf::Mesh, folder: &Path, buffers: &[gltf::buffer::Data]) -> Result<Mesh, RfMeshError> {
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut submeshes: Vec<Submesh> = Vec::new();
    for primitive in mesh.primitives() {
        if primitive.mode() != gltf::mesh::Mode::Triangles {
            continue;
        }
        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
        let Some(positions) = reader.read_positions() else { continue };
        let positions: Vec<[f32; 3]> = positions.collect();
        let normals: Vec<[f32; 3]> = reader.read_normals().map(|n| n.collect()).unwrap_or_default();
        let uvs: Vec<[f32; 2]> = reader.read_tex_coords(0).map(|t| t.into_f32().collect()).unwrap_or_default();
        let base = vertices.len() as u32;
        for (i, position) in positions.iter().enumerate() {
            vertices.push(Vertex {
                position: *position,
                normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            });
        }
        // A primitive without an index list draws its vertices in order.
        let local: Vec<u32> = match reader.read_indices() {
            Some(read) => read.into_u32().collect(),
            None => (0..positions.len() as u32).collect(),
        };
        let first_index = indices.len() as u32;
        indices.extend(local.iter().map(|i| base + i));
        let material = primitive.material();
        let maps = material_maps(&material, folder, buffers)?;
        let factors = Some(material_factors(&material));
        let texture = maps.as_ref().map(|m| m.base_color.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()).unwrap_or_default();
        // A MASK material is a cut-out at its cutoff (0.5 when none is given). OPAQUE and BLEND
        // draw as opaque for now (blending needs sorting, which is not done yet).
        let alpha_mask = match material.alpha_mode() {
            gltf::material::AlphaMode::Mask => Some((material.alpha_cutoff().unwrap_or(0.5) * 1000.0).round().clamp(0.0, 1000.0) as u16),
            _ => None,
        };
        submeshes.push(Submesh { texture, first_index, index_count: local.len() as u32, maps, alpha_mask, factors });
    }
    if vertices.is_empty() {
        return Err(RfMeshError::Format(format!("glTF mesh '{name}' has no triangles")));
    }
    Ok(Mesh { name: name.to_string(), vertices, indices, submeshes })
}

/// The path of the image a texture reads: a file beside the glTF, or an image embedded in the file's
/// buffers (a GLB's textures). An embedded image is written once to the cache folder, named after a hash
/// of its bytes, and read from there like any other texture.
fn image_path(texture: gltf::Texture, folder: &Path, buffers: &[gltf::buffer::Data]) -> Option<PathBuf> {
    match texture.source().source() {
        gltf::image::Source::Uri { uri, .. } if !uri.starts_with("data:") => {
            // A glTF's URIs are percent-encoded.
            Some(folder.join(percent_decode(uri)))
        }
        gltf::image::Source::View { view, mime_type } => {
            let buffer = buffers.get(view.buffer().index())?;
            let bytes = buffer.0.get(view.offset()..view.offset() + view.length())?;
            let extension = match mime_type {
                "image/jpeg" => "jpg",
                _ => "png",
            };
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(bytes, &mut hasher);
            let cache = folder.join(CACHE_FOLDER);
            let path = cache.join(format!("embedded_{:016x}.{extension}", std::hash::Hasher::finish(&hasher)));
            if !path.is_file() {
                std::fs::create_dir_all(&cache).ok()?;
                std::fs::write(&path, bytes).ok()?;
            }
            Some(path)
        }
        _ => None,
    }
}

/// `uri` with its `%XX` escapes turned back into bytes (a file name with a space is `%20`).
fn percent_decode(uri: &str) -> String {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| (b as char).to_digit(16);
        if bytes[i] == b'%' && i + 2 < bytes.len() && let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
            out.push((h * 16 + l) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The factors of `material`: its colour, opacity, emission, metallic and roughness values. The
/// factors are kept as the file gives them (a glTF default is 1, which a missing map keeps).
fn material_factors(material: &gltf::Material) -> MaterialFactors {
    let pbr = material.pbr_metallic_roughness();
    MaterialFactors {
        base_color: pbr.base_color_factor(),
        emissive: material.emissive_factor(),
        emissive_strength: material.emissive_strength().unwrap_or(1.0),
        metallic: pbr.metallic_factor(),
        roughness: pbr.roughness_factor(),
        transmission: material.transmission().map_or(0.0, |t| t.transmission_factor()),
    }
}

/// The maps of `material`. A material with no base colour texture has an empty colour path (its
/// colour is the base colour factor), but its other maps are kept.
fn material_maps(material: &gltf::Material, folder: &Path, buffers: &[gltf::buffer::Data]) -> Result<Option<PbrMaps>, RfMeshError> {
    let pbr = material.pbr_metallic_roughness();
    let base = pbr.base_color_texture().and_then(|info| image_path(info.texture(), folder, buffers)).unwrap_or_default();
    let mut maps = PbrMaps { base_color: base, ..PbrMaps::default() };
    maps.emissive = material.emissive_texture().and_then(|info| image_path(info.texture(), folder, buffers));
    maps.normal = material.normal_texture().and_then(|info| image_path(info.texture(), folder, buffers));
    maps.ambient_occlusion = material.occlusion_texture().and_then(|info| image_path(info.texture(), folder, buffers));
    if let Some(packed) = pbr.metallic_roughness_texture().and_then(|info| image_path(info.texture(), folder, buffers)) {
        let (roughness, metallic) = split_metallic_roughness(&packed, folder)?;
        maps.roughness = Some(roughness);
        maps.metallic = Some(metallic);
    }
    Ok(Some(maps))
}

/// Splits a glTF metallic-roughness texture into a roughness texture (its green channel) and a
/// metallic texture (its blue channel), in the cache folder. Returns their paths.
fn split_metallic_roughness(packed: &Path, folder: &Path) -> Result<(PathBuf, PathBuf), RfMeshError> {
    let stem = packed.file_stem().and_then(|s| s.to_str()).unwrap_or("texture");
    let cache = folder.join(CACHE_FOLDER);
    let roughness = cache.join(format!("{stem}_roughness.png"));
    let metallic = cache.join(format!("{stem}_metallic.png"));
    if roughness.exists() && metallic.exists() {
        return Ok((roughness, metallic));
    }
    std::fs::create_dir_all(&cache)?;
    let image = image::open(packed)
        .map_err(|e| RfMeshError::Format(format!("cannot read texture '{}': {e}", packed.display())))?
        .into_rgba8();
    let (width, height) = image.dimensions();
    let channel = |index: usize| -> Vec<u8> { image.as_raw().chunks_exact(4).map(|px| px[index]).collect() };
    for (path, data) in [(&roughness, channel(1)), (&metallic, channel(2))] {
        image::GrayImage::from_raw(width, height, data)
            .ok_or_else(|| RfMeshError::Format("texture size mismatch".into()))?
            .save(path)
            .map_err(|e| RfMeshError::Format(format!("cannot write '{}': {e}", path.display())))?;
    }
    Ok((roughness, metallic))
}

/// The smallest box (min, max) around every node's mesh, in world space. `None` for no meshes.
pub fn world_bounds(nodes: &[RfMeshNode]) -> Option<(Vec3, Vec3)> {
    let mut bounds: Option<(Vec3, Vec3)> = None;
    for node in nodes {
        let Some((lo, hi)) = node.mesh.bounds() else { continue };
        for corner in 0..8 {
            let local = Vec3::new(
                if corner & 1 == 0 { lo.x } else { hi.x },
                if corner & 2 == 0 { lo.y } else { hi.y },
                if corner & 4 == 0 { lo.z } else { hi.z },
            );
            let p = node.transform.transform_point3(local);
            bounds = Some(match bounds {
                Some((a, b)) => (a.min(p), b.max(p)),
                None => (p, p),
            });
        }
    }
    bounds
}
