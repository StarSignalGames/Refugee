//! Emissive surfaces as lights. A surface whose material emits light (an emissive factor or an
//! emission map) is grouped with the emitters near it, and each group becomes one point light at its
//! centre. The probes also take emission directly (see `render3d::probes`), so a lamp lights the
//! scene's bounce light as well as the surfaces next to it.

use glam::Vec3;

use super::components::LightComponent;
use super::graph::{NodeId, SceneGraph, Transform};

/// One emitter: where its light sits, its colour (linear RGB), and its brightness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Emitter {
    pub position: Vec3,
    pub color: Vec3,
    pub intensity: f32,
}

/// The scene's emissive surfaces, grouped into lights: emitters closer than `merge_distance` form one
/// light at their average position, coloured by their average colour.
pub fn emitters(scene: &SceneGraph, merge_distance: f32) -> Vec<Emitter> {
    // (position sum, colour sum, intensity sum, count) per group.
    let mut groups: Vec<(Vec3, Vec3, f32, f32)> = Vec::new();
    for (mesh, world) in scene.drawn_meshes() {
        for sub in &mesh.submeshes {
            let material = sub.material();
            let factors = material.factors;
            let mut light = Vec3::from(factors.emissive) * factors.emissive_strength;
            if light == Vec3::ZERO && sub.maps.as_ref().is_some_and(|m| m.emissive.is_some()) {
                light = Vec3::splat(factors.emissive_strength);
            }
            if light == Vec3::ZERO {
                continue;
            }
            // The submesh's centre: the average of its triangles' vertices, in world space.
            let first = sub.first_index as usize;
            let end = (first + sub.index_count as usize).min(mesh.indices.len());
            if first >= end {
                continue;
            }
            let mut centre = Vec3::ZERO;
            for &i in &mesh.indices[first..end] {
                centre += world.transform_point3(Vec3::from(mesh.vertices[i as usize].position));
            }
            let centre = centre / (end - first) as f32;
            let brightness = light.max_element();
            let group = groups.iter_mut().find(|g| (g.0 / g.3 - centre).length() < merge_distance);
            match group {
                Some(g) => {
                    g.0 += centre;
                    g.1 += light;
                    g.2 += brightness;
                    g.3 += 1.0;
                }
                None => groups.push((centre, light, brightness, 1.0)),
            }
        }
    }
    groups
        .into_iter()
        .map(|(position, color, intensity, count)| Emitter { position: position / count, color: color / count, intensity: intensity / count })
        .collect()
}

/// Adds a point light for each emitter of `scene` under `parent`, and returns how many. Each light
/// reaches `range` and casts shadows like any point light.
pub fn add_emitter_lights(scene: &mut SceneGraph, parent: Option<NodeId>, merge_distance: f32, range: f32) -> usize {
    add_emitter_lights_scaled(scene, parent, merge_distance, range, 1.0)
}

/// As `add_emitter_lights`, with each light's intensity multiplied by `scale`: an emitter's brightness is
/// its emissive value, which is small next to a room's lighting, so an interior may need a larger scale.
pub fn add_emitter_lights_scaled(scene: &mut SceneGraph, parent: Option<NodeId>, merge_distance: f32, range: f32, scale: f32) -> usize {
    let found = emitters(scene, merge_distance);
    for (k, emitter) in found.iter().enumerate() {
        if let Some(id) = scene.add(format!("Emitter {k}"), parent) {
            if let Some(node) = scene.get_mut(id) {
                node.transform = Transform::from_translation(emitter.position);
                node.add_component(LightComponent::point(emitter.color, emitter.intensity * scale, range));
            }
        }
    }
    found.len()
}
