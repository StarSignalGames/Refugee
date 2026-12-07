//! 3D scene graph: nodes with transforms and components, updated and rendered as a tree.
//!
//! - [`SceneGraph`] holds the tree. [`GraphNode`] is one node: a [`Transform`] plus components.
//! - Components: [`CameraComponent`] (perspective camera), [`StaticMeshComponent`] (draws a
//!   [`Mesh`]), [`LightComponent`], and [`SkeletalMeshComponent`] (draws an animated
//!   [`SkinnedMesh`] and plays its clips).
//! - [`SceneGraph::render`] reports the camera and each mesh to a [`RenderSink`]; [`DrawList`]
//!   records them. The GPU renderer is a [`RenderSink`].
//! - [`rfmesh`] loads static meshes and [`rfskel`] skinned meshes with their skeleton and
//!   animations, both exported by the Blender exporter. A scene can hold any mix of the two.

pub mod components;
pub mod emitters;
pub mod fx;
pub mod graph;
pub mod mesh;
pub mod render;
pub mod geonodes;
pub mod gltf_import;
pub mod rfmesh;
pub mod rfscene;
pub mod rfskel;
pub mod ragdoll;
pub mod skeletal;
pub mod textures;
pub mod water;

pub use components::{
    CameraComponent, Component, LightComponent, LightData, LightKind, StaticMeshComponent,
};
pub use graph::{GraphNode, NodeId, RenderType, SceneGraph, Transform};
pub use mesh::{Mesh, Submesh, Vertex};
pub use render::{DrawItem, DrawList, Movement, Pass, RenderSink, SkinnedDrawItem};
pub use skeletal::{AnimationClip, Bone, BonePose, SkeletalMeshComponent, SkinInstance, SkinnedMesh, Skeleton};
pub use textures::{DefaultMap, DefaultTextures, MapSource, PbrMaps, PbrMaterial, find_maps};
