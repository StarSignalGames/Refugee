//! Skeletal (skinned) meshes: a mesh deformed by a skeleton of bones, and the animations that
//! move the bones. Loaded from `.rfskel` files (see [`rfskel`](super::rfskel)).
//!
//! Each frame, a [`SkeletalMeshComponent`] advances its playing clip, samples every bone's pose
//! (interpolating between the clip's frames), and turns the poses into the skinning palette: one
//! matrix per bone, taking a bind-pose vertex to where that bone has moved it. The renderer
//! skins the vertices with the palette on the GPU (a compute pass), so the skinned result can be
//! drawn and shadowed like any static mesh.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::{Mat4, Quat, Vec3};

use super::components::Component;
use super::mesh::Mesh;
use super::render::RenderSink;

/// A bone's transform relative to its parent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BonePose {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl BonePose {
    pub const IDENTITY: BonePose = BonePose { translation: Vec3::ZERO, rotation: Quat::IDENTITY, scale: Vec3::ONE };

    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// Between `self` (t = 0) and `other` (t = 1): positions and scales linearly, rotations along
    /// the shortest arc.
    pub fn lerp(&self, other: &BonePose, t: f32) -> BonePose {
        BonePose {
            translation: self.translation.lerp(other.translation, t),
            rotation: self.rotation.slerp(other.rotation, t),
            scale: self.scale.lerp(other.scale, t),
        }
    }
}

/// One bone of a skeleton.
#[derive(Debug, Clone, PartialEq)]
pub struct Bone {
    pub name: String,
    /// The parent bone's index, always smaller than this bone's own. `None` for a root.
    pub parent: Option<usize>,
    /// From the mesh's space to this bone's space in the bind (rest) pose.
    pub inverse_bind: Mat4,
    /// The rest pose, relative to the parent.
    pub rest: BonePose,
}

/// Bones in order, every parent before its children.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Skeleton {
    pub bones: Vec<Bone>,
}

impl Skeleton {
    /// The skinning palette for `poses` (one per bone, relative to the parent): each bone's
    /// matrix from the bind pose to its posed place, in the mesh's space. Writes into `palette`
    /// (resized to the bone count).
    pub fn palette(&self, poses: &[BonePose], palette: &mut Vec<Mat4>) {
        let count = self.bones.len();
        palette.resize(count, Mat4::IDENTITY);
        let mut global: Vec<Mat4> = Vec::with_capacity(count);
        for (index, bone) in self.bones.iter().enumerate() {
            let local = poses.get(index).copied().unwrap_or(bone.rest).to_matrix();
            let world = match bone.parent {
                Some(parent) => global[parent] * local,
                None => local,
            };
            global.push(world);
            palette[index] = world * bone.inverse_bind;
        }
    }

    pub fn rest_poses(&self) -> Vec<BonePose> {
        self.bones.iter().map(|b| b.rest).collect()
    }
}

/// One animation: every bone's pose, sampled at a fixed rate.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationClip {
    pub name: String,
    /// Samples per second.
    pub frame_rate: f32,
    pub frame_count: usize,
    /// `frame_count` frames of one pose per bone, frame after frame.
    pub poses: Vec<BonePose>,
}

impl AnimationClip {
    /// Length in seconds: from the first sample to the last.
    pub fn duration(&self) -> f32 {
        if self.frame_count < 2 { 0.0 } else { (self.frame_count - 1) as f32 / self.frame_rate }
    }

    /// Every bone's pose at `time` seconds (clamped to the clip), interpolated between the two
    /// nearest samples. Writes `bone_count` poses into `out`.
    pub fn sample(&self, time: f32, bone_count: usize, out: &mut Vec<BonePose>) {
        out.clear();
        if self.frame_count == 0 || bone_count == 0 {
            return;
        }
        let position = (time.max(0.0) * self.frame_rate).min((self.frame_count - 1) as f32);
        let frame = (position.floor() as usize).min(self.frame_count - 1);
        let next = (frame + 1).min(self.frame_count - 1);
        let t = position - frame as f32;
        let a = &self.poses[frame * bone_count..(frame + 1) * bone_count];
        let b = &self.poses[next * bone_count..(next + 1) * bone_count];
        out.extend(a.iter().zip(b).map(|(a, b)| a.lerp(b, t)));
    }
}

/// A skinned mesh as loaded: the mesh in its bind pose, each vertex's bones and weights, the
/// skeleton and the animations. Shared (`Rc`) by every instance of it.
#[derive(Debug, Clone, PartialEq)]
pub struct SkinnedMesh {
    pub name: String,
    /// The geometry in the bind pose, in the skeleton's space. Its submeshes carry the materials.
    pub mesh: Rc<Mesh>,
    /// Per vertex: up to four bone indices, and their weights (adding up to 1).
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub skeleton: Skeleton,
    pub clips: Vec<AnimationClip>,
}

impl SkinnedMesh {
    pub fn clip_index(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|c| c.name == name)
    }
}

/// One posed copy of a skinned mesh, shared between its component (which poses it) and the
/// renderer (which skins and draws it). The id identifies it in the renderer.
#[derive(Debug)]
pub struct SkinInstance {
    pub id: u64,
    pub skinned: Rc<SkinnedMesh>,
    /// The current skinning palette: one matrix per bone.
    pub palette: RefCell<Vec<Mat4>>,
}

static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(1);

impl SkinInstance {
    pub fn new(skinned: Rc<SkinnedMesh>) -> Rc<Self> {
        let mut palette = Vec::new();
        skinned.skeleton.palette(&skinned.skeleton.rest_poses(), &mut palette);
        Rc::new(SkinInstance { id: NEXT_INSTANCE.fetch_add(1, Ordering::Relaxed), skinned, palette: RefCell::new(palette) })
    }
}

/// Draws an animated skinned mesh at the node's transform, and plays its clips.
#[derive(Debug)]
pub struct SkeletalMeshComponent {
    instance: Rc<SkinInstance>,
    clip: Option<usize>,
    time: f32,
    /// Playback speed: 1 is normal, 0 holds the current pose.
    pub speed: f32,
    /// Whether clips start again when they reach their end (otherwise they hold the last frame).
    pub looping: bool,
    /// Bind-pose bounds, grown to allow for limbs moving away from it.
    bounds: Option<(Vec3, Vec3)>,
    scratch: Vec<BonePose>,
}

impl SkeletalMeshComponent {
    /// Starts with the first clip playing, looping (or in the rest pose if there is none).
    pub fn new(skinned: Rc<SkinnedMesh>) -> Self {
        let bounds = skinned.mesh.bounds().map(|(min, max)| {
            let grow = (max - min).length() * 0.25;
            (min - Vec3::splat(grow), max + Vec3::splat(grow))
        });
        let clip = (!skinned.clips.is_empty()).then_some(0);
        let mut component = SkeletalMeshComponent {
            instance: SkinInstance::new(skinned),
            clip,
            time: 0.0,
            speed: 1.0,
            looping: true,
            bounds,
            scratch: Vec::new(),
        };
        component.pose();
        component
    }

    pub fn skinned(&self) -> &Rc<SkinnedMesh> {
        &self.instance.skinned
    }

    pub fn instance(&self) -> &Rc<SkinInstance> {
        &self.instance
    }

    /// The names of the clips this mesh can play, in file order.
    pub fn clip_names(&self) -> Vec<&str> {
        self.instance.skinned.clips.iter().map(|c| c.name.as_str()).collect()
    }

    /// The playing clip's index, or `None` when posed at rest.
    pub fn current_clip(&self) -> Option<usize> {
        self.clip
    }

    /// Seconds into the playing clip.
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Plays clip `index` from its start. Returns `false` (and changes nothing) if there is no
    /// such clip.
    pub fn play_index(&mut self, index: usize) -> bool {
        if index >= self.instance.skinned.clips.len() {
            return false;
        }
        self.clip = Some(index);
        self.time = 0.0;
        self.pose();
        true
    }

    /// Plays the clip called `name` from its start. Returns `false` if there is none.
    pub fn play(&mut self, name: &str) -> bool {
        match self.instance.skinned.clip_index(name) {
            Some(index) => self.play_index(index),
            None => false,
        }
    }

    /// Stops playing and returns to the rest pose.
    pub fn stop(&mut self) {
        self.clip = None;
        self.time = 0.0;
        self.pose();
    }

    /// Poses the playing clip at `time` seconds (held to the clip's length). For an animation driven by a clock of its own
    /// (a cinematic), with `speed` 0.
    pub fn seek(&mut self, time: f32) {
        let duration = self.clip.and_then(|i| self.instance.skinned.clips.get(i)).map_or(0.0, AnimationClip::duration);
        self.time = time.clamp(0.0, duration);
        self.pose();
    }

    /// Advances the playing clip by `dt` seconds and updates the palette.
    pub fn advance(&mut self, dt: f32) {
        if let Some(clip) = self.clip.and_then(|i| self.instance.skinned.clips.get(i)) {
            let duration = clip.duration();
            self.time += dt * self.speed;
            if duration <= 0.0 {
                self.time = 0.0;
            } else if self.looping {
                self.time = self.time.rem_euclid(duration);
            } else {
                self.time = self.time.clamp(0.0, duration);
            }
        }
        self.pose();
    }

    /// Recomputes the palette for the current clip and time.
    fn pose(&mut self) {
        let skinned = &self.instance.skinned;
        let bones = skinned.skeleton.bones.len();
        match self.clip.and_then(|i| skinned.clips.get(i)) {
            Some(clip) => clip.sample(self.time, bones, &mut self.scratch),
            None => {
                self.scratch.clear();
                self.scratch.extend(skinned.skeleton.bones.iter().map(|b| b.rest));
            }
        }
        skinned.skeleton.palette(&self.scratch, &mut self.instance.palette.borrow_mut());
    }
}

impl Component for SkeletalMeshComponent {
    fn name(&self) -> &'static str {
        "SkeletalMesh"
    }

    fn is_animated(&self) -> bool {
        true
    }

    fn update(&mut self, dt: f32, _world: &Mat4) {
        self.advance(dt);
    }

    fn render(&self, world: &Mat4, sink: &mut dyn RenderSink) {
        sink.draw_skinned(&self.instance, *world);
    }

    fn bounds(&self) -> Option<(Vec3, Vec3)> {
        self.bounds
    }

    fn as_skeletal_mut(&mut self) -> Option<&mut SkeletalMeshComponent> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: Mat4, b: Mat4) -> bool {
        a.abs_diff_eq(b, 1e-4)
    }

    /// Two bones in a line along +X: the second one unit along from the first.
    fn arm() -> Skeleton {
        let upper = BonePose::IDENTITY;
        let lower = BonePose { translation: Vec3::X, ..BonePose::IDENTITY };
        Skeleton {
            bones: vec![
                Bone { name: "upper".into(), parent: None, inverse_bind: upper.to_matrix().inverse(), rest: upper },
                Bone {
                    name: "lower".into(),
                    parent: Some(0),
                    inverse_bind: (upper.to_matrix() * lower.to_matrix()).inverse(),
                    rest: lower,
                },
            ],
        }
    }

    #[test]
    fn the_rest_pose_leaves_the_mesh_as_it_is() {
        let skeleton = arm();
        let mut palette = Vec::new();
        skeleton.palette(&skeleton.rest_poses(), &mut palette);
        assert!(palette.iter().all(|m| near(*m, Mat4::IDENTITY)));
    }

    #[test]
    fn turning_a_parent_carries_its_child() {
        let skeleton = arm();
        let mut poses = skeleton.rest_poses();
        poses[0].rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let mut palette = Vec::new();
        skeleton.palette(&poses, &mut palette);
        // A vertex at the end of the lower bone (x = 2), weighted to it, ends up at y = 2.
        let moved = palette[1].transform_point3(Vec3::new(2.0, 0.0, 0.0));
        assert!((moved - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-4, "{moved:?}");
    }

    #[test]
    fn clips_interpolate_between_frames_and_loop() {
        let turned = BonePose { rotation: Quat::from_rotation_z(1.0), ..BonePose::IDENTITY };
        let clip = AnimationClip {
            name: "Turn".into(),
            frame_rate: 2.0,
            frame_count: 3,
            poses: vec![BonePose::IDENTITY, turned, BonePose::IDENTITY],
        };
        assert!((clip.duration() - 1.0).abs() < 1e-6);
        let mut out = Vec::new();
        clip.sample(0.25, 1, &mut out); // halfway between frames 0 and 1
        assert!(out[0].rotation.abs_diff_eq(Quat::from_rotation_z(0.5), 1e-4));
        clip.sample(5.0, 1, &mut out); // past the end: the last frame
        assert!(out[0].rotation.abs_diff_eq(Quat::IDENTITY, 1e-4));
    }

    #[test]
    fn the_component_plays_clips_by_name_and_loops() {
        let skeleton = arm();
        let wave = AnimationClip {
            name: "Wave".into(),
            frame_rate: 1.0,
            frame_count: 3,
            poses: skeleton.rest_poses().into_iter().cycle().take(6).collect(),
        };
        let mesh = Rc::new(Mesh::default());
        let skinned = Rc::new(SkinnedMesh {
            name: "Arm".into(),
            mesh,
            joints: Vec::new(),
            weights: Vec::new(),
            skeleton,
            clips: vec![wave],
        });
        let mut component = SkeletalMeshComponent::new(skinned);
        assert_eq!(component.clip_names(), vec!["Wave"]);
        assert_eq!(component.current_clip(), Some(0));
        component.advance(2.5);
        assert!((component.time() - 0.5).abs() < 1e-5, "loops back over the 2 s clip");
        assert!(!component.play("Run"));
        assert!(component.play("Wave"));
        assert_eq!(component.time(), 0.0);
        assert_eq!(component.instance().palette.borrow().len(), 2);
    }
}
