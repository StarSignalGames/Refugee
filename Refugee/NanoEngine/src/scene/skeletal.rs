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

    /// A Catmull-Rom curve through four poses in a row, between `b` (t = 0) and `c` (t = 1): unlike [`lerp`](Self::lerp)
    /// the speed carries smoothly through `b` and `c`, so motion sampled frame by frame has no corner at each frame.
    /// Rotations are blended as quaternions turned into `b`'s hemisphere, then normalised (exact enough between close
    /// samples).
    pub fn catmull_rom(a: &BonePose, b: &BonePose, c: &BonePose, d: &BonePose, t: f32) -> BonePose {
        fn curve<T>(a: T, b: T, c: T, d: T, t: f32) -> T
        where
            T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<f32, Output = T>,
        {
            let (t2, t3) = (t * t, t * t * t);
            (b * 2.0 + (c - a) * t + (a * 2.0 - b * 5.0 + c * 4.0 - d) * t2 + (b * 3.0 - a - c * 3.0 + d) * t3) * 0.5
        }
        let near = |q: Quat| if q.dot(b.rotation) < 0.0 { -q } else { q };
        let (qa, qc, qd) = (near(a.rotation), near(c.rotation), near(d.rotation));
        let q = curve(glam::Vec4::from(qa), glam::Vec4::from(b.rotation), glam::Vec4::from(qc), glam::Vec4::from(qd), t);
        let rotation = Quat::from_vec4(q).normalize();
        BonePose {
            translation: curve(a.translation, b.translation, c.translation, d.translation, t),
            rotation: if rotation.is_finite() { rotation } else { b.rotation.slerp(c.rotation, t) },
            scale: curve(a.scale, b.scale, c.scale, d.scale, t),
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

    /// Every bone's pose at `time` seconds (clamped to the clip), on a smooth curve through the nearest samples (see
    /// [`BonePose::catmull_rom`]). Writes `bone_count` poses into `out`.
    pub fn sample(&self, time: f32, bone_count: usize, out: &mut Vec<BonePose>) {
        out.clear();
        if self.frame_count == 0 || bone_count == 0 {
            return;
        }
        let position = (time.max(0.0) * self.frame_rate).min((self.frame_count - 1) as f32);
        let frame = (position.floor() as usize).min(self.frame_count - 1);
        let next = (frame + 1).min(self.frame_count - 1);
        let t = position - frame as f32;
        let before = frame.saturating_sub(1);
        let after = (next + 1).min(self.frame_count - 1);
        let at = |f: usize| &self.poses[f * bone_count..(f + 1) * bone_count];
        let (a, b, c, d) = (at(before), at(frame), at(next), at(after));
        out.extend((0..bone_count).map(|i| BonePose::catmull_rom(&a[i], &b[i], &c[i], &d[i], t)));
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

/// Where an IK chain's end bone (a hand or a foot) should go, in the skeleton's own space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IkGoal {
    /// Move the end this far from where the animation puts it (the animation still drives its sideways swing).
    Offset(Vec3),
    /// Go to this place, by `weight` (0 leaves the animation alone, 1 reaches it).
    Position(Vec3, f32),
}

/// A two-bone limb (thigh, shin, foot or upper arm, forearm, hand) solved over the playing animation, so that a foot can
/// stand on the ground that is really there and a hand can rest on a wall.
#[derive(Debug, Clone)]
struct IkChain {
    root: usize,
    mid: usize,
    end: usize,
    goal: Option<IkGoal>,
    /// A turn (in the skeleton's space) given to the end bone after the solve: a foot following a slope.
    tilt: Quat,
}

pub(crate) fn global_matrices(skeleton: &Skeleton, poses: &[BonePose], out: &mut Vec<Mat4>) {
    out.clear();
    for (index, bone) in skeleton.bones.iter().enumerate() {
        let local = poses.get(index).copied().unwrap_or(bone.rest).to_matrix();
        out.push(match bone.parent {
            Some(parent) => out[parent] * local,
            None => local,
        });
    }
}

fn rotation_of(m: &Mat4) -> Quat {
    Quat::from_mat3(&glam::Mat3::from_cols(m.x_axis.truncate().normalize_or_zero(), m.y_axis.truncate().normalize_or_zero(), m.z_axis.truncate().normalize_or_zero())).normalize()
}

fn arc(from: Vec3, to: Vec3) -> Quat {
    match (from.try_normalize(), to.try_normalize()) {
        (Some(a), Some(b)) => Quat::from_rotation_arc(a, b),
        _ => Quat::IDENTITY,
    }
}

/// Bends the two-bone limb `root`-`mid`-`end` so that `end` reaches `target` as nearly as its length allows, keeping its
/// bend in the plane it is already bent in (the hinge is the middle bone's own X axis) and on the same side. Only the local
/// rotations of `root` and `mid` change (and `end`'s, to turn it by `tilt`).
fn solve_two_bone(skeleton: &Skeleton, poses: &mut [BonePose], globals: &[Mat4], chain: &IkChain, target: Vec3) {
    let r = globals[chain.root].w_axis.truncate();
    let m = globals[chain.mid].w_axis.truncate();
    let e = globals[chain.end].w_axis.truncate();
    let (l1, l2) = ((m - r).length(), (e - m).length());
    if l1 < 1e-5 || l2 < 1e-5 {
        return;
    }
    let hinge = globals[chain.mid].x_axis.truncate().normalize_or_zero();
    let v = target - r;
    let flat = v - hinge * hinge.dot(v);
    let Some(u) = flat.try_normalize() else { return };
    let d = flat.length().clamp((l1 - l2).abs() + 1e-3, (l1 + l2) * 0.9995);
    let mut side = hinge.cross(u);
    if side.dot(m - r) < 0.0 {
        side = -side;
    }
    let x = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d);
    let y = (l1 * l1 - x * x).max(0.0).sqrt();
    let mid = r + u * x + side * y;
    let end = r + u * d;

    let q1 = arc(m - r, mid - r);
    let q2 = arc(q1 * (e - m), end - mid);
    let root_rot = q1 * rotation_of(&globals[chain.root]);
    let mid_rot = q2 * q1 * rotation_of(&globals[chain.mid]);
    let parent_rot = |index: usize| match skeleton.bones[index].parent {
        Some(p) => rotation_of(&globals[p]),
        None => Quat::IDENTITY,
    };
    poses[chain.root].rotation = (parent_rot(chain.root).inverse() * root_rot).normalize();
    poses[chain.mid].rotation = (root_rot.inverse() * mid_rot).normalize();
    if chain.tilt != Quat::IDENTITY {
        let end_rot = chain.tilt * mid_rot * poses[chain.end].rotation;
        poses[chain.end].rotation = (mid_rot.inverse() * end_rot).normalize();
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
    /// The pose a cross-fade started from, how long it lasts and how far into it we are (seconds).
    fade_from: Vec<BonePose>,
    /// The clip being faded out, which keeps playing through the fade (so the old motion does not freeze): its index,
    /// time, speed and whether it loops. `None` fades from the still pose in `fade_from`.
    fade_clip: Option<(usize, f32, f32, bool)>,
    fade_length: f32,
    fade_time: f32,
    ik: Vec<IkChain>,
    /// Moves the whole body (the root bone) this far, in the skeleton's space: a pelvis dropping to reach a lower foot.
    body_offset: Vec3,
    /// Every bone's place in the playing animation alone (before any IK or body offset), for the game to aim from.
    animated: Vec<Mat4>,
    globals: Vec<Mat4>,
    /// A pose (one per bone) that takes over from the animation, by `weight` (see [`Self::set_pose_override`]).
    pose_override: Option<(Vec<BonePose>, f32)>,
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
            fade_from: Vec::new(),
            fade_clip: None,
            fade_length: 0.0,
            fade_time: 0.0,
            ik: Vec::new(),
            body_offset: Vec3::ZERO,
            animated: Vec::new(),
            globals: Vec::new(),
            pose_override: None,
        };
        component.pose();
        component
    }

    /// Adds a two-bone IK chain by bone names; returns its index (or `None` if a bone is missing).
    pub fn add_ik_chain(&mut self, root: &str, mid: &str, end: &str) -> Option<usize> {
        let bones = &self.instance.skinned.skeleton.bones;
        let find = |name: &str| bones.iter().position(|b| b.name == name);
        let chain = IkChain { root: find(root)?, mid: find(mid)?, end: find(end)?, goal: None, tilt: Quat::IDENTITY };
        self.ik.push(chain);
        Some(self.ik.len() - 1)
    }

    /// Sets (or clears) where chain `chain`'s end should go.
    pub fn set_ik_goal(&mut self, chain: usize, goal: Option<IkGoal>) {
        if let Some(c) = self.ik.get_mut(chain) {
            c.goal = goal;
        }
    }

    /// Turns chain `chain`'s end bone by `tilt` (skeleton space) after solving.
    pub fn set_ik_tilt(&mut self, chain: usize, tilt: Quat) {
        if let Some(c) = self.ik.get_mut(chain) {
            c.tilt = tilt;
        }
    }

    /// Takes the body over from the animation: the final pose is `pose` (one local pose per bone) by `weight` (1 all of it,
    /// 0 the animation alone), after any IK. `None` gives it back. This is how a ragdoll shows, and how it blends out.
    pub fn set_pose_override(&mut self, pose: Option<(Vec<BonePose>, f32)>) {
        self.pose_override = pose;
    }

    /// The pose as last computed from the animation (and IK), one per bone relative to the parent.
    pub fn current_pose(&self) -> &[BonePose] {
        &self.scratch
    }

    pub fn set_body_offset(&mut self, offset: Vec3) {
        self.body_offset = offset;
    }

    /// Where bone `name` is in the animation alone (skeleton space), as of the last update.
    pub fn animated_position(&self, name: &str) -> Option<Vec3> {
        let index = self.instance.skinned.skeleton.bones.iter().position(|b| b.name == name)?;
        self.animated.get(index).map(|m| m.w_axis.truncate())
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
        self.fade_length = 0.0;
        self.pose();
        true
    }

    /// Plays the clip called `name` from its start, blending into it from the pose now shown over `seconds`. Returns `false`
    /// (and changes nothing) if there is no such clip.
    pub fn crossfade(&mut self, name: &str, seconds: f32) -> bool {
        self.crossfade_from(name, seconds, 0.0)
    }

    /// Like [`crossfade`](Self::crossfade), but the new clip starts as far through as the old one is (a share of its
    /// length): for cycles authored in step, such as a walk and a run that both land the left foot at their start, so the
    /// feet carry on rather than jumping back to the first step.
    pub fn crossfade_in_step(&mut self, name: &str, seconds: f32) -> bool {
        let clips = &self.instance.skinned.clips;
        let phase = self.clip.and_then(|i| clips.get(i)).map_or(0.0, |c| {
            let d = c.duration();
            if d > 0.0 { (self.time / d).clamp(0.0, 1.0) } else { 0.0 }
        });
        self.crossfade_from(name, seconds, phase)
    }

    fn crossfade_from(&mut self, name: &str, seconds: f32, phase: f32) -> bool {
        let Some(index) = self.instance.skinned.clip_index(name) else { return false };
        // fading out of a fade: carry on from the blended pose as it stands; otherwise the old clip keeps moving
        let fading = self.fade_time < self.fade_length;
        self.fade_from.clone_from(&self.scratch);
        self.fade_clip = match self.clip {
            Some(old) if !fading => Some((old, self.time, self.speed, self.looping)),
            _ => None,
        };
        self.fade_length = seconds.max(0.0);
        self.fade_time = 0.0;
        self.clip = Some(index);
        self.time = self.instance.skinned.clips[index].duration() * phase;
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
        // The fade runs on real time, whatever the clip's speed; the clip fading out runs at its own speed.
        self.fade_time += dt;
        if let Some((index, time, speed, looping)) = &mut self.fade_clip {
            let duration = self.instance.skinned.clips.get(*index).map_or(0.0, AnimationClip::duration);
            *time += dt * *speed;
            *time = if duration <= 0.0 {
                0.0
            } else if *looping {
                time.rem_euclid(duration)
            } else {
                time.clamp(0.0, duration)
            };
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
        if self.fade_time < self.fade_length {
            if let Some((index, time, _, _)) = self.fade_clip
                && let Some(old) = skinned.clips.get(index)
            {
                old.sample(time, bones, &mut self.fade_from);
            }
        }
        if self.fade_time < self.fade_length && self.fade_from.len() == self.scratch.len() {
            let t = (self.fade_time / self.fade_length).clamp(0.0, 1.0);
            let t = t * t * (3.0 - 2.0 * t);
            for (pose, from) in self.scratch.iter_mut().zip(&self.fade_from) {
                *pose = from.lerp(pose, t);
            }
        }
        if !self.ik.is_empty() || self.body_offset != Vec3::ZERO {
            global_matrices(&skinned.skeleton, &self.scratch, &mut self.animated);
            if self.body_offset != Vec3::ZERO {
                if let Some(root) = skinned.skeleton.bones.iter().position(|b| b.parent.is_none()) {
                    self.scratch[root].translation += self.body_offset;
                }
            }
            global_matrices(&skinned.skeleton, &self.scratch, &mut self.globals);
            for chain in &self.ik {
                let Some(goal) = chain.goal else { continue };
                let end = self.globals[chain.end].w_axis.truncate();
                let aimed = self.animated[chain.end].w_axis.truncate();
                let target = match goal {
                    IkGoal::Offset(o) => aimed + o,
                    IkGoal::Position(p, w) => end.lerp(p, w.clamp(0.0, 1.0)),
                };
                solve_two_bone(&skinned.skeleton, &mut self.scratch, &self.globals, chain, target);
            }
        }
        if let Some((over, weight)) = &self.pose_override
            && over.len() == self.scratch.len()
        {
            let w = weight.clamp(0.0, 1.0);
            for (pose, target) in self.scratch.iter_mut().zip(over) {
                *pose = pose.lerp(target, w);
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
        clip.sample(0.5, 1, &mut out); // on a frame: that frame exactly
        assert!(out[0].rotation.abs_diff_eq(turned.rotation, 1e-4));
        clip.sample(0.25, 1, &mut out); // between frames 0 and 1: on the smooth curve, between them
        let angle = out[0].rotation.to_axis_angle().1;
        assert!(angle > 0.5 && angle < 1.0, "{angle}");
        // samples evenly along a line interpolate exactly along it
        let at = |a: f32| BonePose { translation: Vec3::new(a, 0.0, 0.0), ..BonePose::IDENTITY };
        let ramp = AnimationClip { name: "Ramp".into(), frame_rate: 1.0, frame_count: 4, poses: vec![at(0.0), at(1.0), at(2.0), at(3.0)] };
        ramp.sample(1.5, 1, &mut out);
        assert!((out[0].translation.x - 1.5).abs() < 1e-5);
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

    /// A leg hanging down (-Y) with a slightly bent knee (hinge = X): the solver puts its end on a reachable target.
    #[test]
    fn two_bone_ik_reaches_a_target() {
        let pose = |t: Vec3, r: Quat| BonePose { translation: t, rotation: r, scale: Vec3::ONE };
        let rests = [pose(Vec3::ZERO, Quat::IDENTITY), pose(-Vec3::Y, Quat::IDENTITY), pose(-Vec3::Y, Quat::IDENTITY)];
        let bones = (0usize..3)
            .map(|i| {
                let world = Mat4::from_translation(Vec3::new(0.0, -(i as f32), 0.0));
                Bone { name: format!("b{i}"), parent: i.checked_sub(1), inverse_bind: world.inverse(), rest: rests[i] }
            })
            .collect();
        let skeleton = Skeleton { bones };
        let mut poses = skeleton.rest_poses();
        poses[0].rotation = Quat::from_rotation_x(-0.2);
        poses[1].rotation = Quat::from_rotation_x(0.4); // bent about X
        let chain = IkChain { root: 0, mid: 1, end: 2, goal: None, tilt: Quat::IDENTITY };
        let mut globals = Vec::new();
        global_matrices(&skeleton, &poses, &mut globals);
        let start = globals[2].w_axis.truncate();
        for target in [start + Vec3::new(0.0, 0.0, 0.3), start + Vec3::new(0.0, 0.2, -0.2), start + Vec3::new(0.0, 0.3, 0.1)] {
            let mut solved = poses.clone();
            solve_two_bone(&skeleton, &mut solved, &globals, &chain, target);
            let mut after = Vec::new();
            global_matrices(&skeleton, &solved, &mut after);
            let reached = after[2].w_axis.truncate();
            assert!((reached - Vec3::new(start.x, target.y, target.z)).length() < 2e-3, "{target:?} -> {reached:?}");
            // the segments keep their length
            assert!(((after[1].w_axis - after[0].w_axis).truncate().length() - 1.0).abs() < 1e-4);
        }
    }
}
