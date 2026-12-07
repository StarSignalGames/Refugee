//! A level's gameplay data, read from its scene export.
//!
//! The level is authored in Blender: objects with `rf_*` custom properties carry the gameplay. A cube empty is a box (its
//! scale is the box's size); `rf_type` says what the object is:
//!
//! | rf_type          | Meaning and its other properties                                                             |
//! |------------------|----------------------------------------------------------------------------------------------|
//! | `level`          | the level's settings: `title`, `zone`, `kill_plane`, `fog`, `shadow_distance`                |
//! | `spawn`          | where the player starts (his feet), `facing` (1 right, -1 left)                              |
//! | `solid`          | collision; `ledge` ("left", "right", "both") tags top corners he can grab                    |
//! | `oneway`         | a platform solid only from above                                                             |
//! | `kill`           | lethal on touch                                                                              |
//! | `camera_zone`    | `distance`, `offset_y`, `fov`, `yaw` (degrees), `blend` (seconds)                            |
//! | `prompt`         | a hint: `text` (walk, run, ...), `when` (standing / crawling), `idle` (seconds without input) |
//! | `rest_bloom`     | a checkpoint, `id`                                                                           |
//! | `shard_trigger`  | walking in releases Memory Shard `id`, which floats from the `shard` marker of that `id`     |
//! | `vine`           | a swingable vine hanging from the object's place: `length` (metres), `segments` (bodies)      |
//!
//! Any other `rf_type` is scenery the view animates (moths, flickering lights, petals...).

use std::path::Path;

use nano_engine::glam::{Vec2, Vec3};
use nano_engine::scene::rfscene::{self, SceneFile, SceneNode};
use nano_engine::serde_json::Value;

use super::vine::VineSpec;

/// An axis-aligned box on the gameplay plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect2 {
    pub min: Vec2,
    pub max: Vec2,
}

impl Rect2 {
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self { min: Vec2::new(x0, y0), max: Vec2::new(x1, y1) }
    }

    /// Whether the two overlap by more than a touch.
    pub fn overlaps(&self, other: &Rect2) -> bool {
        const SKIN: f32 = 1e-4;
        self.min.x < other.max.x - SKIN
            && self.max.x > other.min.x + SKIN
            && self.min.y < other.max.y - SKIN
            && self.max.y > other.min.y + SKIN
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solid {
    pub rect: Rect2,
    /// Whether the top left / top right corner can be grabbed and climbed.
    pub ledge_left: bool,
    pub ledge_right: bool,
    pub one_way: bool,
}

impl Solid {
    /// A plain solid box (the tests build levels by hand).
    #[cfg(test)]
    pub fn new(rect: Rect2) -> Self {
        Self { rect, ledge_left: false, ledge_right: false, one_way: false }
    }
}

/// What a camera zone asks for while the player is inside it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraZone {
    pub rect: Rect2,
    pub distance: f32,
    pub offset_y: f32,
    pub fov: f32,
    pub yaw: f32,
    pub blend: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptKind {
    Walk,
    Run,
    Climb,
    Crawl,
    Stand,
    WalkJump,
    LongJump,
    Jump,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptWhen {
    Any,
    Standing,
    Crawling,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prompt {
    pub rect: Rect2,
    pub kind: PromptKind,
    pub when: PromptWhen,
    /// Shown only after this long without input.
    pub idle: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RestBloom {
    pub id: u32,
    /// Where the player's feet go on respawning.
    pub position: Vec2,
    pub rect: Rect2,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shard {
    pub id: u32,
    /// Where it floats from.
    pub origin: Vec2,
    pub trigger: Rect2,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    pub title: String,
    pub zone: String,
    pub kill_plane: f32,
    /// The volumetric haze's density.
    pub fog: f32,
    pub shadow_distance: f32,
    pub spawn: Vec2,
    pub facing: f32,
    pub solids: Vec<Solid>,
    pub kills: Vec<Rect2>,
    pub camera_zones: Vec<CameraZone>,
    pub prompts: Vec<Prompt>,
    pub rest_blooms: Vec<RestBloom>,
    pub shards: Vec<Shard>,
    pub vines: Vec<VineSpec>,
}

fn kind_of(node: &SceneNode) -> Option<&str> {
    node.props.as_ref()?.get("type")?.as_str()
}

fn number(node: &SceneNode, key: &str, default: f32) -> f32 {
    node.props.as_ref().and_then(|p| p.get(key)).and_then(Value::as_f64).map_or(default, |v| v as f32)
}

fn text<'a>(node: &'a SceneNode, key: &str) -> &'a str {
    node.props.as_ref().and_then(|p| p.get(key)).and_then(Value::as_str).unwrap_or("")
}

/// A node's place on the gameplay plane. Blender's (x, y, z) is the spec's (x, z, y).
pub fn plane_position(translation: Vec3) -> Vec2 {
    Vec2::new(translation.x, translation.z)
}

/// A cube empty's box.
fn rect_of(node: &SceneNode) -> Rect2 {
    let centre = plane_position(node.translation);
    let half = Vec2::new(node.scale.x.abs(), node.scale.z.abs()) * 0.5;
    Rect2 { min: centre - half, max: centre + half }
}

impl Level {
    /// Reads the level's gameplay out of a loaded scene.
    pub fn from_scene(file: &SceneFile) -> Result<Self, String> {
        let mut level = Level {
            title: String::new(),
            zone: String::new(),
            kill_plane: -70.0,
            fog: 0.005,
            shadow_distance: 45.0,
            spawn: Vec2::ZERO,
            facing: 1.0,
            solids: Vec::new(),
            kills: Vec::new(),
            camera_zones: Vec::new(),
            prompts: Vec::new(),
            rest_blooms: Vec::new(),
            shards: Vec::new(),
            vines: Vec::new(),
        };
        let mut spawn = None;
        let mut shard_origins = Vec::new();
        let mut shard_triggers = Vec::new();
        for node in &file.nodes {
            let Some(kind) = kind_of(node) else { continue };
            // Boxes are axis-aligned and unparented: a rotated or parented one would be read wrongly.
            let is_box = matches!(kind, "solid" | "oneway" | "kill" | "camera_zone" | "prompt" | "rest_bloom" | "shard_trigger");
            if is_box && (node.parent.is_some() || node.rotation.angle_between(Default::default()) > 1e-3) {
                return Err(format!("{:?}: a gameplay box must not be rotated or parented", node.name));
            }
            match kind {
                "level" => {
                    level.title = text(node, "title").to_string();
                    level.zone = text(node, "zone").to_string();
                    level.kill_plane = number(node, "kill_plane", level.kill_plane);
                    level.fog = number(node, "fog", level.fog);
                    level.shadow_distance = number(node, "shadow_distance", level.shadow_distance);
                }
                "spawn" => {
                    spawn = Some(plane_position(node.translation));
                    level.facing = number(node, "facing", 1.0).signum();
                }
                "solid" | "oneway" => {
                    let ledge = text(node, "ledge");
                    level.solids.push(Solid {
                        rect: rect_of(node),
                        ledge_left: ledge == "left" || ledge == "both",
                        ledge_right: ledge == "right" || ledge == "both",
                        one_way: kind == "oneway",
                    });
                }
                "kill" => level.kills.push(rect_of(node)),
                "camera_zone" => level.camera_zones.push(CameraZone {
                    rect: rect_of(node),
                    distance: number(node, "distance", 16.0),
                    offset_y: number(node, "offset_y", 1.5),
                    fov: number(node, "fov", 35.0),
                    yaw: number(node, "yaw", 0.0).clamp(-8.0, 8.0),
                    blend: number(node, "blend", 1.0),
                }),
                "prompt" => {
                    let prompt = match text(node, "text") {
                        "walk" => PromptKind::Walk,
                        "run" => PromptKind::Run,
                        "climb" => PromptKind::Climb,
                        "crawl" => PromptKind::Crawl,
                        "stand" => PromptKind::Stand,
                        "walk_jump" => PromptKind::WalkJump,
                        "long_jump" => PromptKind::LongJump,
                        "jump" => PromptKind::Jump,
                        other => return Err(format!("{:?}: no prompt called {other:?}", node.name)),
                    };
                    let when = match text(node, "when") {
                        "standing" => PromptWhen::Standing,
                        "crawling" => PromptWhen::Crawling,
                        _ => PromptWhen::Any,
                    };
                    level.prompts.push(Prompt { rect: rect_of(node), kind: prompt, when, idle: number(node, "idle", 0.0) });
                }
                "rest_bloom" => {
                    let rect = rect_of(node);
                    level.rest_blooms.push(RestBloom {
                        id: number(node, "id", 0.0) as u32,
                        position: Vec2::new((rect.min.x + rect.max.x) * 0.5, rect.min.y),
                        rect,
                    });
                }
                "shard" => shard_origins.push((number(node, "id", 0.0) as u32, plane_position(node.translation))),
                "shard_trigger" => shard_triggers.push((number(node, "id", 0.0) as u32, rect_of(node))),
                "vine" => level.vines.push(VineSpec {
                    anchor: plane_position(node.translation),
                    length: number(node, "length", 6.0).max(1.0),
                    segments: number(node, "segments", 12.0).max(2.0) as usize,
                }),
                _ => {}
            }
        }
        level.spawn = spawn.ok_or("the level has no spawn (an object with rf_type \"spawn\")")?;
        for (id, trigger) in shard_triggers {
            let origin = shard_origins.iter().find(|(i, _)| *i == id).map(|&(_, p)| p);
            let origin = origin.ok_or_else(|| format!("shard {id} has a trigger but no marker"))?;
            level.shards.push(Shard { id, origin, trigger });
        }
        if level.solids.is_empty() {
            return Err("the level has no collision".into());
        }
        Ok(level)
    }

    /// Loads the scene export in `folder` and reads its gameplay.
    pub fn load(folder: &Path) -> Result<(SceneFile, Level), String> {
        let file = rfscene::load_folder(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        let level = Level::from_scene(&file)?;
        Ok((file, level))
    }
}
