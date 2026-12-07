//! Reader for a scene export folder written by the Blender exporter (BlenderXPort, "Refugee Scene"): `scene.json` (the scene graph,
//! the camera, the lights), one `.rfmesh` per unique mesh, one `.rfskel` per armature, and `scene.rfanim`, the animation of every
//! node that has keyframes (see `BlenderXPort/addons/refugee_xport/scenefmt.py`; keep the two in step).
//!
//! Coordinates: Blender's, Z up and metres. The scene's root turns them into the engine's Y-up world (Blender (x, y, z) is the
//! engine's (x, z, -y)), so every node, the camera and the lights are converted together.
//!
//! Units: a lamp's energy in watts becomes a point light's intensity by [`POINT_WATTS_TO_INTENSITY`]; a sun's energy is its
//! intensity as it is. A point light without a custom distance reaches [`DEFAULT_POINT_RANGE`] metres.
//!
//! Animation: [`SceneInstance::apply`] samples the animation at a time, looping over the scene's frame range, and writes each
//! animated node's transform, its camera's field of view (from the lens track) and its light's colour and intensity.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use glam::{Mat4, Quat, Vec3};
use serde_json::Value;

use super::geonodes::{self, InputValue, Library as GeoLibrary};
use super::{CameraComponent, LightComponent, Mesh, NodeId, SceneGraph, SkeletalMeshComponent, StaticMeshComponent, Transform, rfmesh, rfskel};
use crate::post::PostStack;
use crate::render3d::{CloudLayer, Moon, SkySettings, Sun};
use crate::properties::{PropertyKind, PropertyValue};

const ANIM_MAGIC: &[u8; 4] = b"RFAN";
const ANIM_VERSION: u32 = 1;
const SCENE_FORMAT: &str = "RFSCENE";
const SCENE_VERSION: u64 = 1;
const POST_ANIM_MAGIC: &[u8; 4] = b"RFPA";
const POST_ANIM_VERSION: u32 = 1;
/// The channel name of an effect's on/off switch (the others are property names).
const ENABLED: &str = "@enabled";
/// The channel of the animated exposure, in stops (not an effect: the stack's own exposure).
const VIEW: &str = "View";
const EXPOSURE: &str = "Exposure";
/// The values per frame of an animation track (see scenefmt.py): translation 3, rotation xyzw 4, scale 3, lens 1, sensor 1,
/// light colour 3, light energy 1.
pub const CHANNELS: usize = 16;
/// Watts (a lamp's energy) to a point light's intensity.
pub const POINT_WATTS_TO_INTENSITY: f32 = 0.01;
/// The distance a point light fades out at, when the lamp has no custom distance (metres).
pub const DEFAULT_POINT_RANGE: f32 = 60.0;

#[derive(Debug)]
pub enum SceneFileError {
    Io(std::io::Error),
    Format(String),
}

impl fmt::Display for SceneFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SceneFileError::Io(e) => write!(f, "cannot read the scene: {e}"),
            SceneFileError::Format(msg) => write!(f, "invalid scene: {msg}"),
        }
    }
}

impl std::error::Error for SceneFileError {}

impl From<std::io::Error> for SceneFileError {
    fn from(e: std::io::Error) -> Self {
        SceneFileError::Io(e)
    }
}

fn bad(msg: impl Into<String>) -> SceneFileError {
    SceneFileError::Format(msg.into())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    Empty,
    Mesh,
    Skeletal,
    Camera,
    Light,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraInfo {
    pub fov_y_deg: f32,
    pub lens_mm: f32,
    pub sensor_mm: f32,
    pub near: f32,
    pub far: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LightInfo {
    /// point, sun, spot or area.
    pub kind: String,
    pub color: Vec3,
    pub energy: f32,
    pub radius: f32,
    pub spot_angle_deg: f32,
    pub spot_blend: f32,
    pub range: Option<f32>,
    pub shadows: bool,
    /// Whether the light scatters in the volumetric haze (its Refugee setting in Blender).
    pub volumetric: bool,
}

/// One post-process effect's settings from the scene: its name (the engine's, as PostStack::effects lists it), whether it is on,
/// and its properties by the engine's names. Each value is a JSON number, bool, array (a vector), or string (an enum's option).
#[derive(Debug, Clone, PartialEq)]
pub struct EffectSettings {
    pub effect: String,
    pub enabled: bool,
    pub properties: Vec<(String, Value)>,
}

/// The scene's use of the procedural sky (Blender: Scene properties > Refugee sky): what to make the
/// [`Sky`](crate::Sky) with, and the strength of its ambient light (`Frame3d::set_ambient`).
#[derive(Debug, Clone, PartialEq)]
pub struct SceneSky {
    pub settings: SkySettings,
    pub ambient: f32,
}

/// The scene's settings: the post-process effects, and the environment map's folder (relative to the scene folder).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SceneSettings {
    pub post: Vec<EffectSettings>,
    pub environment: Option<String>,
    /// How the picture is shown: Blender's view transform ("AgX", "Filmic", "Standard") and the exposure in stops, when the scene says.
    pub tonemap: Option<(String, f32)>,
    /// The sky system's settings, when the scene uses it (`None`: the scene is lit by its own lamps only). The loader makes
    /// nothing from them: the caller makes the [`Sky`](crate::Sky), applies it to the graph and draws it.
    pub sky: Option<SceneSky>,
    /// The colour grade the scene asks for (split toning, contrast, vignette), when it says.
    pub grade: Option<crate::post::ColorGrade>,
}

/// Where a geometry nodes group's input gets its value: fixed, or one number per frame (keyed in Blender).
#[derive(Debug, Clone, PartialEq)]
pub enum GeoInputSource {
    Fixed(Value),
    Keyed { frame_start: i32, values: Vec<f32> },
}

/// A node whose mesh is made by a geometry nodes group (`geonodes.json`), with the values of the group's inputs by identifier.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoBinding {
    pub group: String,
    pub inputs: Vec<(String, GeoInputSource)>,
}

/// A Blender curve object with a round bevel, drawn by the engine as a tube (see [`geonodes::CurveSpec`]): the bevel factors say how
/// much of it is drawn (a line that draws itself on), fixed or keyed.
#[derive(Debug, Clone, PartialEq)]
pub struct CurveBinding {
    pub spec: geonodes::CurveSpec,
    pub start: GeoInputSource,
    pub end: GeoInputSource,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SceneNode {
    pub name: String,
    pub kind: NodeKind,
    pub parent: Option<usize>,
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub mesh: Option<String>,
    pub skeletal: Option<String>,
    pub camera: Option<CameraInfo>,
    pub light: Option<LightInfo>,
    pub animated: bool,
    pub geonodes: Option<GeoBinding>,
    pub curve: Option<CurveBinding>,
    /// The name of each submesh's material, for a mesh whose materials have keyed emission (see geonodes `strengths`).
    pub materials: Option<Vec<String>>,
    /// The object's game properties (its Blender custom properties named `rf_*`, without the prefix), for the game to read.
    pub props: Option<serde_json::Map<String, Value>>,
}

/// One animated node's samples: `CHANNELS` values per frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    pub node: usize,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Animation {
    pub fps: f32,
    pub frame_start: i32,
    pub frame_count: u32,
    pub tracks: Vec<Track>,
}

/// One channel of the post-process animation: an effect's property, or its on/off switch ("@enabled"), and the vector component
/// (0 for a scalar).
#[derive(Debug, Clone, PartialEq)]
pub struct PostChannel {
    pub effect: String,
    pub property: String,
    pub component: usize,
}

/// The post-process values that change over the scene (`post.rfpanim`): one value per channel per frame.
#[derive(Debug, Clone, PartialEq)]
pub struct PostAnimation {
    pub fps: f32,
    pub frame_start: i32,
    pub frame_count: u32,
    pub channels: Vec<PostChannel>,
    /// frame_count x channels.len() values, frame by frame.
    pub values: Vec<f32>,
}

impl PostAnimation {
    /// The length in seconds (0 for none).
    pub fn duration(&self) -> f32 {
        if self.frame_count > 0 && self.fps > 0.0 { self.frame_count as f32 / self.fps } else { 0.0 }
    }

    /// The frames either side of `seconds` (the animation loops) and the fraction from the first to the second. The count is not 0.
    fn frame_at(&self, seconds: f32) -> (usize, usize, f32) {
        let frames = self.frame_count as usize;
        let position = (seconds * self.fps).rem_euclid(frames as f32);
        let i0 = (position.floor() as usize).min(frames - 1);
        (i0, (i0 + 1) % frames, position - i0 as f32)
    }

    fn value(&self, frame: usize, channel: usize) -> f32 {
        self.values[frame * self.channels.len() + channel]
    }

    /// Whether an effect's on/off switch is animated.
    pub fn animates_switch(&self, effect: &str) -> bool {
        self.channels.iter().any(|c| c.effect == effect && c.property == ENABLED)
    }
}

fn take<'a>(bytes: &'a [u8], at: &mut usize, n: usize) -> Result<&'a [u8], SceneFileError> {
    let end = at.checked_add(n).filter(|&e| e <= bytes.len()).ok_or_else(|| bad("the post animation ends early"))?;
    let slice = &bytes[*at..end];
    *at = end;
    Ok(slice)
}

fn u32_le(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn read_text(bytes: &[u8], at: &mut usize) -> Result<String, SceneFileError> {
    let len = u32_le(take(bytes, at, 4)?, 0) as usize;
    String::from_utf8(take(bytes, at, len)?.to_vec()).map_err(|_| bad("a name in the post animation is not UTF-8"))
}

/// Reads a `post.rfpanim` file (see the Blender exporter's scenefmt.py for the layout).
pub fn parse_post_anim(bytes: &[u8]) -> Result<PostAnimation, SceneFileError> {
    let mut at = 0usize;
    let header = take(bytes, &mut at, 24)?;
    if &header[0..4] != POST_ANIM_MAGIC {
        return Err(bad("not a post animation file (bad magic)"));
    }
    let version = u32_le(header, 4);
    if version != POST_ANIM_VERSION {
        return Err(bad(format!("unsupported post animation version {version}")));
    }
    let fps = f32::from_le_bytes(header[8..12].try_into().unwrap());
    let frame_start = i32::from_le_bytes(header[12..16].try_into().unwrap());
    let frame_count = u32_le(header, 16);
    let channel_count = u32_le(header, 20) as usize;
    let mut channels = Vec::new();
    for _ in 0..channel_count {
        let effect = read_text(bytes, &mut at)?;
        let property = read_text(bytes, &mut at)?;
        let component = u32_le(take(bytes, &mut at, 4)?, 0) as usize;
        channels.push(PostChannel { effect, property, component });
    }
    let too_large = || bad("the post animation is too large");
    let count = (frame_count as usize).checked_mul(channel_count).ok_or_else(too_large)?;
    let raw = take(bytes, &mut at, count.checked_mul(4).ok_or_else(too_large)?)?;
    if at != bytes.len() {
        return Err(bad(format!("{} unexpected bytes after the post animation", bytes.len() - at)));
    }
    let values = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok(PostAnimation { fps, frame_start, frame_count, channels, values })
}

/// A scene folder's contents, read: the scene graph (the nodes), the camera, the frame range and the animation.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneFile {
    pub name: String,
    pub fps: f32,
    pub frame_start: i32,
    pub frame_end: i32,
    pub camera: usize,
    pub nodes: Vec<SceneNode>,
    pub animation: Option<Animation>,
    pub settings: SceneSettings,
    /// The post-process values that animate (the scene's `post.rfpanim`), when the scene has any.
    pub post_animation: Option<PostAnimation>,
}

fn number(value: &Value, what: &str) -> Result<f32, SceneFileError> {
    value.as_f64().map(|v| v as f32).ok_or_else(|| bad(format!("{what} is not a number")))
}

fn vec3_of(value: &Value, what: &str) -> Result<Vec3, SceneFileError> {
    let items = value.as_array().filter(|a| a.len() == 3).ok_or_else(|| bad(format!("{what} needs 3 numbers")))?;
    Ok(Vec3::new(number(&items[0], what)?, number(&items[1], what)?, number(&items[2], what)?))
}

fn field<'a>(object: &'a Value, key: &str) -> Option<&'a Value> {
    object.get(key).filter(|v| !v.is_null())
}

fn parse_camera(value: &Value) -> Result<CameraInfo, SceneFileError> {
    Ok(CameraInfo {
        fov_y_deg: number(&value["fov_y_deg"], "fov_y_deg")?,
        lens_mm: number(&value["lens_mm"], "lens_mm")?,
        sensor_mm: number(&value["sensor_mm"], "sensor_mm")?,
        near: number(&value["near"], "near")?,
        far: number(&value["far"], "far")?,
    })
}

fn parse_light(value: &Value) -> Result<LightInfo, SceneFileError> {
    Ok(LightInfo {
        kind: value["kind"].as_str().ok_or_else(|| bad("a light's kind is not text"))?.to_string(),
        color: vec3_of(&value["color"], "light colour")?,
        energy: number(&value["energy"], "energy")?,
        radius: number(&value["radius"], "radius")?,
        spot_angle_deg: number(&value["spot_angle_deg"], "spot_angle_deg")?,
        spot_blend: number(&value["spot_blend"], "spot_blend")?,
        range: field(value, "range").map(|r| number(r, "range")).transpose()?,
        shadows: value["shadows"].as_bool().unwrap_or(true),
        volumetric: value["volumetric"].as_bool().unwrap_or(true),
    })
}

fn parse_source(v: &Value) -> GeoInputSource {
    match v.get("values").and_then(|a| a.as_array()) {
        Some(list) => GeoInputSource::Keyed {
            frame_start: v["frame_start"].as_i64().unwrap_or(1) as i32,
            values: list.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect(),
        },
        None => GeoInputSource::Fixed(v.clone()),
    }
}

fn parse_geo_binding(value: &Value) -> Result<GeoBinding, SceneFileError> {
    let group = value["group"].as_str().ok_or_else(|| bad("a geometry nodes binding has no group"))?.to_string();
    let inputs = value["inputs"].as_object().into_iter().flatten().map(|(id, v)| (id.clone(), parse_source(v))).collect();
    Ok(GeoBinding { group, inputs })
}

fn parse_curve_binding(value: &Value) -> Result<CurveBinding, SceneFileError> {
    let mut splines = Vec::new();
    for spline in value["splines"].as_array().into_iter().flatten() {
        let points: Vec<Vec3> = spline["points"].as_array().into_iter().flatten().map(|p| vec3_of(p, "a curve point")).collect::<Result<_, _>>()?;
        splines.push((points, spline["cyclic"].as_bool().unwrap_or(false)));
    }
    let spec = geonodes::CurveSpec {
        splines,
        bevel_depth: number(&value["bevel_depth"], "bevel_depth")?,
        resolution: value["resolution"].as_u64().unwrap_or(4) as usize,
        material: field(value, "material").and_then(|m| m.as_str()).map(str::to_string),
    };
    Ok(CurveBinding { spec, start: parse_source(&value["start"]), end: parse_source(&value["end"]) })
}

fn parse_settings(value: &Value) -> Result<SceneSettings, SceneFileError> {
    if value.is_null() {
        return Ok(SceneSettings::default());
    }
    let mut post = Vec::new();
    for item in value["post"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        let effect = item["effect"].as_str().ok_or_else(|| bad("a post effect has no name"))?.to_string();
        let enabled = item["enabled"].as_bool().unwrap_or(false);
        let properties = item["properties"].as_object().map(|map| map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
        post.push(EffectSettings { effect, enabled, properties });
    }
    let tonemap = value["tonemap"]["transform"].as_str().map(|t| (t.to_string(), value["tonemap"]["exposure"].as_f64().unwrap_or(0.0) as f32));
    let sky = field(value, "sky").map(parse_sky).transpose()?;
    let grade = field(value, "grade").map(|g| {
        let num = |k: &str, d: f32| g[k].as_f64().map_or(d, |v| v as f32);
        let rgb = |k: &str| {
            let a = g[k].as_array();
            let at = |i: usize| a.and_then(|a| a.get(i)).and_then(Value::as_f64).map_or(1.0, |v| v as f32);
            [at(0), at(1), at(2)]
        };
        crate::post::ColorGrade {
            saturation: num("saturation", 1.0),
            contrast: num("contrast", 1.0),
            shadows: rgb("shadows"),
            highlights: rgb("highlights"),
            vignette: num("vignette", 0.0),
        }
    });
    Ok(SceneSettings { post, environment: value["environment"].as_str().map(str::to_string), tonemap, sky, grade })
}

/// The `sky` block of the settings. A value it does not have keeps the sky's default.
fn parse_sky(value: &Value) -> Result<SceneSky, SceneFileError> {
    if !value.is_object() {
        return Err(bad("the sky settings are not an object"));
    }
    let float = |from: &Value, key: &str, default: f32| from[key].as_f64().map_or(default, |v| v as f32);
    let kind = |from: &Value| from["type"].as_str().unwrap_or("").to_string();
    let mut s = SkySettings::default();
    s.time = float(value, "time", s.time);
    s.day = value["day"].as_i64().map_or(s.day, |v| v as i32);
    s.day_length = float(value, "day_length", s.day_length);
    s.latitude = float(value, "latitude", s.latitude);
    s.seed = value["seed"].as_u64().unwrap_or(s.seed);
    s.sun_intensity = float(value, "sun_intensity", s.sun_intensity);
    s.exposure_bias = float(value, "exposure_bias", s.exposure_bias);
    s.aerosol = float(value, "aerosol", s.aerosol);
    s.alien = float(value, "alien", s.alien);
    s.alien_hue = float(value, "alien_hue", s.alien_hue);
    s.stars_brightness = float(value, "stars", s.stars_brightness);
    s.cloud_brightness = float(value, "cloud_brightness", s.cloud_brightness);
    s.cloud_wind = float(value, "cloud_wind", s.cloud_wind);
    s.cloud_wind_direction = float(value, "cloud_wind_direction", s.cloud_wind_direction);
    s.cloud_motion_scale = float(value, "cloud_motion_scale", s.cloud_motion_scale);
    s.cloud_shadows = value["cloud_shadows"].as_bool().unwrap_or(s.cloud_shadows);

    if let Some(second) = field(value, "second_sun") {
        let sun = match kind(second).as_str() {
            "yellow" => Sun::yellow(),
            "red_dwarf" => Sun::red_dwarf(),
            "blue_giant" => Sun::blue_giant(),
            other => return Err(bad(format!("unknown sun type {other:?}"))),
        };
        s.suns.push(sun.at(float(second, "longitude", 0.0), float(second, "latitude", 0.0)));
    }
    // A scene that says nothing of its moon keeps the default one; `null` is no moon.
    if let Some(entry) = value.get("moon") {
        s.moons.clear();
        if !entry.is_null() {
            let mut moon = match kind(entry).as_str() {
                "pale" => Moon::pale(),
                "small_fast" => Moon::small_fast(),
                "large_slow" => Moon::large_slow(),
                other => return Err(bad(format!("unknown moon type {other:?}"))),
            };
            moon.radius = float(entry, "radius", moon.radius);
            moon.phase_override = entry["phase"].as_f64().map(|v| v as f32);
            s.moons.push(moon);
        }
    }
    if let Some(layers) = value["clouds"].as_array() {
        s.cloud_layers.clear();
        for layer in layers {
            let cloud = match kind(layer).as_str() {
                "cumulus" => CloudLayer::cumulus(),
                "stratus" => CloudLayer::stratus(),
                "cirrus" => CloudLayer::cirrus(),
                other => return Err(bad(format!("unknown cloud type {other:?}"))),
            };
            let mut cloud = cloud.with_coverage(float(layer, "coverage", cloud.coverage));
            cloud.density *= float(layer, "density_scale", 1.0);
            let height = float(layer, "height_scale", 1.0);
            cloud.base *= height;
            cloud.top *= height;
            s.cloud_layers.push(cloud);
        }
    }
    Ok(SceneSky { settings: s, ambient: float(value, "ambient", 1.0) })
}

/// Reads `scene.json` (the text of it). The animation is read by [`load_folder`].
pub fn parse_scene_json(bytes: &[u8]) -> Result<SceneFile, SceneFileError> {
    let doc: Value = serde_json::from_slice(bytes).map_err(|e| bad(format!("scene.json: {e}")))?;
    if doc["format"].as_str() != Some(SCENE_FORMAT) {
        return Err(bad("scene.json is not an RFSCENE file"));
    }
    if doc["version"].as_u64() != Some(SCENE_VERSION) {
        return Err(bad(format!("unsupported scene version {}", doc["version"])));
    }
    let raw_nodes = doc["nodes"].as_array().ok_or_else(|| bad("no nodes"))?;
    let mut nodes = Vec::with_capacity(raw_nodes.len());
    for (i, raw) in raw_nodes.iter().enumerate() {
        let name = raw["name"].as_str().unwrap_or("").to_string();
        let kind = match raw["type"].as_str() {
            Some("empty") => NodeKind::Empty,
            Some("mesh") => NodeKind::Mesh,
            Some("skeletal") => NodeKind::Skeletal,
            Some("camera") => NodeKind::Camera,
            Some("light") => NodeKind::Light,
            other => return Err(bad(format!("node {i} ({name:?}): unknown type {other:?}"))),
        };
        let parent = match raw["parent"].as_i64() {
            Some(-1) => None,
            Some(p) if p >= 0 && (p as usize) < i => Some(p as usize),
            other => return Err(bad(format!("node {i} ({name:?}): parent {other:?} must be -1 or an earlier node"))),
        };
        let r = &raw["rotation"];
        let rotation = r.as_array().filter(|a| a.len() == 4).ok_or_else(|| bad(format!("node {i}: rotation needs 4 numbers")))?;
        let q = Quat::from_xyzw(number(&rotation[0], "rotation")?, number(&rotation[1], "rotation")?, number(&rotation[2], "rotation")?, number(&rotation[3], "rotation")?);
        nodes.push(SceneNode {
            name,
            kind,
            parent,
            translation: vec3_of(&raw["translation"], "translation")?,
            rotation: q.normalize(),
            scale: vec3_of(&raw["scale"], "scale")?,
            mesh: field(raw, "mesh").and_then(|m| m.as_str()).map(str::to_string),
            skeletal: field(raw, "skeletal").and_then(|m| m.as_str()).map(str::to_string),
            camera: field(raw, "camera").map(parse_camera).transpose()?,
            light: field(raw, "light").map(parse_light).transpose()?,
            animated: raw["animated"].as_bool().unwrap_or(false),
            geonodes: field(raw, "geonodes").map(parse_geo_binding).transpose()?,
            curve: field(raw, "curve").map(parse_curve_binding).transpose()?,
            materials: field(raw, "materials").and_then(|m| m.as_array()).map(|a| a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect()),
            props: raw["props"].as_object().cloned(),
        });
    }
    let camera = doc["camera"].as_u64().ok_or_else(|| bad("no camera index"))? as usize;
    if nodes.get(camera).map(|n| n.kind) != Some(NodeKind::Camera) {
        return Err(bad(format!("the scene camera (node {camera}) is not a camera node")));
    }
    Ok(SceneFile {
        name: doc["name"].as_str().unwrap_or("").to_string(),
        fps: number(&doc["fps"], "fps")?,
        frame_start: doc["frame_start"].as_i64().unwrap_or(1) as i32,
        frame_end: doc["frame_end"].as_i64().unwrap_or(1) as i32,
        camera,
        nodes,
        animation: None,
        settings: parse_settings(&doc["settings"])?,
        post_animation: None,
    })
}

/// Reads an `.rfanim` file.
pub fn parse_anim(bytes: &[u8]) -> Result<Animation, SceneFileError> {
    if bytes.len() < 24 {
        return Err(bad("the animation file ends early"));
    }
    if &bytes[0..4] != ANIM_MAGIC {
        return Err(bad("not an .rfanim file (bad magic)"));
    }
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    if u32_at(4) != ANIM_VERSION {
        return Err(bad(format!("unsupported .rfanim version {}", u32_at(4))));
    }
    let fps = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let frame_start = i32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let frame_count = u32_at(16);
    let track_count = u32_at(20) as usize;
    let per_track = 4 + frame_count as usize * CHANNELS * 4;
    if bytes.len() != 24 + track_count * per_track {
        return Err(bad(format!("the animation file has {} bytes, expected {}", bytes.len(), 24 + track_count * per_track)));
    }
    let mut tracks = Vec::with_capacity(track_count);
    let mut at = 24;
    for _ in 0..track_count {
        let node = u32_at(at) as usize;
        at += 4;
        let mut values = Vec::with_capacity(frame_count as usize * CHANNELS);
        for _ in 0..frame_count as usize * CHANNELS {
            values.push(f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
            at += 4;
        }
        tracks.push(Track { node, values });
    }
    Ok(Animation { fps, frame_start, frame_count, tracks })
}

/// Reads a scene folder: `scene.json`, and the animation it names (if any).
pub fn load_folder(dir: impl AsRef<Path>) -> Result<SceneFile, SceneFileError> {
    let dir = dir.as_ref();
    let mut file = parse_scene_json(&fs::read(dir.join("scene.json"))?)?;
    let json: Value = serde_json::from_slice(&fs::read(dir.join("scene.json"))?).map_err(|e| bad(format!("scene.json: {e}")))?;
    if let Some(name) = json["animation"].as_str() {
        let animation = parse_anim(&fs::read(dir.join(name))?)?;
        for track in &animation.tracks {
            if track.node >= file.nodes.len() {
                return Err(bad(format!("an animation track is for node {}, which the scene does not have", track.node)));
            }
        }
        file.animation = Some(animation);
    }
    if let Some(name) = json["settings"]["animation"].as_str() {
        file.post_animation = Some(parse_post_anim(&fs::read(dir.join(name))?)?);
    }
    Ok(file)
}

/// The geometry nodes of a scene: the library, and each node they make a mesh for.
struct GeoState {
    library: Rc<GeoLibrary>,
    items: Vec<GeoItem>,
    /// Meshes that were replaced, for the renderer to release (see [`SceneInstance::take_retired`]).
    retired: Vec<Rc<Mesh>>,
    fps: f32,
    frame_start: i32,
    frames: u32,
    /// The library's own problems have been reported.
    reported: bool,
}

enum GeoKind {
    Graph(GeoBinding),
    Curve(CurveBinding),
    /// A loaded mesh whose materials' emission is keyed: it is drawn again each frame with that frame's strengths.
    Material { base: Rc<Mesh>, names: Vec<String> },
}

/// Where the scene is seen from, for the geometry nodes: a swept line is never narrower than about a pixel, so it does not flicker.
#[derive(Debug, Clone, Copy)]
pub struct GeoView {
    /// The camera's position, in the scene's world space.
    pub eye: Vec3,
    /// Its vertical field of view in radians, and the picture's height in pixels.
    pub fov_y: f32,
    pub height_px: f32,
}

/// Half the narrowest line, in pixels (a line is drawn at least twice this wide).
const MIN_LINE_HALF_PIXELS: f32 = 0.75;

struct GeoItem {
    node: NodeId,
    name: String,
    kind: GeoKind,
    /// The frame the node's mesh was last brought up to.
    frame: Option<i32>,
    /// What the node's mesh was made from.
    built: Option<GeoBuilt>,
    /// The last problem reported for this node (a graph that cannot be evaluated is reported once).
    problem: Option<String>,
}

/// What a node's mesh was last made from, to tell whether making it again would give anything else.
struct GeoBuilt {
    inputs: HashMap<String, InputValue>,
    frame: i32,
    min_half: f32,
    narrowest: f32,
    time_used: bool,
    /// Each material of the mesh, with its keyed strength.
    strengths: Vec<(String, Option<f32>)>,
}

impl GeoBuilt {
    fn same_as(&self, library: &geonodes::Library, inputs: &HashMap<String, InputValue>, frame: i32, min_half: f32) -> bool {
        (!self.time_used || self.frame == frame)
            && (self.min_half == min_half || (self.min_half <= self.narrowest && min_half <= self.narrowest))
            && self.inputs == *inputs
            && self.strengths.iter().all(|(name, strength)| library.strength_at(name, frame) == *strength)
    }
}

/// A group input's value from the file's JSON.
fn geo_input_value(v: &Value) -> Option<InputValue> {
    match v {
        Value::Number(n) => n.as_f64().map(|x| InputValue::Float(x as f32)),
        Value::Bool(b) => Some(InputValue::Float(if *b { 1.0 } else { 0.0 })),
        Value::String(s) => Some(InputValue::Text(s.clone())),
        Value::Array(a) if a.len() >= 3 => Some(InputValue::Vec3(Vec3::new(a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32))),
        _ => None,
    }
}

/// A scene built into a [`SceneGraph`]: the node ids (for each node of the file), the camera, and what the animation drives.
pub struct SceneInstance {
    /// The root that turns Blender's coordinates into the engine's (every node is under it).
    pub root: NodeId,
    /// The graph's node for each node of the file.
    pub nodes: Vec<Option<NodeId>>,
    /// The scene's camera (the node the file names), and its lens as the file has it.
    pub camera: NodeId,
    pub camera_info: CameraInfo,
    /// The file's nodes that were not loaded (a skeletal node with no file), for the caller to report.
    pub skipped: Vec<String>,
    file_nodes: Vec<SceneNode>,
    animation: Option<Animation>,
    /// The scene's settings (post-process effects, environment): for the caller to apply (see [`apply_post_settings`]).
    pub settings: SceneSettings,
    /// The post-process values that animate, for [`apply_post`](Self::apply_post).
    pub post_animation: Option<PostAnimation>,
    geo: Option<GeoState>,
}

/// The rotation that turns Blender's Z-up coordinates into the engine's Y-up ones: Blender (x, y, z) is the engine's (x, z, -y).
pub fn blender_to_engine() -> Mat4 {
    Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2)
}

/// Builds the scene into `scene`: a root (the coordinate change), every node under it, and each mesh file loaded once and shared.
/// `folder` is where the files are (the meshes are read from it).
pub fn instantiate(scene: &mut SceneGraph, folder: impl AsRef<Path>, file: &SceneFile) -> Result<SceneInstance, SceneFileError> {
    let folder: PathBuf = folder.as_ref().to_path_buf();
    let root = scene.add(format!("Scene {}", file.name), None).ok_or_else(|| bad("cannot make the scene root"))?;
    if let Some(node) = scene.get_mut(root) {
        node.transform = Transform::from_matrix(blender_to_engine());
    }
    let mut meshes: HashMap<String, Rc<Mesh>> = HashMap::new();
    let mut ids: Vec<Option<NodeId>> = Vec::with_capacity(file.nodes.len());
    let mut skipped = Vec::new();
    let mut bindings: Vec<(NodeId, String, GeoKind)> = Vec::new();
    let mut material_nodes: Vec<(NodeId, String, Rc<Mesh>, Vec<String>)> = Vec::new();
    let mut camera = None;
    let mut camera_info = None;
    for (index, node) in file.nodes.iter().enumerate() {
        let parent = match node.parent {
            Some(p) => ids[p].or(Some(root)),
            None => Some(root),
        };
        if node.kind == NodeKind::Skeletal && node.skeletal.is_none() {
            skipped.push(node.name.clone());
            ids.push(None);
            continue;
        }
        let id = scene.add(node.name.clone(), parent).ok_or_else(|| bad(format!("node {index} ({:?}) cannot be added", node.name)))?;
        if let Some(graph_node) = scene.get_mut(id) {
            graph_node.transform = Transform { translation: node.translation, rotation: node.rotation, scale: node.scale };
        }
        if let Some(mesh_file) = &node.mesh {
            let mesh = match meshes.get(mesh_file) {
                Some(mesh) => mesh.clone(),
                None => {
                    let loaded = rfmesh::load(folder.join(mesh_file)).map_err(|e| bad(format!("{mesh_file}: {e}")))?;
                    let mesh = loaded.into_iter().next().ok_or_else(|| bad(format!("{mesh_file} holds no mesh")))?.mesh;
                    meshes.insert(mesh_file.clone(), mesh.clone());
                    mesh
                }
            };
            if let Some(names) = &node.materials {
                material_nodes.push((id, node.name.clone(), mesh.clone(), names.clone()));
            }
            if let Some(graph_node) = scene.get_mut(id) {
                graph_node.add_component(StaticMeshComponent::new(mesh));
            }
        }
        if let Some(skel_file) = &node.skeletal {
            // The node's own transform places it (the file's is the same armature's). Its clip is posed from the scene's time
            // (see `apply`), not advanced by the graph.
            let loaded = rfskel::load(folder.join(skel_file)).map_err(|e| bad(format!("{skel_file}: {e}")))?;
            let mut component = SkeletalMeshComponent::new(Rc::new(loaded.skinned));
            component.speed = 0.0;
            component.looping = false;
            if let Some(graph_node) = scene.get_mut(id) {
                graph_node.add_component(component);
            }
        }
        if let Some(info) = node.camera {
            let mut lens = CameraComponent::new(info.fov_y_deg, info.near, info.far);
            lens.sensor_height_mm = info.sensor_mm;
            if let Some(graph_node) = scene.get_mut(id) {
                graph_node.add_component(lens);
            }
            if index == file.camera {
                camera = Some(id);
                camera_info = Some(info);
            }
        }
        if let Some(light) = &node.light {
            let component = light_component(light);
            if let Some(graph_node) = scene.get_mut(id) {
                graph_node.add_component(component);
            }
        }
        if let Some(binding) = &node.geonodes {
            bindings.push((id, node.name.clone(), GeoKind::Graph(binding.clone())));
        }
        if let Some(curve) = &node.curve {
            bindings.push((id, node.name.clone(), GeoKind::Curve(curve.clone())));
        }
        ids.push(Some(id));
    }
    let geo = if bindings.is_empty() && material_nodes.is_empty() {
        None
    } else {
        let bytes = fs::read(folder.join("geonodes.json")).map_err(|e| bad(format!("geonodes.json: {e}")))?;
        let library = GeoLibrary::parse(&bytes, &folder).map_err(bad)?;
        for (node, name, base, names) in material_nodes {
            if names.iter().any(|n| library.strengths.contains_key(n)) {
                bindings.push((node, name, GeoKind::Material { base, names }));
            }
        }
        let frames = file.animation.as_ref().map(|a| a.frame_count).unwrap_or((file.frame_end - file.frame_start + 1).max(1) as u32);
        let items = bindings.into_iter().map(|(node, name, kind)| GeoItem { node, name, kind, frame: None, built: None, problem: None }).collect();
        Some(GeoState { library: Rc::new(library), items, retired: Vec::new(), fps: file.fps, frame_start: file.frame_start, frames, reported: false })
    };
    let camera = camera.ok_or_else(|| bad("the scene camera was not made"))?;
    let camera_info = camera_info.ok_or_else(|| bad("the scene camera has no lens"))?;
    scene.set_active_camera(Some(camera));
    Ok(SceneInstance { root, nodes: ids, camera, camera_info, skipped, file_nodes: file.nodes.clone(), animation: file.animation.clone(), settings: file.settings.clone(), post_animation: file.post_animation.clone(), geo })
}

/// The engine's light for a lamp: a sun is directional, a spot a cone, a point (or an area lamp) a point light.
fn light_component(light: &LightInfo) -> LightComponent {
    let range = light.range.unwrap_or(DEFAULT_POINT_RANGE);
    let mut component = match light.kind.as_str() {
        "sun" => LightComponent::directional(light.color, light.energy),
        "spot" => LightComponent::spot(light.color, light.energy * POINT_WATTS_TO_INTENSITY, range, light.spot_angle_deg * (1.0 - light.spot_blend), light.spot_angle_deg),
        _ => {
            if light.radius > 0.0 {
                LightComponent::sphere(light.color, light.energy * POINT_WATTS_TO_INTENSITY, range, light.radius)
            } else {
                LightComponent::point(light.color, light.energy * POINT_WATTS_TO_INTENSITY, range)
            }
        }
    };
    component.casts_shadows = light.shadows;
    component.volumetric = light.volumetric;
    component
}

/// Applies the scene's post-process settings to the stack: each effect's switch, and each property (its kind decides the value's
/// type: an enum takes an option's index or its name). Returns what could not be applied (an unknown effect or property), for the
/// caller to report.
pub fn apply_post_settings(post: &mut PostStack, settings: &SceneSettings) -> Vec<String> {
    let mut problems = Vec::new();
    // The scene owns its look: one without a grade is shown ungraded (nothing carries over from the scene before).
    post.set_grade(settings.grade.unwrap_or_default());
    for item in &settings.post {
        let Some(index) = post.effects().iter().position(|(name, _)| *name == item.effect) else {
            problems.push(format!("no post effect named {:?}", item.effect));
            continue;
        };
        post.set_enabled_of(index, item.enabled);
        let properties = post.properties_of(index);
        for (name, value) in &item.properties {
            let Some(property) = properties.iter().find(|p| p.desc.name == name) else {
                problems.push(format!("{}: no property {name:?}", item.effect));
                continue;
            };
            let Some(typed) = typed_value(&property.desc.kind, value) else {
                problems.push(format!("{}: {name:?} needs a value of its kind, got {value}", item.effect));
                continue;
            };
            if !post.set_property_of(index, property.desc.name, typed) {
                problems.push(format!("{}: {name:?} was not applied", item.effect));
            }
        }
    }
    problems
}

/// Writes the post-process animation at `seconds` into the stack: the exposure, and each animated switch and property. A continuous value is blended
/// between the two frames around `seconds`; a switch, bool, int or enum takes the nearer frame. Returns what could not be applied
/// (an unknown effect or property), for the caller to report.
pub fn apply_post_animation(post: &mut PostStack, anim: &PostAnimation, seconds: f32) -> Vec<String> {
    let mut problems = Vec::new();
    if anim.frame_count == 0 {
        return problems;
    }
    let (i0, i1, t) = anim.frame_at(seconds);
    let near = if t < 0.5 { i0 } else { i1 };
    // The channels of one property are consecutive: each run is one property (or one switch).
    let mut start = 0;
    while start < anim.channels.len() {
        let first = &anim.channels[start];
        let mut end = start + 1;
        while end < anim.channels.len() && anim.channels[end].effect == first.effect && anim.channels[end].property == first.property {
            end += 1;
        }
        let channels = start..end;
        start = end;
        if first.effect == VIEW && first.property == EXPOSURE {
            let a = anim.value(i0, channels.start);
            let stops = a + (anim.value(i1, channels.start) - a) * t;
            post.set_exposure(2.0f32.powf(stops));
            continue;
        }
        let Some(index) = post.effects().iter().position(|(name, _)| *name == first.effect) else {
            problems.push(format!("no post effect named {:?}", first.effect));
            continue;
        };
        if first.property == ENABLED {
            post.set_enabled_of(index, anim.value(near, channels.start) >= 0.5);
            continue;
        }
        let properties = post.properties_of(index);
        let Some(property) = properties.iter().find(|p| p.desc.name == first.property.as_str()) else {
            problems.push(format!("{}: no property {:?}", first.effect, first.property));
            continue;
        };
        let kind = &property.desc.kind;
        let discrete = matches!(kind, PropertyKind::Bool | PropertyKind::Int { .. } | PropertyKind::Enum { .. });
        let parts: Vec<f32> = channels
            .map(|c| if discrete { anim.value(near, c) } else { anim.value(i0, c) + (anim.value(i1, c) - anim.value(i0, c)) * t })
            .collect();
        match typed_from_parts(kind, &parts) {
            Some(typed) => {
                if !post.set_property_of(index, property.desc.name, typed) {
                    problems.push(format!("{}: {:?} was not applied", first.effect, first.property));
                }
            }
            None => problems.push(format!("{}: {:?} needs a value of its kind", first.effect, first.property)),
        }
    }
    problems
}

/// The value for a property of `kind` from its channels' numbers (a vector takes one per component).
fn typed_from_parts(kind: &PropertyKind, parts: &[f32]) -> Option<PropertyValue> {
    let first = *parts.first()?;
    match kind {
        PropertyKind::Bool => typed_value(kind, &Value::Bool(first >= 0.5)),
        PropertyKind::Vector { .. } => typed_value(kind, &Value::Array(parts.iter().map(|&v| Value::from(v as f64)).collect())),
        _ => typed_value(kind, &Value::from(first as f64)),
    }
}

/// The value for a property of `kind`, from a JSON value. None when the value does not fit the kind.
fn typed_value(kind: &PropertyKind, value: &Value) -> Option<PropertyValue> {
    let number = value.as_f64();
    match kind {
        PropertyKind::Bool => value.as_bool().map(PropertyValue::Bool),
        PropertyKind::Int { .. } => number.map(|v| PropertyValue::Int(v.round() as i32)),
        PropertyKind::Float { .. } => number.map(|v| PropertyValue::Float(v as f32)),
        PropertyKind::Enum { options } => match value {
            Value::String(name) => options.iter().position(|o| o.eq_ignore_ascii_case(name)).map(PropertyValue::Enum),
            _ => number.map(|v| PropertyValue::Enum((v.round().max(0.0) as usize).min(options.len().saturating_sub(1)))),
        },
        PropertyKind::Vector { components, .. } => {
            let items = value.as_array().filter(|a| a.len() == *components)?;
            let parts: Vec<f32> = items.iter().map(|v| v.as_f64().map(|f| f as f32)).collect::<Option<_>>()?;
            Some(match components {
                2 => PropertyValue::Vec2([parts[0], parts[1]]),
                3 => PropertyValue::Vec3([parts[0], parts[1], parts[2]]),
                _ => PropertyValue::Vec4([parts[0], parts[1], parts[2], parts[3]]),
            })
        }
    }
}

fn intensity_for(kind: &str, energy: f32) -> f32 {
    if kind == "sun" { energy } else { energy * POINT_WATTS_TO_INTENSITY }
}

impl SceneInstance {
    /// The animation's length in seconds (0 for a scene without one): the longer of the node and post-process animations.
    pub fn duration(&self) -> f32 {
        let nodes = match &self.animation {
            Some(a) if a.frame_count > 0 && a.fps > 0.0 => a.frame_count as f32 / a.fps,
            _ => 0.0,
        };
        nodes.max(self.post_animation.as_ref().map_or(0.0, PostAnimation::duration))
    }

    /// Writes the post-process animation at `seconds` into the stack (see [`apply_post_animation`]). Call it every frame.
    pub fn apply_post(&self, post: &mut PostStack, seconds: f32) -> Vec<String> {
        match &self.post_animation {
            Some(anim) => apply_post_animation(post, anim, seconds),
            None => Vec::new(),
        }
    }

    /// Makes the meshes of the scene's geometry nodes and curves for the frame at `seconds` (the time loops like the animation's), when the
    /// frame has changed: each node's group is evaluated with its inputs at that frame, or its curve drawn as far as its bevel factors
    /// say, and the mesh replaces the node's last. `view` says where the scene is seen from, so a line is never thinner than a pixel.
    /// Returns what could not be made (a graph the engine cannot evaluate, reported once for each). Call it every frame, after
    /// [`apply`](Self::apply).
    pub fn update_geometry(&mut self, scene: &mut SceneGraph, seconds: f32, view: Option<GeoView>) -> Vec<String> {
        let mut problems = Vec::new();
        let Some(geo) = &mut self.geo else { return problems };
        let position = (seconds * geo.fps).rem_euclid(geo.frames.max(1) as f32);
        let frame = geo.frame_start + position.floor() as i32;
        let library = geo.library.clone();
        if !geo.reported {
            geo.reported = true;
            problems.extend(library.problems.iter().cloned());
        }
        for item in &mut geo.items {
            if item.frame == Some(frame) {
                continue;
            }
            let Some(node) = scene.get(item.node) else { continue };
            // A node drawn at a vanishing scale is hidden: it is not evaluated until it shows.
            let scale = node.transform.scale;
            let scale = (scale.x * scale.y * scale.z).abs().cbrt();
            if scale < 0.01 {
                continue;
            }
            item.frame = Some(frame);
            // Half the narrowest line, in the node's own space: so many pixels at the node's distance from the camera.
            let min_half = match view {
                Some(v) => {
                    let distance = (node.world().w_axis.truncate() - v.eye).length().max(0.01);
                    MIN_LINE_HALF_PIXELS * 2.0 * distance * (v.fov_y * 0.5).tan() / v.height_px.max(1.0) / scale
                }
                None => 0.0,
            };
            let at = |source: &GeoInputSource| -> Option<f32> {
                match source {
                    GeoInputSource::Fixed(v) => v.as_f64().map(|x| x as f32),
                    GeoInputSource::Keyed { frame_start, values } if !values.is_empty() => Some(values[((frame - frame_start).max(0) as usize).min(values.len() - 1)]),
                    GeoInputSource::Keyed { .. } => None,
                }
            };
            // What this frame's mesh is made from: a graph's inputs, or how far a curve is drawn.
            let mut inputs = HashMap::new();
            match &item.kind {
                GeoKind::Curve(curve) => {
                    inputs.insert("start".to_string(), InputValue::Float(at(&curve.start).unwrap_or(0.0)));
                    inputs.insert("end".to_string(), InputValue::Float(at(&curve.end).unwrap_or(1.0)));
                }
                GeoKind::Graph(binding) => {
                    for (id, source) in &binding.inputs {
                        let value = match source {
                            GeoInputSource::Fixed(v) => geo_input_value(v),
                            keyed => at(keyed).map(InputValue::Float),
                        };
                        if let Some(value) = value {
                            inputs.insert(id.clone(), value);
                        }
                    }
                }
                GeoKind::Material { .. } => {}
            }
            // The same as the mesh the node has: keep it.
            if item.built.as_ref().is_some_and(|built| built.same_as(&library, &inputs, frame, min_half)) {
                continue;
            }
            item.built = None;
            let strengths = |names: &[String]| names.iter().map(|n| (n.clone(), library.strength_at(n, frame))).collect::<Vec<_>>();
            let made: Result<(Mesh, GeoBuilt), String> = match &item.kind {
                GeoKind::Curve(curve) => {
                    let end_of = |key: &str| match inputs.get(key) {
                        Some(InputValue::Float(x)) => *x,
                        _ => 0.0,
                    };
                    let evaluated = geonodes::evaluate_curve(&curve.spec, end_of("start"), end_of("end"), min_half);
                    let mesh = geonodes::to_mesh(&evaluated, &library, &item.name, frame);
                    Ok((mesh, GeoBuilt { frame, min_half, narrowest: evaluated.narrowest, time_used: false, strengths: strengths(&evaluated.materials), inputs }))
                }
                GeoKind::Graph(binding) => geonodes::evaluate(&library, &binding.group, &inputs, frame as f32, geo.fps, min_half).map(|e| {
                    let mesh = geonodes::to_mesh(&e, &library, &item.name, frame);
                    (mesh, GeoBuilt { frame, min_half, narrowest: e.narrowest, time_used: e.time_used, strengths: strengths(&e.materials), inputs })
                }),
                GeoKind::Material { base, names } => {
                    let mut mesh = Mesh { name: base.name.clone(), vertices: base.vertices.clone(), indices: base.indices.clone(), submeshes: base.submeshes.clone() };
                    for (submesh, name) in mesh.submeshes.iter_mut().zip(names) {
                        if let (Some(factors), Some(strength)) = (submesh.factors.as_mut(), library.strength_at(name, frame)) {
                            factors.emissive_strength = strength;
                        }
                    }
                    Ok((mesh, GeoBuilt { frame, min_half, narrowest: f32::INFINITY, time_used: false, strengths: strengths(names), inputs }))
                }
            };
            let (mesh, built) = match made {
                Ok(m) => m,
                Err(e) => {
                    let message = format!("{}: {e}", item.name);
                    if item.problem.as_deref() != Some(message.as_str()) {
                        problems.push(message.clone());
                        item.problem = Some(message);
                    }
                    continue;
                }
            };
            let Some(node) = scene.get_mut(item.node) else { continue };
            item.built = Some(built);
            if mesh.indices.is_empty() {
                if let Some(old) = node.static_mesh_mut() {
                    geo.retired.push(old.mesh.clone());
                }
                node.remove_static_mesh();
            } else {
                let mesh = Rc::new(mesh);
                match node.static_mesh_mut() {
                    Some(component) => geo.retired.push(component.set_mesh(mesh)),
                    None => {
                        node.add_component(StaticMeshComponent::dynamic(mesh));
                    }
                }
            }
        }
        problems
    }

    /// The meshes `update_geometry` replaced since the last call: the renderer should release them
    /// ([`Renderer3d::release_mesh`](crate::render3d::Renderer3d::release_mesh)).
    /// The graph's node for the file's node called `name` (the first, if several have it).
    pub fn node_named(&self, name: &str) -> Option<NodeId> {
        let index = self.file_nodes.iter().position(|n| n.name == name)?;
        self.nodes.get(index).copied().flatten()
    }

    /// The graph nodes whose file names start with `prefix`, with those names.
    pub fn nodes_with_prefix(&self, prefix: &str) -> Vec<(String, NodeId)> {
        let mut out = Vec::new();
        for (index, node) in self.file_nodes.iter().enumerate() {
            if node.name.starts_with(prefix)
                && let Some(Some(id)) = self.nodes.get(index)
            {
                out.push((node.name.clone(), *id));
            }
        }
        out
    }

    /// The file's custom property `key` (an `rf_*` property, without the prefix) of the node called `name`.
    pub fn prop_of(&self, name: &str, key: &str) -> Option<&serde_json::Value> {
        self.file_nodes.iter().find(|n| n.name == name)?.props.as_ref()?.get(key)
    }

    pub fn take_retired(&mut self) -> Vec<Rc<Mesh>> {
        self.geo.as_mut().map(|g| std::mem::take(&mut g.retired)).unwrap_or_default()
    }

    /// Whether the scene has geometry nodes.
    pub fn has_geometry_nodes(&self) -> bool {
        self.geo.is_some()
    }

    /// Whether the scene animates an effect's on/off switch.
    pub fn animates_switch(&self, effect: &str) -> bool {
        self.post_animation.as_ref().is_some_and(|a| a.animates_switch(effect))
    }

    /// Writes the animation at `seconds` into the scene: each animated node's transform, the camera's field of view (its lens
    /// track, against the lens the file gives) and each light's colour and intensity. The time loops over the animation.
    /// Returns false when there is no animation. Call it every frame, before the scene is updated.
    pub fn apply(&self, scene: &mut SceneGraph, seconds: f32) -> bool {
        // Each skinned character's first clip runs from the scene's first frame.
        for (node, id) in self.file_nodes.iter().zip(&self.nodes) {
            if let (NodeKind::Skeletal, Some(id)) = (node.kind, *id)
                && let Some(skeletal) = scene.get_mut(id).and_then(|n| n.skeletal_mut())
            {
                skeletal.seek(seconds);
            }
        }
        let Some(animation) = &self.animation else { return false };
        if animation.frame_count == 0 {
            return false;
        }
        let frames = animation.frame_count as f32;
        let position = (seconds * animation.fps).rem_euclid(frames);
        let i0 = (position.floor() as usize).min(animation.frame_count as usize - 1);
        let i1 = (i0 + 1) % animation.frame_count as usize;
        let t = position - i0 as f32;
        for track in &animation.tracks {
            let Some(Some(id)) = self.nodes.get(track.node).copied() else { continue };
            let row = |i: usize| &track.values[i * CHANNELS..(i + 1) * CHANNELS];
            let (a, b) = (row(i0), row(i1));
            let lerp3 = |o: usize| Vec3::new(a[o], a[o + 1], a[o + 2]).lerp(Vec3::new(b[o], b[o + 1], b[o + 2]), t);
            let rotation = Quat::from_xyzw(a[3], a[4], a[5], a[6]).normalize().slerp(Quat::from_xyzw(b[3], b[4], b[5], b[6]).normalize(), t);
            let node = &self.file_nodes[track.node];
            if let Some(graph_node) = scene.get_mut(id) {
                graph_node.transform = Transform { translation: lerp3(0), rotation, scale: lerp3(7) };
                if let (Some(camera), Some(info)) = (graph_node.camera_mut(), node.camera) {
                    let lens = a[10] + (b[10] - a[10]) * t;
                    if lens > 0.0 {
                        // The vertical field of view for this lens, from the one the file gives (fov scales with the tangent).
                        let base = info.fov_y_deg.to_radians() * 0.5;
                        let scaled = (base.tan() * info.lens_mm / lens).atan();
                        camera.fov_y = scaled * 2.0;
                    }
                }
                if let (Some(light), Some(info)) = (graph_node.light_mut(), node.light.as_ref()) {
                    light.color = Vec3::new(a[12], a[13], a[14]).lerp(Vec3::new(b[12], b[13], b[14]), t);
                    let energy = a[15] + (b[15] - a[15]) * t;
                    light.intensity = intensity_for(&info.kind, energy);
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const JSON: &str = r#"{
        "format": "RFSCENE", "version": 1, "name": "Test", "units": "blender", "fps": 24.0,
        "frame_start": 1, "frame_end": 3, "camera": 1, "animation": "scene.rfanim",
        "nodes": [
          {"name": "Thing", "type": "mesh", "parent": -1, "translation": [1, 2, 3], "rotation": [0, 0, 0, 1],
           "scale": [1, 1, 1], "mesh": "Thing.rfmesh", "skeletal": null, "camera": null, "light": null, "animated": true},
          {"name": "Cam", "type": "camera", "parent": -1, "translation": [0, -9, 1], "rotation": [0, 0, 0, 1],
           "scale": [1, 1, 1], "mesh": null, "skeletal": null,
           "camera": {"fov_y_deg": 39.6, "lens_mm": 50.0, "sensor_mm": 36.0, "near": 0.1, "far": 300.0}, "light": null, "animated": true},
          {"name": "Key", "type": "light", "parent": 0, "translation": [0, 0, 0], "rotation": [0, 0, 0, 1],
           "scale": [1, 1, 1], "mesh": null, "skeletal": null, "camera": null,
           "light": {"kind": "point", "color": [1, 1, 1], "energy": 1000.0, "radius": 0.0, "spot_angle_deg": 0.0,
                     "spot_blend": 0.0, "range": null, "shadows": true}, "animated": false}
        ]
    }"#;

    #[test]
    fn the_sky_block_makes_sky_settings() {
        let sky = r#"{"post": [], "environment": null, "sky": {"time": 17.0, "ambient": 0.5, "alien": 0.25,
            "second_sun": {"type": "red_dwarf", "longitude": 20.0, "latitude": 3.0}, "moon": null,
            "clouds": [{"type": "cirrus", "coverage": 0.3}]}}"#;
        let parsed = parse_settings(&serde_json::from_str(sky).unwrap()).unwrap().sky.unwrap();
        assert_eq!((parsed.settings.time, parsed.ambient, parsed.settings.alien), (17.0, 0.5, 0.25));
        assert_eq!(parsed.settings.suns, vec![Sun::yellow(), Sun::red_dwarf().at(20.0, 3.0)]);
        assert!(parsed.settings.moons.is_empty());
        assert_eq!(parsed.settings.cloud_layers, vec![CloudLayer::cirrus().with_coverage(0.3)]);

        let none = r#"{"post": [], "environment": null, "sky": null}"#;
        assert!(parse_settings(&serde_json::from_str(none).unwrap()).unwrap().sky.is_none());
        let bad_sun = r#"{"sky": {"second_sun": {"type": "green"}}}"#;
        assert!(parse_settings(&serde_json::from_str(bad_sun).unwrap()).is_err());
    }

    fn anim_bytes(frames: u32, tracks: &[(u32, Vec<f32>)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RFAN");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&24.0f32.to_le_bytes());
        out.extend_from_slice(&1i32.to_le_bytes());
        out.extend_from_slice(&frames.to_le_bytes());
        out.extend_from_slice(&(tracks.len() as u32).to_le_bytes());
        for (node, values) in tracks {
            out.extend_from_slice(&node.to_le_bytes());
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    fn row(x: f32, lens: f32) -> Vec<f32> {
        vec![x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, lens, 36.0, 1.0, 1.0, 1.0, 1000.0]
    }

    #[test]
    fn the_json_is_read() {
        let file = parse_scene_json(JSON.as_bytes()).unwrap();
        assert_eq!(file.nodes.len(), 3);
        assert_eq!(file.camera, 1);
        assert_eq!(file.nodes[2].parent, Some(0));
        assert_eq!(file.nodes[1].kind, NodeKind::Camera);
        assert_eq!(file.nodes[2].light.as_ref().unwrap().kind, "point");
    }

    #[test]
    fn a_camera_index_must_be_a_camera() {
        let bad_json = JSON.replace("\"camera\": 1", "\"camera\": 0");
        assert!(parse_scene_json(bad_json.as_bytes()).is_err());
    }

    #[test]
    fn a_parent_must_come_before_its_child() {
        let bad_json = JSON.replace("\"parent\": 0", "\"parent\": 2");
        assert!(parse_scene_json(bad_json.as_bytes()).is_err());
    }

    #[test]
    fn the_animation_is_read_and_checked() {
        let bytes = anim_bytes(2, &[(0, [row(0.0, 50.0), row(1.0, 50.0)].concat())]);
        let anim = parse_anim(&bytes).unwrap();
        assert_eq!(anim.frame_count, 2);
        assert_eq!(anim.tracks[0].values.len(), 2 * CHANNELS);
        assert!(parse_anim(&bytes[..bytes.len() - 4]).is_err(), "a short file is refused");
        let mut wrong = bytes.clone();
        wrong[0] = b'X';
        assert!(parse_anim(&wrong).is_err());
    }

    #[test]
    fn the_animation_loops_and_interpolates() {
        let file_json = parse_scene_json(JSON.as_bytes()).unwrap();
        let mut scene = SceneGraph::new();
        // Build the instance without meshes: the mesh node needs its file, so this test drops it.
        let mut file = file_json.clone();
        file.nodes[0].mesh = None;
        file.animation = Some(Animation {
            fps: 24.0,
            frame_start: 1,
            frame_count: 2,
            tracks: vec![Track { node: 0, values: [row(0.0, 50.0), row(2.0, 100.0)].concat() }, Track { node: 1, values: [row(0.0, 50.0), row(0.0, 100.0)].concat() }],
        });
        let instance = instantiate(&mut scene, std::env::temp_dir(), &file).unwrap();
        // Halfway between frame 0 and frame 1: x is 1.0.
        instance.apply(&mut scene, 0.5 / 24.0);
        let thing = scene.get(instance.nodes[0].unwrap()).unwrap();
        assert!((thing.transform.translation.x - 1.0).abs() < 1e-4);
        // The loop: one whole duration later is the same time.
        instance.apply(&mut scene, 0.5 / 24.0 + instance.duration());
        let thing = scene.get(instance.nodes[0].unwrap()).unwrap();
        assert!((thing.transform.translation.x - 1.0).abs() < 1e-4);
        // The lens doubles: the field of view narrows (not by half, since it is a tangent).
        instance.apply(&mut scene, 0.0);
        let before = scene.get(instance.camera).unwrap().camera().unwrap().fov_y;
        instance.apply(&mut scene, 1.0 / 24.0);
        let after = scene.get(instance.camera).unwrap().camera().unwrap().fov_y;
        assert!(after < before);
    }

    #[test]
    fn blender_up_becomes_the_engine_up() {
        let m = blender_to_engine();
        let up = m.transform_vector3(Vec3::Z);
        assert!((up - Vec3::Y).length() < 1e-5, "Blender's +Z is the engine's +Y: {up:?}");
    }

    /// Builds a post.rfpanim file: `frames` (one row of values per frame, in channel order) and `channels` (effect, property, component).
    fn post_bytes(fps: f32, frames: &[&[f32]], channels: &[(&str, &str, u32)]) -> Vec<u8> {
        let mut out = b"RFPA".to_vec();
        out.extend(1u32.to_le_bytes());
        out.extend(fps.to_le_bytes());
        out.extend(1i32.to_le_bytes());
        out.extend((frames.len() as u32).to_le_bytes());
        out.extend((channels.len() as u32).to_le_bytes());
        for (effect, property, component) in channels {
            for text in [effect, property] {
                out.extend((text.len() as u32).to_le_bytes());
                out.extend(text.as_bytes());
            }
            out.extend(component.to_le_bytes());
        }
        for row in frames {
            for value in row.iter() {
                out.extend(value.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn post_animation_reads_and_blends_between_frames() {
        let bytes = post_bytes(2.0, &[&[0.0, 1.0], &[1.0, 3.0]], &[("Bloom", "@enabled", 0), ("Bloom", "Intensity", 0)]);
        let anim = parse_post_anim(&bytes).expect("a valid file");
        assert_eq!(anim.frame_count, 2);
        assert_eq!(anim.channels[1], PostChannel { effect: "Bloom".into(), property: "Intensity".into(), component: 0 });
        // At 0.25 s (half a frame at 2 fps) the value is halfway from frame 0 (1.0) to frame 1 (3.0).
        let (i0, i1, t) = anim.frame_at(0.25);
        assert_eq!((i0, i1), (0, 1));
        assert!((t - 0.5).abs() < 1e-5);
        let blended = anim.value(i0, 1) + (anim.value(i1, 1) - anim.value(i0, 1)) * t;
        assert!((blended - 2.0).abs() < 1e-5, "{blended}");
        // The animation loops: 1.0 s is frame 0 again.
        assert_eq!(anim.frame_at(1.0).0, 0);
        assert!((anim.duration() - 1.0).abs() < 1e-5);
        assert!(anim.animates_switch("Bloom"));
        assert!(!anim.animates_switch("Motion blur"));
    }

    #[test]
    fn post_animation_refuses_bad_input() {
        let mut bytes = post_bytes(2.0, &[&[0.0]], &[("Bloom", "@enabled", 0)]);
        bytes[0] = b'X';
        assert!(parse_post_anim(&bytes).is_err());
        let good = post_bytes(2.0, &[&[0.0]], &[("Bloom", "@enabled", 0)]);
        assert!(parse_post_anim(&good[..good.len() - 1]).is_err());
        assert!(parse_post_anim(&[good.clone(), vec![0u8]].concat()).is_err());
    }

    /// A look at the Intro3 export's geometry nodes (run with --ignored --nocapture): what each node's group makes at some frames.
    #[test]
    #[ignore]
    fn debug_the_intro3_geometry_nodes() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../RefugeeSceneTest/assets/intro3");
        let file = load_folder(dir).expect("the export");
        let library = GeoLibrary::parse(&std::fs::read(format!("{dir}/geonodes.json")).unwrap(), Path::new(dir)).expect("the library");
        eprintln!("groups: {:?}; problems: {:?}", library.groups.keys().collect::<Vec<_>>(), library.problems);
        for node in &file.nodes {
            let Some(binding) = &node.geonodes else { continue };
            for frame in [70, 120, 200, 300, 400] {
                let mut inputs = HashMap::new();
                for (id, source) in &binding.inputs {
                    let value = match source {
                        GeoInputSource::Fixed(v) => geo_input_value(v),
                        GeoInputSource::Keyed { frame_start, values } => Some(InputValue::Float(values[((frame - frame_start).max(0) as usize).min(values.len() - 1)])),
                    };
                    if let Some(v) = value {
                        inputs.insert(id.clone(), v);
                    }
                }
                match geonodes::evaluate(&library, &binding.group, &inputs, frame as f32, file.fps, 0.0) {
                    Ok(e) => {
                        let mesh = geonodes::to_mesh(&e, &library, &node.name, frame);
                        let bounds = e.geometry.bounds();
                        eprintln!("{} frame {frame}: {} faces, {} verts, {} submeshes, bounds {:?}", node.name, e.geometry.mesh.as_ref().map_or(0, |m| m.faces.len()), mesh.vertices.len(), mesh.submeshes.len(), bounds);
                    }
                    Err(err) => eprintln!("{} frame {frame}: ERROR {err}", node.name),
                }
            }
        }
    }

    #[test]
    fn the_settings_and_the_light_flags_are_read() {
        let json = JSON.replace(
            "\"shadows\": true}, \"animated\": false}",
            "\"shadows\": true, \"volumetric\": false}, \"animated\": false}",
        )
        .replace(
            "\"animation\": \"scene.rfanim\",",
            "\"animation\": null, \"settings\": {\"post\": [{\"effect\": \"Bloom\", \"enabled\": true, \"properties\": {\"Threshold\": 2.0, \"Tint\": [0.1, 0.2, 0.3]}}], \"environment\": \"environment\"},",
        );
        let file = parse_scene_json(json.as_bytes()).unwrap();
        assert!(!file.nodes[2].light.as_ref().unwrap().volumetric);
        assert_eq!(file.settings.environment.as_deref(), Some("environment"));
        assert_eq!(file.settings.post.len(), 1);
        assert_eq!(file.settings.post[0].effect, "Bloom");
        assert!(file.settings.post[0].enabled);
        assert_eq!(file.settings.post[0].properties.len(), 2);
    }

    #[test]
    fn a_point_lamp_is_scaled_from_watts() {
        let light = LightInfo { kind: "point".into(), color: Vec3::ONE, energy: 4000.0, radius: 0.0, spot_angle_deg: 0.0, spot_blend: 0.0, range: None, shadows: true, volumetric: true };
        let component = light_component(&light);
        assert!((component.intensity - 40.0).abs() < 1e-4);
        assert!((component.range - DEFAULT_POINT_RANGE).abs() < 1e-4);
    }
}
