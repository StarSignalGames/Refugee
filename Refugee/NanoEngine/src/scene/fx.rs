//! Effects drawn over the lit scene: camera-facing sprites (mist, spray, glints, flares) and ribbons (streams of water),
//! gathered on the CPU into an [`FxBatch`] and drawn by `Frame3d::draw_fx` after the scene and its sky. They are blended
//! over the picture and tested against the scene's depth, so they hide behind leaves and rock.
//!
//! The effects that fill a batch (see [`water`](super::water)) own their own physics; this module is only the vertex format
//! and the helpers to build quads and strips in it.

use glam::{Mat4, Vec3};

/// What a vertex's surface is (its `data.x`), which the fragment shader draws.
pub mod kind {
    /// A stream of falling water: a ribbon whose `uv.x` runs across it and `uv.y` down it (metres).
    pub const STREAM: f32 = 0.0;
    /// A soft cloud of mist (a sprite, `uv` in -1..1).
    pub const MIST: f32 = 1.0;
    /// Churned white water on the pool below a fall (a sprite lying on the water).
    pub const FOAM: f32 = 2.0;
    /// A fast droplet, stretched along its motion.
    pub const DROPLET: f32 = 3.0;
    /// A burst where water lands: brighter and smaller than mist.
    pub const SPLASH: f32 = 4.0;
    /// A glint of sun on water: a four-pointed star.
    pub const GLINT: f32 = 5.0;
    /// A lens flare of the sun: a bright core, a halo and streaks (added to the picture, not blended over it).
    pub const FLARE: f32 = 6.0;
    /// A column of a light's reflection on water, lying on the surface (`uv.y` -1 near to 1 far; added).
    pub const REFLECTION: f32 = 7.0;
    /// The glowing air round a world seen from far off: a sprite twice the planet's size (added), with the limb brightened on the
    /// planet and a halo beyond it. `uv` is -1..1; `data.y` is the loop phase (0..1) the shimmer follows, `data.z` the planet's
    /// share of the sprite (its radius over the sprite's).
    pub const ATMOSPHERE: f32 = 8.0;
    pub const STREAK: f32 = 9.0;
}

/// One vertex of an effect: where it is, its coordinates on the surface, a tint (rgb, premultiplied by nothing: the shader
/// uses alpha as opacity) and three numbers whose meaning belongs to the kind (`data.x` is always the [`kind`]).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FxVertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub data: [f32; 3],
}

/// The triangles of one frame's effects, in world space.
#[derive(Debug, Clone, Default)]
pub struct FxBatch {
    /// Drawn with the scene's depth: they hide behind what is nearer.
    pub vertices: Vec<FxVertex>,
    /// Drawn over everything, whatever is in front (a lens flare is light in the lens, not in the world).
    pub overlay: Vec<FxVertex>,
}

impl FxBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.vertices.clear();
        self.overlay.clear();
    }

    pub fn len(&self) -> usize {
        self.vertices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() && self.overlay.is_empty()
    }

    /// A flare of the sun: a sprite `size` metres across at `centre` (put it far away, in the sun's direction), added over
    /// the whole picture. `tint` is its colour times its strength.
    pub fn flare(&mut self, camera: &FxCamera, centre: Vec3, size: f32, tint: [f32; 4]) {
        let mut scratch = FxBatch::new();
        scratch.sprite(camera, centre, size, tint, [kind::FLARE, 0.0, 0.0]);
        self.overlay.extend(scratch.vertices);
    }

    /// A long horizontal streak of bloom (across the picture, `length` metres) centred on `centre`, drawn over everything.
    pub fn streak_across(&mut self, camera: &FxCamera, centre: Vec3, length: f32, height: f32, color: [f32; 4]) {
        let (r, u) = (camera.right * length * 0.5, camera.up * height * 0.5);
        let mut scratch = FxBatch::new();
        scratch.quad([centre - r - u, centre + r - u, centre + r + u, centre - r + u], [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], color, [kind::STREAK, 0.0, 0.0]);
        self.overlay.extend(scratch.vertices);
    }

    /// A quad from its four corners (counter-clockwise), with the uv at each (-1..1 for a sprite).
    pub fn quad(&mut self, corners: [Vec3; 4], uvs: [[f32; 2]; 4], color: [f32; 4], data: [f32; 3]) {
        let v = |i: usize| FxVertex { pos: corners[i].to_array(), uv: uvs[i], color, data };
        self.vertices.extend_from_slice(&[v(0), v(1), v(2), v(0), v(2), v(3)]);
    }

    /// A sprite facing the camera: `size` metres across (`stretch` times that along `axis`, a direction in the picture's
    /// plane, if given).
    pub fn sprite(&mut self, camera: &FxCamera, centre: Vec3, size: f32, color: [f32; 4], data: [f32; 3]) {
        let (r, u) = (camera.right * size, camera.up * size);
        self.quad(
            [centre - r - u, centre + r - u, centre + r + u, centre - r + u],
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            color,
            data,
        );
    }

    /// A streak from `a` to `b`, `width` metres wide, turned to face the camera. `uv.y` runs -1 to 1 along it.
    pub fn streak(&mut self, camera: &FxCamera, a: Vec3, b: Vec3, width: f32, color: [f32; 4], data: [f32; 3]) {
        let along = b - a;
        let view = (camera.position - (a + b) * 0.5).normalize_or_zero();
        let side = along.cross(view).normalize_or_zero() * width * 0.5;
        self.quad(
            [a - side, a + side, b + side, b - side],
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            color,
            data,
        );
    }
}

/// Where the camera is and which way its picture's right and up are (world space): what a sprite needs to face it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FxCamera {
    pub position: Vec3,
    pub right: Vec3,
    pub up: Vec3,
}

impl FxCamera {
    /// From a camera node's world matrix (it looks along -Z, with +X right and +Y up).
    pub fn from_world(world: &Mat4) -> Self {
        Self {
            position: world.w_axis.truncate(),
            right: world.transform_vector3(Vec3::X).normalize_or_zero(),
            up: world.transform_vector3(Vec3::Y).normalize_or_zero(),
        }
    }
}

/// The light the effects are lit by: they are shaded in the shader from these (no lights or shadows are read).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FxLight {
    /// The unit direction towards the sun.
    pub sun_dir: Vec3,
    /// The sun's light (colour times intensity, linear).
    pub sun_color: Vec3,
    /// The sky overhead and at the horizon (linear): what mist and water reflect and are lit by.
    pub zenith: Vec3,
    pub horizon: Vec3,
}

impl Default for FxLight {
    fn default() -> Self {
        Self { sun_dir: Vec3::Y, sun_color: Vec3::splat(3.0), zenith: Vec3::new(0.15, 0.3, 0.7), horizon: Vec3::new(0.5, 0.65, 0.85) }
    }
}

/// A world seen from far off, with the air round it (see [`kind::ATMOSPHERE`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Atmosphere {
    pub centre: Vec3,
    /// The world's radius (metres).
    pub radius: f32,
    /// The glow's colour (linear) times its strength.
    pub color: [f32; 3],
    /// How high the air reaches, as a share of the radius.
    pub height: f32,
    /// How its shadowed side melts into the sky: 0 not at all, 1 leaving a crescent on the picture's upper right, 2 leaving the
    /// side the sun is on.
    pub fade: u32,
}

impl FxBatch {
    /// Draws a world's atmosphere as seen from `camera`. `phase` (0..1, looping) drives the slow shimmer; `sun` is the direction
    /// towards the sun, which lights the air on its side.
    pub fn atmosphere(&mut self, camera: &FxCamera, world: &Atmosphere, phase: f32, sun: Vec3) {
        // The sprite stands in front of the world (so its glow is over the world's limb too) and is scaled to look the same size.
        let to_camera = (camera.position - world.centre).normalize_or_zero();
        let near = world.radius * 1.5;
        let centre = world.centre + to_camera * near;
        let dist = camera.position.distance(world.centre);
        let scale = (dist - near) / dist;
        let span = world.radius * (1.0 + world.height);
        let size = span * scale;
        // The sun's side of the picture, as the angle round the sprite where the air is brightest (carried in the colour's alpha).
        let sun_angle = sun.dot(camera.up).atan2(sun.dot(camera.right));
        let mut scratch = FxBatch::new();
        scratch.sprite(camera, centre, size, [world.color[0], world.color[1], world.color[2], sun_angle], [kind::ATMOSPHERE + 0.1 * world.fade as f32, phase, 1.0 / (1.0 + world.height)]);
        self.vertices.extend(scratch.vertices);
    }
}

#[derive(serde::Deserialize)]
struct FxFilePlanets {
    #[serde(default)]
    planets: Vec<FxPlanet>,
}

#[derive(serde::Deserialize)]
struct FxPlanet {
    centre: [f32; 3],
    radius: f32,
    colour: [f32; 3],
    height: f32,
    #[serde(default)]
    fade: u32,
}

/// The worlds of a scene's `fx.json` (see `scene::water::falls_from_json`), with the atmosphere each is to have.
pub fn atmospheres_from_json(text: &str, scene_to_world: Mat4) -> Result<Vec<Atmosphere>, String> {
    let file: FxFilePlanets = serde_json::from_str(text).map_err(|e| e.to_string())?;
    Ok(file
        .planets
        .iter()
        .map(|p| Atmosphere { centre: scene_to_world.transform_point3(Vec3::from(p.centre)), radius: p.radius, color: p.colour, height: p.height, fade: p.fade })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_atmosphere_is_one_sprite_in_front_of_its_world_and_the_same_size_on_screen() {
        let camera = FxCamera { position: Vec3::ZERO, right: Vec3::X, up: Vec3::Y };
        let world = Atmosphere { centre: Vec3::new(0.0, 0.0, -3000.0), radius: 1000.0, color: [0.2, 0.5, 1.0], height: 0.2, fade: 0 };
        let mut batch = FxBatch::new();
        batch.atmosphere(&camera, &world, 0.3, Vec3::Y);
        assert_eq!(batch.len(), 6);
        let z = batch.vertices[0].pos[2];
        assert!(z > -3000.0 && z < 0.0, "in front of the world: {z}");
        // Its angular half-size is that of the world plus its air: 1200 m at 3000 m.
        let half = batch.vertices.iter().map(|v| v.pos[0].abs()).fold(0.0, f32::max);
        assert!((half / -z - 1200.0 / 3000.0).abs() < 1e-3, "{}", half / -z);
    }

    #[test]
    fn planets_are_read_from_a_scene_file() {
        let json = r#"{"planets": [{"centre": [10.0, 3000.0, 20.0], "radius": 500.0, "colour": [0.1, 0.4, 1.0], "height": 0.15}]}"#;
        let worlds = atmospheres_from_json(json, crate::scene::rfscene::blender_to_engine()).unwrap();
        assert_eq!(worlds.len(), 1);
        assert!((worlds[0].centre - Vec3::new(10.0, 20.0, -3000.0)).length() < 1e-3);
        assert!(atmospheres_from_json("{}", Mat4::IDENTITY).unwrap().is_empty());
    }
}
