//! Falling water: a waterfall's stream and the spray it throws off, simulated and ready to draw (see [`fx`](super::fx)).
//!
//! A [`Waterfall`] follows a path from its lip down to its foot. It makes the stream's ribbon, and runs a small particle
//! physics for what the water throws off: droplets fly out from the stream and fall under gravity and drag, the wind pushes
//! them, they bounce off the rock face and splash where they land on the water (the splash throws up mist), and mist
//! blooms at the foot, rises, spreads and drifts. Nothing here depends on the renderer or the game, so a fall (or the
//! [`ParticleSpray`] under it) can be put wherever water drops: a cliff, a broken pipe, a fountain.
//!
//! `up` is the world's up (the engine's is +Y); gravity pulls the other way.

use glam::Vec3;

use super::fx::{kind, FxBatch, FxCamera};

const GRAVITY: f32 = 9.81;

/// A small, fast, repeatable random source (xorshift), so a fall behaves the same from the same seed.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1) ^ 0x9E37_79B9_7F4A_7C15)
    }

    /// 0..1.
    pub fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// -1..1.
    pub fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

/// What a particle is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleKind {
    /// A drop thrown from the stream: flies, falls, splashes.
    Droplet,
    /// Mist: light, rises a little, grows, drifts, fades.
    Mist,
    /// A burst from a landing: short-lived mist thrown upwards.
    Splash,
}

#[derive(Debug, Clone, Copy)]
pub struct Particle {
    pub kind: ParticleKind,
    pub position: Vec3,
    pub velocity: Vec3,
    pub age: f32,
    pub life: f32,
    /// Its size when born (metres); mist grows from it.
    pub size: f32,
    /// A number of its own, for the shader's noise.
    pub seed: f32,
}

impl Particle {
    /// 0 at birth, 1 at death.
    pub fn phase(&self) -> f32 {
        (self.age / self.life).clamp(0.0, 1.0)
    }
}

/// A flat surface the particles meet: the water below (`splash`: they burst there) or a rock face (they bounce).
#[derive(Debug, Clone, Copy)]
pub struct Surface {
    pub point: Vec3,
    /// Pointing out of the solid, towards where the particles are.
    pub normal: Vec3,
    /// 0 stops a particle dead against it, 1 returns it all.
    pub bounce: f32,
    /// A particle that meets it bursts into mist and is gone (water) instead of bouncing (rock).
    pub splash: bool,
}

/// A bag of particles under gravity, drag and wind, meeting [`Surface`]s. A [`Waterfall`] fills it; it can be used alone.
#[derive(Debug, Clone)]
pub struct ParticleSpray {
    pub particles: Vec<Particle>,
    pub surfaces: Vec<Surface>,
    pub up: Vec3,
    /// Drops: air drag (per second), and mist's.
    pub drop_drag: f32,
    pub mist_drag: f32,
    /// The most particles alive (new ones are refused beyond it).
    pub capacity: usize,
    /// Where the splashes came from this step (positions), for effects that follow them.
    pub landed: Vec<Vec3>,
    rng: Rng,
}

impl ParticleSpray {
    pub fn new(seed: u64, capacity: usize) -> Self {
        Self {
            particles: Vec::new(),
            surfaces: Vec::new(),
            up: Vec3::Y,
            drop_drag: 0.35,
            mist_drag: 1.2,
            capacity,
            landed: Vec::new(),
            rng: Rng::new(seed),
        }
    }

    pub fn emit(&mut self, p: Particle) -> bool {
        if self.particles.len() >= self.capacity {
            return false;
        }
        self.particles.push(p);
        true
    }

    /// Moves everything on by `dt`; `wind` is an acceleration (m/s^2) on the air-borne ones.
    pub fn step(&mut self, dt: f32, wind: Vec3) {
        self.landed.clear();
        let mut born: Vec<Particle> = Vec::new();
        let up = self.up;
        for p in &mut self.particles {
            p.age += dt;
            match p.kind {
                ParticleKind::Droplet => {
                    p.velocity += (-up * GRAVITY + wind) * dt;
                    p.velocity *= (1.0 - self.drop_drag * dt).max(0.0);
                }
                ParticleKind::Mist | ParticleKind::Splash => {
                    // Mist is nearly weightless: it climbs a little, is pushed by the wind, and slows quickly.
                    let lift = if p.kind == ParticleKind::Splash { -0.35 } else { 0.12 };
                    p.velocity += (up * GRAVITY * lift + wind * 1.5) * dt;
                    p.velocity *= (1.0 - self.mist_drag * dt).max(0.0);
                }
            }
            let before = p.position;
            p.position += p.velocity * dt;
            if p.kind != ParticleKind::Droplet {
                continue;
            }
            for s in &self.surfaces {
                let was = (before - s.point).dot(s.normal);
                let now = (p.position - s.point).dot(s.normal);
                if now >= 0.0 || was < -0.01 {
                    continue; // still outside, or already behind (it came from inside the rock)
                }
                if s.splash {
                    p.age = p.life; // gone
                    self.landed.push(p.position - s.normal * now);
                    break;
                }
                // The rock: put it back on the surface and reflect the part of its motion that went in.
                p.position -= s.normal * now;
                let vn = p.velocity.dot(s.normal);
                p.velocity -= s.normal * vn * (1.0 + s.bounce);
                p.velocity *= 0.6; // the wet face takes some of the rest
            }
        }
        // What landed bursts: a few short-lived bits of mist thrown up and out.
        for at in &self.landed {
            for _ in 0..2 {
                let out = Vec3::new(self.rng.signed(), 0.0, self.rng.signed());
                let out = out - up * out.dot(up);
                born.push(Particle {
                    kind: ParticleKind::Splash,
                    position: *at + up * 0.1,
                    velocity: up * self.rng.range(1.5, 4.0) + out * self.rng.range(0.5, 2.0),
                    age: 0.0,
                    life: self.rng.range(0.5, 1.1),
                    size: self.rng.range(0.4, 0.9),
                    seed: self.rng.unit(),
                });
            }
        }
        for b in born {
            self.emit(b);
        }
        self.particles.retain(|p| p.age < p.life);
    }
}

/// What a waterfall is made of.
#[derive(Debug, Clone)]
pub struct WaterfallSpec {
    /// From the lip to the foot (world space), the line the stream follows down.
    pub path: Vec<Vec3>,
    /// The stream's width at the lip and at the foot (metres).
    pub width: f32,
    pub foot_width: f32,
    /// The direction across the stream (unit; along the lip).
    pub across: Vec3,
    /// The world's up.
    pub up: Vec3,
    /// The water's surface below, if there is one: the spray splashes on it and the foot is churned white.
    pub water: Option<Surface>,
    /// The rock the water runs down, if known: droplets bounce off it.
    pub face: Option<Surface>,
    /// How much spray (droplets) and mist it throws off: 1 is a fall of the usual kind.
    pub spray: f32,
    pub mist: f32,
    pub seed: u64,
}

impl WaterfallSpec {
    pub fn new(path: Vec<Vec3>, width: f32) -> Self {
        Self {
            path,
            width,
            foot_width: width * 1.3,
            across: Vec3::X,
            up: Vec3::Y,
            water: None,
            face: None,
            spray: 1.0,
            mist: 1.0,
            seed: 1,
        }
    }

    /// The path's length (metres).
    pub fn length(&self) -> f32 {
        self.path.windows(2).map(|w| w[0].distance(w[1])).sum()
    }

    /// The height the stream falls through.
    pub fn drop_height(&self) -> f32 {
        match (self.path.first(), self.path.last()) {
            (Some(a), Some(b)) => (*a - *b).dot(self.up),
            _ => 0.0,
        }
    }

    /// The point `t` (0 lip, 1 foot) of the way along the path, and the way it runs there.
    pub fn at(&self, t: f32) -> (Vec3, Vec3) {
        let total = self.length().max(1e-4);
        let mut want = t.clamp(0.0, 1.0) * total;
        for w in self.path.windows(2) {
            let seg = w[0].distance(w[1]);
            if want <= seg || std::ptr::eq(w, self.path.windows(2).last().unwrap_or(w)) {
                let f = if seg > 1e-6 { (want / seg).clamp(0.0, 1.0) } else { 0.0 };
                return (w[0].lerp(w[1], f), (w[1] - w[0]).normalize_or_zero());
            }
            want -= seg;
        }
        (self.path.last().copied().unwrap_or(Vec3::ZERO), -self.up)
    }

    /// How fast the water runs at `t`: free fall from a slow start at the lip.
    pub fn speed_at(&self, t: f32) -> f32 {
        let fallen = (self.drop_height() * t).max(0.0);
        (2.0 + 2.0 * GRAVITY * fallen).sqrt().min(30.0)
    }
}

/// A waterfall in motion: the stream and its spray.
#[derive(Debug, Clone)]
pub struct Waterfall {
    pub spec: WaterfallSpec,
    pub spray: ParticleSpray,
    /// Seconds it has run (the shader scrolls the stream with it).
    pub time: f32,
    rng: Rng,
    carry_drops: f32,
    carry_mist: f32,
}

impl Waterfall {
    pub fn new(spec: WaterfallSpec) -> Self {
        let mut spray = ParticleSpray::new(spec.seed.wrapping_mul(7919), 900);
        spray.up = spec.up;
        spray.surfaces.extend(spec.face);
        spray.surfaces.extend(spec.water.map(|w| Surface { splash: true, ..w }));
        let rng = Rng::new(spec.seed);
        Self { spec, spray, time: 0.0, rng, carry_drops: 0.0, carry_mist: 0.0 }
    }

    /// Runs it for `dt` seconds under `wind` (an acceleration, m/s^2).
    pub fn update(&mut self, dt: f32, wind: Vec3) {
        let dt = dt.clamp(0.0, 0.1);
        self.time += dt;
        let spec = &self.spec;
        let amount = (spec.width * spec.drop_height().max(1.0)).sqrt();
        // Droplets break away from the stream's lower part: out from the face, with some of the stream's speed, sideways a little.
        self.carry_drops += dt * spec.spray * amount * 9.0;
        let face_out = spec.face.map_or(Vec3::ZERO, |f| f.normal);
        while self.carry_drops >= 1.0 {
            self.carry_drops -= 1.0;
            let t = self.rng.range(0.15, 1.0);
            let (at, dir) = spec.at(t);
            let across = spec.across * self.rng.signed() * spec.width_at(t) * 0.5;
            let outward = if face_out == Vec3::ZERO { dir.cross(spec.across).normalize_or_zero() } else { face_out };
            let speed = spec.speed_at(t);
            self.spray.emit(Particle {
                kind: ParticleKind::Droplet,
                position: at + across + outward * 0.3,
                velocity: dir * speed * self.rng.range(0.3, 0.7) + outward * self.rng.range(0.5, 3.5) + spec.across * self.rng.signed() * 1.2,
                age: 0.0,
                life: self.rng.range(1.0, 3.0),
                size: self.rng.range(0.12, 0.3),
                seed: self.rng.unit(),
            });
        }
        // Mist blooms where the stream lands, and thinly along the fall.
        self.carry_mist += dt * spec.mist * amount * 1.1;
        while self.carry_mist >= 1.0 {
            self.carry_mist -= 1.0;
            let t = if self.rng.unit() < 0.7 { self.rng.range(0.85, 1.0) } else { self.rng.range(0.3, 0.85) };
            let (at, _) = spec.at(t);
            let across = spec.across * self.rng.signed() * spec.width_at(t) * 0.7;
            let size = spec.width_at(t) * self.rng.range(0.35, 0.7) + 1.0;
            let outward = face_out * self.rng.range(0.3, 2.0);
            self.spray.emit(Particle {
                kind: ParticleKind::Mist,
                position: at + across + outward + spec.up * self.rng.range(0.0, 1.5),
                velocity: outward * 0.6 + spec.up * self.rng.range(0.1, 0.8),
                age: 0.0,
                life: self.rng.range(3.0, 6.5),
                size,
                seed: self.rng.unit(),
            });
        }
        self.spray.step(dt, wind);
    }

    /// Adds this frame's drawing to `batch`: the stream, the churned pool at its foot, and every particle.
    pub fn build(&self, camera: &FxCamera, batch: &mut FxBatch) {
        let spec = &self.spec;
        let n = spec.path.len();
        if n >= 2 {
            let total = spec.length().max(1e-4);
            let mut rows: Vec<(Vec3, Vec3, f32, f32)> = Vec::with_capacity(n);
            let mut run = 0.0;
            for (i, p) in spec.path.iter().enumerate() {
                if i > 0 {
                    run += spec.path[i - 1].distance(*p);
                }
                let t = run / total;
                let half = spec.across * spec.width_at(t) * 0.5;
                rows.push((*p - half, *p + half, run, t));
            }
            for w in rows.windows(2) {
                let (a, b) = (w[0], w[1]);
                // data.y: how fast it runs here; data.z: how white (broken) the water is: more towards the foot.
                let speed = |t: f32| spec.speed_at(t);
                let foam = |t: f32| (0.15 + 0.85 * ((t - 0.55) / 0.45).clamp(0.0, 1.0)).powf(1.4);
                let col = [1.0, 1.0, 1.0, 1.0];
                let v = |p: Vec3, u: f32, y: f32, t: f32| super::fx::FxVertex {
                    pos: p.to_array(),
                    uv: [u, y],
                    color: col,
                    data: [kind::STREAM, speed(t), foam(t)],
                };
                batch.vertices.extend_from_slice(&[
                    v(a.0, 0.0, a.2, a.3),
                    v(a.1, 1.0, a.2, a.3),
                    v(b.1, 1.0, b.2, b.3),
                    v(a.0, 0.0, a.2, a.3),
                    v(b.1, 1.0, b.2, b.3),
                    v(b.0, 0.0, b.2, b.3),
                ]);
            }
        }
        // The churned water where it lands: a disc of foam on the surface, bigger than the stream.
        if let (Some(water), Some(foot)) = (spec.water, spec.path.last()) {
            let centre = *foot - spec.up * (*foot - water.point).dot(spec.up) + spec.up * 0.08;
            let r = spec.foot_width * 1.1 + 3.0;
            let side = spec.across;
            let fwd = side.cross(spec.up).normalize_or_zero();
            batch.quad(
                [centre - side * r - fwd * r, centre + side * r - fwd * r, centre + side * r + fwd * r, centre - side * r + fwd * r],
                [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
                [1.0, 1.0, 1.0, 1.0],
                [kind::FOAM, self.time, 0.0],
            );
        }
        for p in &self.spray.particles {
            let phase = p.phase();
            match p.kind {
                ParticleKind::Droplet => {
                    let tail = p.position - p.velocity * 0.03;
                    let fade = 1.0 - phase * phase;
                    batch.streak(camera, tail, p.position, p.size, [1.0, 1.0, 1.0, 0.9 * fade], [kind::DROPLET, p.seed, 0.0]);
                }
                ParticleKind::Mist => {
                    // It swells as it spreads and thins out; it fades in quickly so it does not pop.
                    let alpha = (phase * 12.0).min(1.0) * (1.0 - phase).powf(1.5) * 0.3;
                    batch.sprite(camera, p.position, p.size * (1.0 + 2.2 * phase.sqrt()), [1.0, 1.0, 1.0, alpha], [kind::MIST, p.seed, self.time]);
                }
                ParticleKind::Splash => {
                    let alpha = (phase * 10.0).min(1.0) * (1.0 - phase) * 0.8;
                    batch.sprite(camera, p.position, p.size * (1.0 + 1.6 * phase), [1.0, 1.0, 1.0, alpha], [kind::SPLASH, p.seed, self.time]);
                }
            }
        }
    }
}

impl WaterfallSpec {
    /// The stream's width `t` of the way down.
    pub fn width_at(&self, t: f32) -> f32 {
        self.width + (self.foot_width - self.width) * t.clamp(0.0, 1.0)
    }
}

/// The falls of a scene's `fx.json` (written by the Blender scene scripts): each fall's way down, width and the rock face it runs
/// down, in Blender's coordinates (Z up), and the lake's height.
#[derive(serde::Deserialize)]
struct FxFile {
    lake_z: f32,
    falls: Vec<FxFall>,
}

#[derive(serde::Deserialize)]
struct FxFall {
    path: Vec<[f32; 3]>,
    across: [f32; 3],
    width: f32,
    face_normal: [f32; 3],
}

/// Reads the falls of an `fx.json`, as specs in the engine's coordinates (Y up), each landing on the lake's water and running
/// down its rock face. `scene_to_world` turns the file's coordinates into the world's (for a scene loaded by `rfscene`, its
/// `blender_to_engine()`).
pub fn falls_from_json(text: &str, scene_to_world: glam::Mat4) -> Result<Vec<WaterfallSpec>, String> {
    let file: FxFile = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let point = |p: [f32; 3]| scene_to_world.transform_point3(Vec3::from(p));
    let vector = |v: [f32; 3]| scene_to_world.transform_vector3(Vec3::from(v)).normalize_or_zero();
    let lake = point([0.0, 0.0, file.lake_z]);
    let mut specs = Vec::new();
    for (i, fall) in file.falls.iter().enumerate() {
        let path: Vec<Vec3> = fall.path.iter().map(|p| point(*p)).collect();
        let Some(foot) = path.last().copied() else { continue };
        let mut spec = WaterfallSpec::new(path, fall.width);
        spec.across = vector(fall.across);
        spec.water = Some(Surface { point: Vec3::new(foot.x, lake.y, foot.z), normal: Vec3::Y, bounce: 0.0, splash: true });
        spec.face = Some(Surface { point: foot, normal: vector(fall.face_normal), bounce: 0.3, splash: false });
        spec.seed = 11 + i as u64 * 7;
        specs.push(spec);
    }
    Ok(specs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fall() -> WaterfallSpec {
        // A 40 m drop down a wall that faces +Z, onto water at height 0.
        let mut spec = WaterfallSpec::new(vec![Vec3::new(0.0, 40.0, 0.0), Vec3::new(0.0, 20.0, 0.5), Vec3::new(0.0, 0.5, 1.0)], 8.0);
        spec.water = Some(Surface { point: Vec3::ZERO, normal: Vec3::Y, bounce: 0.0, splash: true });
        spec.face = Some(Surface { point: Vec3::ZERO, normal: Vec3::Z, bounce: 0.3, splash: false });
        spec
    }

    #[test]
    fn a_dropped_particle_falls_and_splashes_on_the_water() {
        let mut spray = ParticleSpray::new(3, 100);
        spray.surfaces.push(Surface { point: Vec3::ZERO, normal: Vec3::Y, bounce: 0.0, splash: true });
        spray.emit(Particle { kind: ParticleKind::Droplet, position: Vec3::new(0.0, 5.0, 3.0), velocity: Vec3::ZERO, age: 0.0, life: 10.0, size: 0.2, seed: 0.0 });
        let mut landed = false;
        let mut lowest = 5.0f32;
        for _ in 0..300 {
            spray.step(1.0 / 60.0, Vec3::ZERO);
            lowest = lowest.min(spray.particles.iter().filter(|p| p.kind == ParticleKind::Droplet).map(|p| p.position.y).fold(5.0, f32::min));
            if !spray.landed.is_empty() {
                landed = true;
                break;
            }
        }
        assert!(landed, "the drop never reached the water");
        assert!(spray.particles.iter().any(|p| p.kind == ParticleKind::Splash), "a landing makes a splash");
        assert!(lowest >= -0.2, "it went through the water: {lowest}");
    }

    #[test]
    fn a_drop_thrown_at_the_rock_face_bounces_off_it() {
        let mut spray = ParticleSpray::new(3, 10);
        spray.surfaces.push(Surface { point: Vec3::ZERO, normal: Vec3::Z, bounce: 0.5, splash: false });
        spray.emit(Particle { kind: ParticleKind::Droplet, position: Vec3::new(0.0, 5.0, 0.5), velocity: Vec3::new(0.0, 0.0, -6.0), age: 0.0, life: 10.0, size: 0.2, seed: 0.0 });
        for _ in 0..30 {
            spray.step(1.0 / 60.0, Vec3::ZERO);
        }
        let p = spray.particles[0];
        assert!(p.position.z >= -0.01, "went into the rock: {}", p.position.z);
        assert!(p.velocity.z > 0.0, "was not turned back");
    }

    #[test]
    fn a_waterfall_throws_off_spray_that_stays_under_its_limit() {
        let mut fall = Waterfall::new(fall());
        for _ in 0..600 {
            fall.update(1.0 / 60.0, Vec3::new(0.5, 0.0, 0.0));
        }
        let drops = fall.spray.particles.iter().filter(|p| p.kind == ParticleKind::Droplet).count();
        let mist = fall.spray.particles.iter().filter(|p| p.kind == ParticleKind::Mist).count();
        assert!(drops > 5 && mist > 5, "drops {drops}, mist {mist}");
        assert!(fall.spray.particles.len() <= 900);
        assert!(fall.spray.particles.iter().all(|p| p.position.y > -1.0), "spray under the lake");
    }

    #[test]
    fn it_builds_a_stream_a_pool_and_the_particles() {
        let mut fall = Waterfall::new(fall());
        for _ in 0..120 {
            fall.update(1.0 / 60.0, Vec3::ZERO);
        }
        let camera = FxCamera { position: Vec3::new(0.0, 10.0, 80.0), right: Vec3::X, up: Vec3::Y };
        let mut batch = FxBatch::new();
        fall.build(&camera, &mut batch);
        assert_eq!(batch.len() % 3, 0);
        assert!(batch.len() > 12 + fall.spray.particles.len() * 6 - 1, "every particle is a quad");
        assert!(batch.vertices.iter().any(|v| v.data[0] == kind::STREAM));
        assert!(batch.vertices.iter().any(|v| v.data[0] == kind::FOAM));
        assert!(batch.vertices.iter().all(|v| v.pos.iter().all(|c| c.is_finite())));
    }

    #[test]
    fn falls_are_read_from_a_scene_file_in_engine_coordinates() {
        let json = r#"{"lake_z": -40.0, "falls": [{"path": [[10.0, 300.0, 30.0], [10.0, 295.0, -39.0]], "across": [1.0, 0.0, 0.0], "width": 9.0, "face_normal": [0.0, -1.0, 0.0]}]}"#;
        let specs = falls_from_json(json, crate::scene::rfscene::blender_to_engine()).unwrap();
        assert_eq!(specs.len(), 1);
        let s = &specs[0];
        // Blender (x, y, z) is the engine's (x, z, -y).
        assert!((s.path[0] - Vec3::new(10.0, 30.0, -300.0)).length() < 1e-3, "{:?}", s.path[0]);
        assert!((s.water.unwrap().point.y + 40.0).abs() < 1e-3);
        assert!((s.face.unwrap().normal - Vec3::Z).length() < 1e-3, "the wall faces the camera at +Z");
        assert!(s.drop_height() > 60.0);
        assert!(falls_from_json("nope", glam::Mat4::IDENTITY).is_err());
    }

    #[test]
    fn the_stream_speeds_up_as_it_falls() {
        let spec = fall();
        assert!(spec.speed_at(1.0) > spec.speed_at(0.3) && spec.speed_at(0.3) > spec.speed_at(0.0));
        let (p, d) = spec.at(0.5);
        assert!(p.y < 40.0 && p.y > 0.0 && d.y < 0.0);
    }
}
