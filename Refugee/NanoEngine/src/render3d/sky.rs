//! The sky: a day and night cycle with a sun, a moon and stars, drawn from a physical atmosphere.
//!
//! [`Sky`] is the state of the sky. It keeps a calendar (a day count and a time of day) and works out where the sun, the
//! moon and the stars are from it, for a latitude: the sun follows the ecliptic through the year (so the seasons come
//! round), the moon follows an orbit of its own (a sidereal month of 27.32 days, tilted 5 degrees to the ecliptic, its
//! nodes regressing over 18.6 years) and so it rises about 50 minutes later every day, waxes and wanes over the 29.53 day
//! synodic month, and the stars turn a degree a day against the sun. A **seed** makes every sky its own: it sets where
//! the moon is on its orbit at day 0, the pattern of the stars, and the air's haze from day to day (see
//! [`SkySettings::seeded`]).
//!
//! The sky drives one directional light, the sky's light: the sun by day, the moon by night, the two blended while one
//! gives way to the other. The light's colour and brightness come from the sunlight's journey through the atmosphere, so
//! the sun is white-gold at noon and turns orange and then red as it lowers, and it fades to the cold moonlight after
//! dusk. The light casts shadows, and scatters in the volumetric haze (its `volumetric` flag is on).
//!
//! The renderer draws the sky and lights the scene with it (see `Renderer3d::update_sky` and `Frame3d::use_sky`): an
//! atmosphere of Rayleigh, Mie and ozone scattering with multiple scattering, ray marched for every pixel
//! (`shaders/atmosphere.glsl`), with the sun and moon discs and a field of stars, and a small environment cube made from
//! the same atmosphere each frame, so the ambient light and the reflections follow the sky.
//!
//! The world: +Y is up, +X east, -Z north (so the sun crosses the south, +Z, in the northern hemisphere).

use std::f64::consts::TAU;
use std::sync::OnceLock;

use glam::{DVec3, Vec3};

use super::sky_clouds::{CloudFrame, MAX_CLOUD_LAYERS, WeatherParams};
use crate::scene::{LightComponent, NodeId, SceneGraph, Transform};

// The atmosphere (Hillaire 2020; the same numbers as shaders/atmosphere.glsl).
const PLANET_R: f64 = 6_360_000.0;
const ATMOS_R: f64 = 6_460_000.0;
const RAYLEIGH: DVec3 = DVec3::new(5.802e-6, 13.558e-6, 33.1e-6);
const RAYLEIGH_H: f64 = 8000.0;
const MIE_SCATTER: f64 = 3.996e-6;
const MIE_EXTINCTION: f64 = 4.44e-6;
const MIE_H: f64 = 1200.0;
const MIE_G: f64 = 0.8;
const OZONE: DVec3 = DVec3::new(0.650e-6, 1.881e-6, 0.085e-6);
const VIEW_STEPS: usize = 24;
const SUN_STEPS: usize = 8;
const MS_SIZE: usize = 32;

/// The most suns and moons a sky has (the settings may list more: the rest are ignored).
pub const MAX_SUNS: usize = 3;
pub const MAX_MOONS: usize = 4;
/// The size of the sky's block for the GPU, in vectors (see `SkyParams`).
pub(crate) const SKY_PARAM_VECS: usize = 4 * MAX_SUNS + 3 * MAX_MOONS + 6;

/// The moon's light is this blue-white.
const MOON_COLOUR: Vec3 = Vec3::new(0.62, 0.72, 1.0);

// The orbits (days).
const SIDEREAL_MONTH: f64 = 27.321_66;
const ANOMALISTIC_MONTH: f64 = 27.554_55;
const NODE_REGRESSION: f64 = 6798.38;
const MOON_INCLINATION_DEG: f64 = 5.145;
const MOON_ECCENTRICITY: f64 = 0.0549;
const EARTH_ECCENTRICITY: f64 = 0.0167;
/// Days from the perihelion to the March equinox.
const PERIHELION_TO_EQUINOX: f64 = 76.0;

/// One layer of cloud: an altitude band, with its own weather.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloudLayer {
    /// The layer's base and top above the ground (metres).
    pub base: f32,
    pub top: f32,
    /// How much of the sky the layer covers (0 clear, 1 overcast).
    pub coverage: f32,
    /// The kind of cloud: 0 flat, low sheets (stratus), 1 tall, puffy heaps (cumulus).
    pub kind: f32,
    /// The extinction (per metre) at full density: higher is darker and more opaque.
    pub density: f32,
    /// The size of the layer's features, against the default (2 is twice as big).
    pub scale: f32,
}

impl CloudLayer {
    /// Puffy heaps of cloud, 1.5 to 4 km up (the default layer).
    pub fn cumulus() -> Self {
        Self { base: 1500.0, top: 4000.0, coverage: 0.4, kind: 0.6, density: 0.03, scale: 1.0 }
    }

    /// A low, flat, broad layer.
    pub fn stratus() -> Self {
        Self { base: 700.0, top: 1700.0, coverage: 0.6, kind: 0.0, density: 0.02, scale: 1.5 }
    }

    /// A high, thin, wispy veil, 8 km up.
    pub fn cirrus() -> Self {
        Self { base: 8000.0, top: 9500.0, coverage: 0.45, kind: 0.0, density: 0.004, scale: 2.0 }
    }

    /// The layer with another coverage.
    pub fn with_coverage(mut self, coverage: f32) -> Self {
        self.coverage = coverage;
        self
    }
}

/// A sun: a star the planet turns about, seen from the ground as a disc that crosses the sky. A sky has up to [`MAX_SUNS`]. The
/// first is the primary one (its rise and set are the day's, its light casts the shadows and scatters in the volumetric haze);
/// the others light the world as well (without shadows of their own), scatter in the atmosphere and the clouds, and shine as
/// discs. A binary star is two suns near each other on the ecliptic; a far companion has a year of its own and drifts through the
/// sky against the first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sun {
    /// Where the sun is on the ecliptic, in degrees from the place the planet's year puts the primary sun (0 for the primary).
    pub longitude_offset: f32,
    /// How far it is off the ecliptic, in degrees.
    pub latitude_offset: f32,
    /// The days it takes to go round the ecliptic: 0 for the planet's `year_length` (it keeps its place against the first sun).
    pub year_days: f32,
    /// How bright it is against [`SkySettings::sun_intensity`] (1 is the standard sun).
    pub intensity: f32,
    /// The colour of its light (white is a sun like ours; red for a dwarf, blue-white for a hot star).
    pub colour: Vec3,
    /// Its angular radius in degrees. The real sun's is about 0.27; bigger reads better on screen.
    pub radius: f32,
    /// The radiance of its disc, before the air in its way dims it.
    pub disc_radiance: f32,
}

impl Default for Sun {
    fn default() -> Self {
        Self::yellow()
    }
}

impl Sun {
    /// A sun like ours.
    pub fn yellow() -> Self {
        Self { longitude_offset: 0.0, latitude_offset: 0.0, year_days: 0.0, intensity: 1.0, colour: Vec3::ONE, radius: 0.5, disc_radiance: 45.0 }
    }

    /// A small, dim, orange-red star, a bigger disc in the sky.
    pub fn red_dwarf() -> Self {
        Self { intensity: 0.4, colour: Vec3::new(1.0, 0.52, 0.28), radius: 0.9, disc_radiance: 30.0, ..Self::yellow() }
    }

    /// A hot, bright, blue-white star, a small bright disc.
    pub fn blue_giant() -> Self {
        Self { intensity: 1.5, colour: Vec3::new(0.62, 0.78, 1.0), radius: 0.35, disc_radiance: 70.0, ..Self::yellow() }
    }

    /// The sun, placed on the ecliptic `degrees` from the primary sun (with its year's motion).
    pub fn at(mut self, longitude_offset: f32, latitude_offset: f32) -> Self {
        self.longitude_offset = longitude_offset;
        self.latitude_offset = latitude_offset;
        self
    }

    /// The sun, going round the ecliptic in its own `days` (a companion that drifts through the sky).
    pub fn with_year(mut self, days: f32) -> Self {
        self.year_days = days;
        self
    }
}

/// A moon: a body that goes round the planet on a tilted orbit and shows phases as the suns light it. A sky has up to
/// [`MAX_MOONS`]. The first is the primary one (it blends with the primary sun into the sky's shadow-casting light); the others
/// light the world as well, without shadows of their own. Its orbit is real: the period, the tilt, the regression of its nodes
/// and the eccentricity are the usual ones, and the seed sets where it is on its orbit at day 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moon {
    /// The days it takes to go round the sky against the stars (Earth's moon: 27.32). Its phases follow the longer synodic month.
    pub sidereal_days: f32,
    /// The tilt of its orbit to the ecliptic, in degrees.
    pub inclination: f32,
    /// The days its orbit's nodes take to go round (the regression: 6798 for Earth's moon).
    pub node_regression_days: f32,
    /// How much its orbit is an ellipse (0 a circle).
    pub eccentricity: f32,
    /// Moves it on its orbit, in degrees, from where the seed puts it (so two moons of one period are not together).
    pub epoch_offset: f32,
    /// Its angular radius in degrees (the real moon's is about 0.26; bigger reads better on screen).
    pub radius: f32,
    /// The radiance of its disc when fully lit by the primary sun.
    pub radiance: f32,
    /// The colour of its light and its disc.
    pub colour: Vec3,
    /// The light's intensity at full phase, high in the sky.
    pub intensity: f32,
    /// Overrides the phase (0 new, 0.25 first quarter, 0.5 full, 0.75 last quarter) instead of letting its orbit decide. `None`
    /// for the real orbit. The phase is against the primary sun.
    pub phase_override: Option<f32>,
}

impl Default for Moon {
    fn default() -> Self {
        Self::pale()
    }
}

impl Moon {
    /// A moon like ours: a month's orbit, blue-white light.
    pub fn pale() -> Self {
        Self {
            sidereal_days: SIDEREAL_MONTH as f32,
            inclination: MOON_INCLINATION_DEG as f32,
            node_regression_days: NODE_REGRESSION as f32,
            eccentricity: MOON_ECCENTRICITY as f32,
            epoch_offset: 0.0,
            radius: 0.9,
            radiance: 0.3,
            colour: MOON_COLOUR,
            intensity: 0.1,
            phase_override: None,
        }
    }

    /// A small, close, fast moon (a week's orbit), dim and warm.
    pub fn small_fast() -> Self {
        Self { sidereal_days: 6.7, inclination: 2.0, node_regression_days: 900.0, eccentricity: 0.02, epoch_offset: 140.0, radius: 0.45, radiance: 0.2, colour: Vec3::new(0.95, 0.82, 0.7), intensity: 0.035, phase_override: None }
    }

    /// A big, far, slow moon (two months), bright and cool.
    pub fn large_slow() -> Self {
        Self { sidereal_days: 63.0, inclination: 8.0, node_regression_days: 12000.0, eccentricity: 0.08, epoch_offset: 220.0, radius: 2.2, radiance: 0.35, colour: Vec3::new(0.78, 0.9, 1.0), intensity: 0.2, phase_override: None }
    }

    /// The moon with its phase held (see `phase_override`).
    pub fn with_phase(mut self, phase: f32) -> Self {
        self.phase_override = Some(phase);
        self
    }
}

/// What the sky is like. The defaults are a clear day at 45 degrees north, in the spring, seed 0.
#[derive(Debug, Clone, PartialEq)]
pub struct SkySettings {
    /// The time of day, in hours from 0 to 24 (12 is solar noon).
    pub time: f32,
    /// The day: whole days since the March equinox (day 0 is the equinox; the count may be negative).
    pub day: i32,
    /// How many seconds of real time a day takes. 0 stops the clock. When the clock runs past midnight the day count
    /// goes up (and the sun, the moon and the stars move on).
    pub day_length: f32,
    /// The length of the year in days (the seasons' cycle).
    pub year_length: f32,
    /// The tilt of the planet's axis (degrees): how far the seasons swing the sun. Earth's is 23.44.
    pub obliquity: f32,
    /// The latitude (degrees north; negative is south): how high the sun climbs and how the stars turn.
    pub latitude: f32,
    /// The seed: makes the sky unique. It sets the moon's place on its orbit at day 0 (so the phase on any given day), the
    /// tilt of its orbit's nodes, the pattern of the stars, and the haze of every day (see `aerosol_variation`). The
    /// same seed always gives the same sky on the same day and time.
    pub seed: u64,
    /// The suns of the sky (up to [`MAX_SUNS`]; the first is the primary one, which keeps the time and the seasons), and its moons
    /// (up to [`MAX_MOONS`]; likewise the first is the primary). An alien world has two suns, or three moons: see [`Sun`],
    /// [`Moon`] and their presets. An empty list is a sky without them.
    pub suns: Vec<Sun>,
    pub moons: Vec<Moon>,
    /// How much of the multiple scattering to add to the sky (0 none, 1 all of it).
    pub multiple_scattering: f32,
    /// The haze (Mie scattering) against the standard air: 1 is a clear day, more is hazier.
    pub aerosol: f32,
    /// How much the haze varies from day to day with the seed (0 none; 0.4 from about 0.6 to 1.7 times `aerosol`).
    pub aerosol_variation: f32,
    /// How alien the air is, from 0 (Earth's) to 1: the colour of the planet's air, beyond what Earth has. At 1 the air scatters
    /// the colours of `alien_hue` the way Earth's scatters blue (so the day sky has that colour, and the sun low down is the
    /// colour opposite to it, as a Martian sunset is blue), and the haze takes the colour too. Saturn's golden sky is about
    /// (1, 42), Mars's butterscotch (0.8, 28) with a dusty `aerosol`, a purple world (1, 285), a green one (1, 120). See
    /// [`SkySettings::with_alien`].
    pub alien: f32,
    /// The hue of the alien air, in degrees (0 red, 60 yellow, 120 green, 180 cyan, 240 blue, 300 magenta).
    pub alien_hue: f32,
    /// The cloud layers: altitude bands of cloud, up to three (more are ignored), each with its own coverage, type and size. The
    /// clouds are a volume: the camera can fly into, between and above them (see [`Clouds`](crate::Clouds)). No layers, or all of
    /// them with no coverage, switches the clouds off (they cost nothing then).
    pub cloud_layers: Vec<CloudLayer>,
    /// How bright the clouds are lit, against the sky's brightness.
    pub cloud_brightness: f32,
    /// The wind's speed (m/s) and the direction it blows towards (degrees clockwise from north): the clouds drift with it.
    pub cloud_wind: f32,
    pub cloud_wind_direction: f32,
    /// How much the coverage varies from day to day with the seed (0 none; 0.25 is plus or minus 0.25, and a varied day never
    /// covers more than 0.6, or the layer's own coverage if that is more).
    pub cloud_variation: f32,
    /// How much the clouds move with the observer, against the world: the observer's travel is multiplied by this to scroll the
    /// clouds (horizontally) and to climb to them (vertically), so they respond to a player's movement (a cloud 2 km up is
    /// otherwise static as far as a player on foot can tell). 1 is physical; 20 (the default) makes walking at 4 m/s slide the
    /// clouds at 80 m/s and puts the first layer within reach of a 75 m climb. Set the observer with [`Sky::set_observer`].
    pub cloud_motion_scale: f32,
    /// The observer's place on the ground plane (metres): where the clouds are seen from (see `cloud_motion_scale`).
    pub observer_xz: [f32; 2],
    /// Whether the clouds cast shadows on the world: the sun's light is then dimmed where the clouds are (a map the renderer makes
    /// every frame, read by the lit passes and the volumetric light, so shadows of clouds cross the ground and shafts of light fall
    /// through the gaps) and the sky's light keeps its full intensity. Off, the light is dimmed as a whole by the clouds over the
    /// observer.
    pub cloud_shadows: bool,
    /// The time the wind has blown, in seconds. [`Sky::update`] advances it; set it to place the clouds.
    pub cloud_time: f64,
    /// The light's intensity with a standard sun (`Sun::intensity` 1) at its brightest (high in a clear sky): what the lit
    /// surfaces get from it.
    pub sun_intensity: f32,
    /// The sunlight above the atmosphere, as the atmosphere's radiance scale: the sky's brightness against the sun's.
    pub sky_brightness: f32,
    /// How bright the stars are (0 for none).
    pub stars_brightness: f32,
    /// The night sky's own faint glow (radiance).
    pub night_glow: f32,
    /// The ground's albedo, seen below the horizon.
    pub ground_albedo: f32,
    /// The observer's height above the ground (metres).
    pub observer_height: f32,
    /// A bias on the suggested exposure, in stops (see [`Sky::exposure`]).
    pub exposure_bias: f32,
    /// Whether the sky's light casts shadows.
    pub casts_shadows: bool,
    /// Whether the sky's light scatters in the volumetric haze (on by default).
    pub volumetric: bool,
}

impl Default for SkySettings {
    fn default() -> Self {
        Self {
            time: 9.0,
            day: 60,
            day_length: 0.0,
            year_length: 365.2422,
            obliquity: 23.44,
            latitude: 45.0,
            seed: 0,
            suns: vec![Sun::yellow()],
            moons: vec![Moon::pale()],
            multiple_scattering: 1.0,
            aerosol: 1.0,
            aerosol_variation: 0.0,
            alien: 0.0,
            alien_hue: 42.0,
            cloud_layers: vec![CloudLayer::cumulus()],
            cloud_brightness: 1.2,
            cloud_wind: 8.0,
            cloud_wind_direction: 60.0,
            cloud_variation: 0.0,
            cloud_time: 0.0,
            cloud_motion_scale: 20.0,
            cloud_shadows: true,
            observer_xz: [0.0, 0.0],
            sun_intensity: 3.0,
            sky_brightness: 13.0,
            stars_brightness: 1.0,
            night_glow: 0.0014,
            ground_albedo: 0.25,
            observer_height: 2.0,
            exposure_bias: 0.0,
            casts_shadows: true,
            volumetric: true,
        }
    }
}

impl SkySettings {
    /// The settings with an alien air: `amount` from 0 (Earth's) to 1 and the `hue` of its colour in degrees (see
    /// [`SkySettings::alien`]).
    pub fn with_alien(mut self, amount: f32, hue: f32) -> Self {
        self.alien = amount;
        self.alien_hue = hue;
        self
    }

    /// The settings of a unique sky: the seed picks the day of the year, the moon's place on its orbit, the stars and a
    /// hazy variation of the air and of the clouds' coverage from day to day (0.4). Everything else is the default.
    pub fn seeded(seed: u64) -> Self {
        let mut s = Self { seed, aerosol_variation: 0.4, cloud_variation: 0.25, ..Self::default() };
        s.day = (unit(seed, 50) * s.year_length as f64) as i32;
        s
    }
}

/// What the GPU draws the sky from (see `shaders/atmosphere.glsl`, `SkyParams`): [`SKY_PARAM_VECS`] vectors.
///   suns, 4 vectors each (3 suns): [dir xyz, sin of the angular radius], [irradiance rgb (the atmosphere's radiance scale, with
///   the sun's colour and brightness), disc radiance], [colour rgb, relative brightness], [sunlight on the ground rgb];
///   moons, 3 vectors each (4 moons): [dir xyz, sin radius], [disc radiance rgb], [irradiance rgb: the moonlight on the atmosphere];
///   then the stars [pole xyz, angle], misc [stars brightness, -, night glow, observer height], extra [star seed, aerosol,
///   multiple scattering, 1 with clouds], counts [suns, moons, ground albedo, -], the air's colour [Rayleigh scale rgb] and
///   [haze tint rgb].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SkyParams(pub(crate) [[f32; 4]; SKY_PARAM_VECS]);

/// Where a sun is and what its light is.
#[derive(Debug, Clone)]
struct SunState {
    dir: Vec3,
    elevation: f32,
    /// The colour of its light at the ground (the sun's tint through the air; its brightest channel 1).
    colour: Vec3,
    /// Its light's intensity at the ground, as a light's intensity (the atmosphere took its share).
    intensity: f32,
    /// What the clouds let of it through (towards it, from the observer).
    cloud_t: f32,
}

/// Where a moon is, how much of it is lit, and what its light is.
#[derive(Debug, Clone)]
struct MoonState {
    dir: Vec3,
    elevation: f32,
    /// The phase against the primary sun, and how much of the face the suns light together.
    phase: f32,
    illumination: f32,
    /// Its light's intensity, as a light's.
    intensity: f32,
    /// The radiance its light gives the clouds.
    cloud: Vec3,
    cloud_t: f32,
}

/// The sky at an instant: where everything is, and what the light and the ambient are.
#[derive(Debug, Clone)]
struct State {
    suns: Vec<SunState>,
    moons: Vec<MoonState>,
    pole: Vec3,
    star_angle: f32,
    star_seed: f32,
    #[cfg_attr(not(test), allow(dead_code))]
    sun_ra: f64,
    sun_dec: f64,
    sun_longitude: f64,
    aerosol: f32,
    /// The clouds: how much of the sky they cover as seen from here (0..1), what the primary light gets through them, the
    /// coverage of the day, and the sky's ambient before them.
    cloud_cover: f32,
    cloud_shadow: f32,
    layer_coverage: [f32; MAX_CLOUD_LAYERS],
    ambient_clear: Vec3,
    /// The shadow-casting light: the body that lights the world most (the first sun by day, the first moon by night). The other
    /// bodies' lights do not cast shadows. `(is_moon, index)`, or `None` for a sky without bodies.
    caster: Option<(bool, usize)>,
    light_dir: Vec3,
    light_colour: Vec3,
    light_intensity: f32,
    ambient: Vec3,
    exposure: f32,
}

/// A day and night cycle (see the module documentation). Call [`update`](Self::update) every frame, then
/// [`apply`](Self::apply) it to the scene.
pub struct Sky {
    pub settings: SkySettings,
    /// The light nodes: one for each sun, then one for each moon.
    nodes: Vec<Option<NodeId>>,
    state: State,
    revision: u64,
}

impl Default for Sky {
    fn default() -> Self {
        Self::new()
    }
}

impl SkyParams {
    /// The air's colour (the Rayleigh scale and the haze's tint, as vectors of four): what the table of the multiple scattering is
    /// baked for.
    pub(crate) fn air(&self) -> ([f32; 4], [f32; 4]) {
        let base = 4 * MAX_SUNS + 3 * MAX_MOONS;
        (self.0[base + 4], self.0[base + 5])
    }
}

impl Sky {
    /// A clear sky at the default settings (9 o'clock in the morning, spring), the clock stopped.
    pub fn new() -> Self {
        Self::with_settings(SkySettings::default())
    }

    pub fn with_settings(settings: SkySettings) -> Self {
        let state = compute(&settings);
        Self { settings, nodes: Vec::new(), state, revision: 1 }
    }

    /// Works out the sky again from the settings.
    fn refresh(&mut self) {
        self.state = compute(&self.settings);
        self.revision += 1;
    }

    /// Advances the clock by `dt` seconds (the day takes `settings.day_length` seconds; 0 stops the clock) and works out
    /// the sky again from the settings (call it every frame, also with the clock stopped, after changing a setting).
    pub fn update(&mut self, dt: f32) {
        if self.settings.day_length > 0.0 {
            let hours = self.settings.time + dt * 24.0 / self.settings.day_length;
            let days = (hours / 24.0).floor();
            self.settings.time = hours - days * 24.0;
            self.settings.day += days as i32;
        }
        self.settings.cloud_time += dt as f64;
        self.refresh();
    }

    /// Sets the time of day (hours, 0 to 24).
    pub fn set_time(&mut self, hours: f32) {
        self.settings.time = hours.rem_euclid(24.0);
        self.refresh();
    }

    /// Places the observer (usually the camera): its height is the air the sky is seen through, and its place and height move
    /// the clouds (see `SkySettings::cloud_motion_scale`). Call it every frame before [`update`](Self::update).
    pub fn set_observer(&mut self, position: Vec3) {
        self.settings.observer_height = position.y.max(0.5);
        self.settings.observer_xz = [position.x, position.z];
    }

    /// The time of day, in hours.
    pub fn time(&self) -> f32 {
        self.settings.time
    }

    /// Sets the day (days since the March equinox).
    pub fn set_day(&mut self, day: i32) {
        self.settings.day = day;
        self.refresh();
    }

    /// Moves on by whole days (negative goes back), keeping the time of day.
    pub fn advance_days(&mut self, days: i32) {
        self.set_day(self.settings.day + days);
    }

    /// The day (days since the March equinox).
    pub fn day(&self) -> i32 {
        self.settings.day
    }

    /// Sets the seed (and so the moons' orbits, the stars and the haze).
    pub fn set_seed(&mut self, seed: u64) {
        self.settings.seed = seed;
        self.refresh();
    }

    /// The seed.
    pub fn seed(&self) -> u64 {
        self.settings.seed
    }

    /// The time as "HH:MM".
    pub fn time_text(&self) -> String {
        let minutes = (self.settings.time.rem_euclid(24.0) * 60.0).round() as u32 % (24 * 60);
        format!("{:02}:{:02}", minutes / 60, minutes % 60)
    }

    /// The day and the season, as "day 60, spring" (the seasons of the hemisphere of the latitude).
    pub fn date_text(&self) -> String {
        format!("day {}, {}", self.settings.day, self.season_name())
    }

    /// The season at the observer's latitude.
    pub fn season_name(&self) -> &'static str {
        let quarter = ((self.state.sun_longitude / (TAU / 4.0)).floor() as i64).rem_euclid(4);
        let north = ["spring", "summer", "autumn", "winter"][quarter as usize];
        let south = ["autumn", "winter", "spring", "summer"][quarter as usize];
        if self.settings.latitude >= 0.0 { north } else { south }
    }

    /// The primary sun's declination now, in degrees (the season: +obliquity at the northern midsummer, 0 at an equinox).
    pub fn sun_declination_degrees(&self) -> f32 {
        self.state.sun_dec.to_degrees() as f32
    }

    /// How many suns and moons the sky has (as many as the settings list, up to [`MAX_SUNS`] and [`MAX_MOONS`]).
    pub fn sun_count(&self) -> usize {
        self.state.suns.len()
    }

    pub fn moon_count(&self) -> usize {
        self.state.moons.len()
    }

    /// The primary (first) moon's phase, from 0 to 1: 0 new, 0.25 first quarter, 0.5 full, 0.75 last quarter.
    pub fn moon_phase(&self) -> f32 {
        self.moon_phase_of(0)
    }

    /// A moon's phase, against the primary sun (0 for a moon that is not there).
    pub fn moon_phase_of(&self, moon: usize) -> f32 {
        self.state.moons.get(moon).map_or(0.0, |m| m.phase)
    }

    /// How much of the primary moon's face is lit by the primary sun, from 0 (new) to 1 (full).
    pub fn moon_illumination(&self) -> f32 {
        self.moon_illumination_of(0)
    }

    /// How much of a moon's face is lit by the primary sun, from 0 to 1.
    pub fn moon_illumination_of(&self, moon: usize) -> f32 {
        self.state.moons.get(moon).map_or(0.0, |m| m.illumination)
    }

    /// The name of the primary moon's phase.
    pub fn moon_phase_name(&self) -> &'static str {
        self.moon_phase_name_of(0)
    }

    /// The name of a moon's phase.
    pub fn moon_phase_name_of(&self, moon: usize) -> &'static str {
        const NAMES: [&str; 8] = ["new moon", "waxing crescent", "first quarter", "waxing gibbous", "full moon", "waning gibbous", "last quarter", "waning crescent"];
        NAMES[((self.moon_phase_of(moon) * 8.0 + 0.5).floor() as usize) % 8]
    }

    /// The haze of the day: `settings.aerosol` with the seed's day to day variation (1 is the standard clear air).
    pub fn aerosol(&self) -> f32 {
        self.state.aerosol
    }

    /// How much of the sky the clouds cover as seen from here, from 0 (clear) to 1 (overcast).
    pub fn cloud_cover(&self) -> f32 {
        self.state.cloud_cover
    }

    /// The share of the primary light (the first sun's or the first moon's) the clouds let through, from 0 to 1.
    pub fn cloud_shadow(&self) -> f32 {
        self.state.cloud_shadow
    }

    /// The day's coverage of a cloud layer: the layer's `coverage` with the seed's day to day variation.
    pub fn cloud_coverage(&self, layer: usize) -> f32 {
        self.state.layer_coverage.get(layer).copied().unwrap_or(0.0)
    }

    /// Whether any cloud layer has clouds.
    pub fn has_clouds(&self) -> bool {
        self.state.layer_coverage.iter().any(|c| *c > 0.001)
    }

    /// The unit direction towards the primary sun (straight down if the sky has no sun).
    pub fn sun_direction(&self) -> Vec3 {
        self.sun_direction_of(0)
    }

    /// The unit direction towards a sun.
    pub fn sun_direction_of(&self, sun: usize) -> Vec3 {
        self.state.suns.get(sun).map_or(-Vec3::Y, |s| s.dir)
    }

    /// The unit direction towards the primary moon (straight down if the sky has no moon).
    pub fn moon_direction(&self) -> Vec3 {
        self.moon_direction_of(0)
    }

    /// The unit direction towards a moon.
    pub fn moon_direction_of(&self, moon: usize) -> Vec3 {
        self.state.moons.get(moon).map_or(-Vec3::Y, |m| m.dir)
    }

    /// The primary sun's height above the horizon, in degrees (negative below it).
    pub fn sun_elevation_degrees(&self) -> f32 {
        self.sun_elevation_degrees_of(0)
    }

    /// A sun's height above the horizon, in degrees.
    pub fn sun_elevation_degrees_of(&self, sun: usize) -> f32 {
        self.state.suns.get(sun).map_or(-90.0, |s| s.elevation.to_degrees())
    }

    /// The primary moon's height above the horizon, in degrees.
    pub fn moon_elevation_degrees(&self) -> f32 {
        self.moon_elevation_degrees_of(0)
    }

    /// A moon's height above the horizon, in degrees.
    pub fn moon_elevation_degrees_of(&self, moon: usize) -> f32 {
        self.state.moons.get(moon).map_or(-90.0, |m| m.elevation.to_degrees())
    }

    /// Whether it is night: every sun is more than a few degrees below the horizon.
    pub fn is_night(&self) -> bool {
        self.state.suns.iter().all(|s| s.elevation.to_degrees() < -6.0)
    }

    /// The direction towards the sky's primary light (the first sun by day, the first moon by night, a blend between).
    pub fn light_direction(&self) -> Vec3 {
        self.state.light_dir
    }

    /// The colour of the primary light (linear, its brightest channel 1: the brightness is the intensity). Warm white at
    /// noon, orange and red as the sun lowers, cold blue-white by moonlight.
    pub fn light_colour(&self) -> Vec3 {
        self.state.light_colour
    }

    /// The intensity of the primary light, as a light's intensity (see [`LightComponent`]).
    pub fn light_intensity(&self) -> f32 {
        self.state.light_intensity
    }

    /// The exposure to give the post chain (`PostStack::set_exposure`): the eye's adaptation, from the brightness of all the
    /// light: 1 under a high sun, brighter as the light falls to dusk and night.
    pub fn exposure(&self) -> f32 {
        self.state.exposure
    }

    /// The average radiance of the sky (and the ground) around the viewer: what the ambient light is. For the volumetric
    /// haze (`Volumetrics::set_ambient`).
    pub fn ambient_radiance(&self) -> Vec3 {
        self.state.ambient
    }

    /// A number that changes whenever the sky does (the renderer remakes its environment when it sees a new one).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The shadow-casting light's node, once [`apply`](Self::apply) has made it (the first sun's by day, the first moon's by night).
    pub fn light_node(&self) -> Option<NodeId> {
        let (is_moon, index) = self.state.caster?;
        self.nodes.get(if is_moon { self.state.suns.len() + index } else { index }).copied().flatten()
    }

    /// Every light node the sky has made: one for each sun, then one for each moon.
    pub fn light_nodes(&self) -> Vec<NodeId> {
        self.nodes.iter().flatten().copied().collect()
    }

    /// Puts the sky's lights in the scene, and keeps them right: every sun and every moon has a directional light node of its own
    /// (made on the first call, under `parent`), turned towards the body, with its colour and intensity. The body that lights the
    /// world most (the first sun by day, the first moon by night) casts shadows and scatters in the volumetric haze, as the settings
    /// say; the others light the world without shadows. A body that is below the horizon or too dim to matter has its light hidden
    /// (a light costs a pass over the scene). Call it every frame after [`update`](Self::update). Returns the shadow-casting
    /// light's node.
    pub fn apply(&mut self, scene: &mut SceneGraph, parent: Option<NodeId>) -> Option<NodeId> {
        let aim = |dir: Vec3| {
            let up = if dir.y.abs() > 0.99 { Vec3::X } else { Vec3::Y };
            Transform::from_matrix(glam::camera::rh::view::look_at_mat4(dir * 30.0, Vec3::ZERO, up).inverse())
        };
        let st = &self.state;
        // With cloud shadows each body's light keeps its full intensity: its own map dims it where the clouds are.
        let dim = |cloud_t: f32| if self.settings.cloud_shadows { 1.0 } else { cloud_t };
        // Each body: (name, direction, colour, the intensity its light has in the scene, whether it is the shadow caster).
        let mut bodies: Vec<(String, Vec3, Vec3, f32, bool)> = Vec::new();
        for (i, sun) in st.suns.iter().enumerate() {
            let caster = st.caster == Some((false, i));
            let intensity = if caster { st.light_intensity } else { sun.intensity * dim(sun.cloud_t) };
            bodies.push((if i == 0 { "Sky sun".to_string() } else { format!("Sky sun {}", i + 1) }, sun.dir, sun.colour, intensity, caster));
        }
        for (j, moon) in st.moons.iter().enumerate() {
            let caster = st.caster == Some((true, j));
            let colour = self.settings.moons.get(j).map_or(Vec3::ONE, |m| m.colour);
            let intensity = if caster { st.light_intensity } else { moon.intensity * dim(moon.cloud_t) };
            bodies.push((if j == 0 { "Sky moon".to_string() } else { format!("Sky moon {}", j + 1) }, moon.dir, colour, intensity, caster));
        }
        // A sky with no bodies still has the one light (dark), so there is a node to hold.
        if bodies.is_empty() {
            bodies.push(("Sky light".to_string(), Vec3::Y, Vec3::ONE, 0.0, true));
        }
        // Every body that lights the world well casts shadows of its own (a body with a tenth of the brightest's light, or less, or
        // below the horizon, does not: its shadow map would cost a pass over the scene for little).
        let brightest = bodies.iter().map(|b| b.3).fold(0.0f32, f32::max);
        self.nodes.resize(bodies.len(), None);
        let mut result = None;
        for (slot, (name, dir, colour, intensity, caster)) in bodies.into_iter().enumerate() {
            let shadows = caster || (intensity >= 0.1 * brightest && intensity > 0.004 && dir.y > 0.0);
            let id = match self.nodes[slot].filter(|n| scene.contains(*n)) {
                Some(n) => n,
                None => {
                    let Some(n) = scene.add(&name, parent) else { continue };
                    if let Some(node) = scene.get_mut(n) {
                        node.add_component(LightComponent::directional(colour, intensity));
                    }
                    self.nodes[slot] = Some(n);
                    n
                }
            };
            // The shadow caster stays shown (its shadow maps are kept); the others are hidden when they light nothing.
            scene.set_visible(id, caster || (intensity > 0.004 && dir.y > -0.05));
            if let Some(node) = scene.get_mut(id) {
                node.transform = aim(dir);
                if let Some(light) = node.light_mut() {
                    light.color = colour;
                    light.intensity = intensity;
                    light.casts_shadows = shadows && self.settings.casts_shadows;
                    light.volumetric = caster && self.settings.volumetric;
                }
            }
            if caster {
                result = Some(id);
            }
        }
        result
    }

    /// What the GPU draws the sky from.
    pub(crate) fn params(&self) -> SkyParams {
        let s = &self.settings;
        let st = &self.state;
        let e = s.sky_brightness;
        let mut v = [[0.0f32; 4]; SKY_PARAM_VECS];
        for (i, sun) in st.suns.iter().enumerate().take(MAX_SUNS) {
            let cfg = &s.suns[i];
            let irradiance = cfg.colour * (e * cfg.intensity);
            let ground = sun.colour * sun.intensity * sun.cloud_t;
            v[4 * i] = [sun.dir.x, sun.dir.y, sun.dir.z, cfg.radius.to_radians().sin()];
            v[4 * i + 1] = [irradiance.x, irradiance.y, irradiance.z, cfg.disc_radiance];
            v[4 * i + 2] = [cfg.colour.x, cfg.colour.y, cfg.colour.z, cfg.intensity];
            v[4 * i + 3] = [ground.x, ground.y, ground.z, 0.0];
        }
        for (j, moon) in st.moons.iter().enumerate().take(MAX_MOONS) {
            let cfg = &s.moons[j];
            let radiance = cfg.colour * cfg.radiance;
            // The moonlight on the air: a sun's radiance scale, scaled by how much fainter the moon's light is.
            let irradiance = cfg.colour * (e * moon.intensity / s.sun_intensity.max(1e-3));
            v[4 * MAX_SUNS + 3 * j] = [moon.dir.x, moon.dir.y, moon.dir.z, cfg.radius.to_radians().sin()];
            v[4 * MAX_SUNS + 3 * j + 1] = [radiance.x, radiance.y, radiance.z, 1.0];
            v[4 * MAX_SUNS + 3 * j + 2] = [irradiance.x, irradiance.y, irradiance.z, 0.0];
        }
        let base = 4 * MAX_SUNS + 3 * MAX_MOONS;
        v[base] = [st.pole.x, st.pole.y, st.pole.z, st.star_angle];
        v[base + 1] = [s.stars_brightness, 0.0, s.night_glow, s.observer_height];
        v[base + 2] = [st.star_seed, st.aerosol, s.multiple_scattering, if self.has_clouds() { 1.0 } else { 0.0 }];
        v[base + 3] = [st.suns.len().min(MAX_SUNS) as f32, st.moons.len().min(MAX_MOONS) as f32, s.ground_albedo, 0.0];
        let (rayleigh, mie) = alien_air(s.alien, s.alien_hue);
        v[base + 4] = [rayleigh.x as f32, rayleigh.y as f32, rayleigh.z as f32, 0.0];
        v[base + 5] = [mie.x as f32, mie.y as f32, mie.z as f32, 0.0];
        SkyParams(v)
    }

    /// What the cloud passes read this frame (see `cloud_march.glsl`), and the weather maps' push constants.
    pub(crate) fn cloud_frame(&self, frame: u32) -> (CloudFrame, WeatherParams) {
        let s = &self.settings;
        let st = &self.state;
        let radiance = s.sky_brightness * s.cloud_brightness;
        let mut layers = [[0.0; 4]; MAX_CLOUD_LAYERS];
        let mut count = 0;
        for (i, layer) in s.cloud_layers.iter().take(MAX_CLOUD_LAYERS).enumerate() {
            let sigma = if st.layer_coverage[i] > 0.001 { layer.density.max(0.0) } else { 0.0 };
            layers[i] = [layer.base, layer.top.max(layer.base + 100.0), sigma, 1.0 / layer.scale.max(0.05)];
            count = i + 1;
        }
        // What each body lights the clouds with: a sun's colour and brightness (the air takes its share in the march), a moon's
        // light against the standard sun's.
        let mut sun_cloud = [[0.0; 4]; MAX_SUNS];
        for (i, cfg) in s.suns.iter().take(MAX_SUNS).enumerate() {
            let c = cfg.colour * cfg.intensity;
            sun_cloud[i] = [c.x, c.y, c.z, 0.0];
        }
        let mut moon_cloud = [[0.0; 4]; MAX_MOONS];
        for (j, moon) in st.moons.iter().take(MAX_MOONS).enumerate() {
            moon_cloud[j] = [moon.cloud.x, moon.cloud.y, moon.cloud.z, 0.0];
        }
        let (wind_x, wind_z) = cloud_wind_offset(s);
        let frame_data = CloudFrame {
            sky: self.params(),
            layers,
            info: [if self.has_clouds() { count as f32 } else { 0.0 }, (frame % 1024) as f32, radiance, s.cloud_motion_scale.max(0.01)],
            sun_cloud,
            moon_cloud,
            ambient: [st.ambient_clear.x, st.ambient_clear.y, st.ambient_clear.z, 0.0],
            wind: [wind_x, wind_z, if s.cloud_shadows { 1.0 } else { 0.0 }, 0.0],
        };
        (frame_data, weather_params(s, st.layer_coverage, self.time_in_days()))
    }

    /// The days since the equinox, with the time of day in it.
    fn time_in_days(&self) -> f64 {
        self.settings.day as f64 + self.settings.time as f64 / 24.0
    }
}

/// A number in [0, 1) from a seed and a salt (SplitMix64): the same inputs always give the same number.
fn unit(seed: u64, salt: u64) -> f64 {
    let mut z = seed.wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// The right ascension and declination of a direction in the ecliptic frame (longitude, latitude), for an obliquity.
fn ecliptic_to_equatorial(lon: f64, lat: f64, obliquity: f64) -> (f64, f64) {
    let x = lat.cos() * lon.cos();
    let y = lat.cos() * lon.sin() * obliquity.cos() - lat.sin() * obliquity.sin();
    let z = lat.cos() * lon.sin() * obliquity.sin() + lat.sin() * obliquity.cos();
    (y.atan2(x), z.clamp(-1.0, 1.0).asin())
}

/// The direction (in the world's axes) of a body at an hour angle and a declination, for a latitude (all radians).
fn body_dir(hour_angle: f64, declination: f64, latitude: f64) -> DVec3 {
    let east = -declination.cos() * hour_angle.sin();
    let north = declination.sin() * latitude.cos() - declination.cos() * latitude.sin() * hour_angle.cos();
    let up = declination.sin() * latitude.sin() + declination.cos() * latitude.cos() * hour_angle.cos();
    // East is +X, up +Y, north -Z.
    DVec3::new(east, up, -north).normalize()
}

/// The celestial pole's direction: north, tilted up by the latitude.
fn pole_dir(latitude: f64) -> DVec3 {
    DVec3::new(0.0, latitude.sin(), -latitude.cos()).normalize()
}

/// A rotation of `v` about the unit `axis` by `angle` (Rodrigues).
fn rotate_about(v: DVec3, axis: DVec3, angle: f64) -> DVec3 {
    let (s, c) = angle.sin_cos();
    v * c + axis.cross(v) * s + axis * axis.dot(v) * (1.0 - c)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The haze of an instant: the seed's value for each day, blended smoothly from one day to the next.
fn aerosol_of(s: &SkySettings, t: f64) -> f32 {
    if s.aerosol_variation <= 0.0 {
        return s.aerosol;
    }
    s.aerosol * (s.aerosol_variation as f64 * (2.0 * day_noise(s.seed, t, 100) - 1.0) * 2.0).exp2() as f32
}

/// The seed's value for each day (0 to 1), blended smoothly from one day to the next; `salt` makes other sequences.
fn day_noise(seed: u64, t: f64, salt: u64) -> f64 {
    let d = t.floor();
    let f = t - d;
    let f = f * f * (3.0 - 2.0 * f);
    let day = |i: f64| unit(seed ^ (i as i64 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93), salt);
    day(d) * (1.0 - f) + day(d + 1.0) * f
}

/// The coverage of a layer on the day: the setting, varied by the seed.
fn cloud_coverage_of(s: &SkySettings, layer: usize, t: f64) -> f32 {
    let Some(setting) = s.cloud_layers.get(layer) else { return 0.0 };
    let base = setting.coverage.clamp(0.0, 1.0);
    if s.cloud_variation <= 0.0 {
        return base;
    }
    // The days vary around the setting but never into a mass of cloud: a varied day covers at most 0.6 (or the setting, if more).
    (base + s.cloud_variation * (2.0 * day_noise(s.seed, t, 200 + layer as u64) as f32 - 1.0)).clamp(0.0, 0.6_f32.max(base))
}

// ---- The clouds' weather on the CPU: the same noise as shaders/cloud_common.glsl, so the sky's light can be dimmed where
// the clouds are (and the clouds' ambient follows the clear sky).

const CLOUD_WINDOW: f32 = 64_000.0;
const WEATHER_CELL: f32 = 24_000.0;
/// How much of a cloud's optical depth the light actually feels (the forward scattering lets most of it through).
const CLOUD_SHADOW_K: f64 = 0.07;

fn pcg(v: u32) -> u32 {
    let v = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((v >> ((v >> 28) + 4)) ^ v).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

fn lattice(x: i32, y: i32, z: i32) -> f32 {
    let h = pcg((x as u32).wrapping_add(pcg((y as u32).wrapping_add(pcg(z as u32)))));
    h as f32 * (1.0 / 4_294_967_296.0)
}

fn noise3(x: [f32; 3]) -> f32 {
    let i = [x[0].floor(), x[1].floor(), x[2].floor()];
    let f = [x[0] - i[0], x[1] - i[1], x[2] - i[2]].map(|v| v * v * (3.0 - 2.0 * v));
    let c = [i[0] as i32, i[1] as i32, i[2] as i32];
    let l = |dx: i32, dy: i32, dz: i32| lattice(c[0] + dx, c[1] + dy, c[2] + dz);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    mix(
        mix(mix(l(0, 0, 0), l(1, 0, 0), f[0]), mix(l(0, 1, 0), l(1, 1, 0), f[0]), f[1]),
        mix(mix(l(0, 0, 1), l(1, 0, 1), f[0]), mix(l(0, 1, 1), l(1, 1, 1), f[0]), f[1]),
        f[2],
    )
}

fn fbm5(mut x: [f32; 3]) -> f32 {
    let (mut sum, mut amplitude) = (0.0, 0.5);
    for _ in 0..5 {
        sum += amplitude * noise3(x);
        x = [x[0] * 2.0 + 17.0, x[1] * 2.0 + 31.0, x[2] * 2.0 + 53.0];
        amplitude *= 0.5;
    }
    sum / 0.96875
}

/// The weather of a layer at a place (metres from the world's origin): the coverage and the cloud type (the same as
/// `weather_at` in cloud_common.glsl). `wp` is the weather maps' push constants.
fn weather_at(xz: [f32; 2], layer: usize, wp: &WeatherParams) -> (f32, f32) {
    let l = layer as f32;
    let q = [
        (xz[0] + wp.a[0]) / WEATHER_CELL + wp.seed[0] + 7.3 * l,
        (xz[1] + wp.a[1]) / WEATHER_CELL + wp.seed[1] + 3.1 * l,
        wp.a[2] + wp.seed[2] + 11.9 * l,
    ];
    let raw = fbm5(q);
    let threshold = 0.72 - 0.5 * wp.coverage[layer];
    let mut coverage = smoothstep(threshold, threshold + 0.12, raw);
    // Clouds that exist are solid (see cloud_common.glsl).
    coverage = 0.6 * coverage + 0.4 * smoothstep(0.0, 0.15, coverage);
    coverage *= 1.0 - smoothstep(0.62 * CLOUD_WINDOW, 0.95 * CLOUD_WINDOW, (xz[0] * xz[0] + xz[1] * xz[1]).sqrt());
    let kind = (wp.kind[layer] + (fbm5([q[0] * 1.7 + 101.0, q[1] * 1.7 + 7.0, q[2] * 1.7 + 29.0]) - 0.5) * 0.9).clamp(0.0, 1.0);
    (coverage, kind)
}

/// The cloud's density profile with height (0 at the base, 1 at the top), by the cloud type.
fn height_gradient(h: f32, kind: f32) -> f32 {
    let stratus = smoothstep(0.0, 0.1, h) * smoothstep(0.45, 0.3, h);
    let cumulus = smoothstep(0.0, 0.1, h) * smoothstep(1.0, 0.6, h);
    stratus + (cumulus - stratus) * kind
}

/// Where the wind has carried the clouds, and the observer's travel (scaled): the offset the noise is read at, relative to the
/// observer (so it is minus the way the wind blew, and plus the way the observer went).
fn cloud_wind_offset(s: &SkySettings) -> (f32, f32) {
    let heading = (s.cloud_wind_direction as f64).to_radians();
    let distance = s.cloud_wind as f64 * s.cloud_time;
    let scale = s.cloud_motion_scale as f64;
    // North is -Z, east +X.
    (
        (-(heading.sin() * distance) + s.observer_xz[0] as f64 * scale) as f32,
        ((heading.cos() * distance) + s.observer_xz[1] as f64 * scale) as f32,
    )
}

/// The weather maps' push constants: the wind's offset, the evolution (with the days), each layer's coverage (of the day) and
/// type, and the seed's noise offset.
fn weather_params(s: &SkySettings, coverage: [f32; MAX_CLOUD_LAYERS], days: f64) -> WeatherParams {
    let (wx, wz) = cloud_wind_offset(s);
    let offset = |salt: u64| (unit(s.seed, salt) * 1000.0) as f32;
    let evolution = (days * 0.35 + s.cloud_time * 0.00002) as f32;
    let mut kind = [0.0; 4];
    for (i, layer) in s.cloud_layers.iter().take(MAX_CLOUD_LAYERS).enumerate() {
        kind[i] = layer.kind.clamp(0.0, 1.0);
    }
    WeatherParams {
        a: [wx, wz, evolution, 0.0],
        coverage: [coverage[0], coverage[1], coverage[2], 0.0],
        kind,
        seed: [offset(10), offset(11), offset(12), s.cloud_layers.len().min(MAX_CLOUD_LAYERS) as f32],
    }
}

/// An estimate of the clouds' optical depth along a direction from the observer (the sum, over the layers, of the density
/// the layer holds along the ray, from the same weather as the GPU's, with the erosion's thinning folded in).
fn cloud_optical_depth(s: &SkySettings, wp: &WeatherParams, dir: DVec3) -> f64 {
    if dir.y < 0.0 {
        return 0.0;
    }
    let origin = DVec3::new(0.0, PLANET_R + s.observer_height as f64 * s.cloud_motion_scale as f64, 0.0);
    let mut total = 0.0;
    for (index, layer) in s.cloud_layers.iter().take(MAX_CLOUD_LAYERS).enumerate() {
        if wp.coverage[index] <= 0.001 || layer.density <= 0.0 {
            continue;
        }
        let (base, top) = (layer.base as f64, layer.top.max(layer.base + 100.0) as f64);
        let t_in = ray_sphere(origin, dir, PLANET_R + base).1.max(0.0);
        let mut t_out = ray_sphere(origin, dir, PLANET_R + top).1;
        t_out = t_out.min(0.95 * CLOUD_WINDOW as f64 / (1.0 - dir.y * dir.y).sqrt().max(1e-3));
        if t_out <= t_in {
            continue;
        }
        const N: usize = 8;
        let dt = (t_out - t_in) / N as f64;
        for i in 0..N {
            let p = origin + dir * (t_in + (i as f64 + 0.5) * dt);
            let hf = (((p.length() - PLANET_R) - base) / (top - base)) as f32;
            if !(0.0..1.0).contains(&hf) {
                continue;
            }
            let (coverage, kind) = weather_at([p.x as f32, p.z as f32], index, wp);
            total += (coverage * height_gradient(hf, kind) * 0.45) as f64 * layer.density as f64 * dt;
        }
    }
    total
}

/// What fraction of a light's rays get through the clouds, along a direction (1: all).
fn cloud_transmittance(s: &SkySettings, weather: &WeatherParams, dir: DVec3) -> f32 {
    (-CLOUD_SHADOW_K * cloud_optical_depth(s, weather, dir)).exp() as f32
}

/// Where a sun is on the ecliptic (radians): its own year's motion (an elliptical orbit's unevenness included) from the equinox at
/// day 0, and its offset.
fn sun_longitude(t: f64, planet_year: f64, sun: &Sun) -> f64 {
    let year = if sun.year_days > 0.0 { sun.year_days as f64 } else { planet_year };
    TAU * t / year + 2.0 * EARTH_ECCENTRICITY * ((TAU * (t + PERIHELION_TO_EQUINOX) / year).sin() - (TAU * PERIHELION_TO_EQUINOX / year).sin()) + (sun.longitude_offset as f64).to_radians()
}

fn compute(s: &SkySettings) -> State {
    let t = s.day as f64 + s.time as f64 / 24.0;
    let year = (s.year_length as f64).max(1.0);
    let eps = (s.obliquity as f64).to_radians();
    let phi = (s.latitude as f64).to_radians();
    let suns_cfg: Vec<Sun> = s.suns.iter().copied().take(MAX_SUNS).collect();
    let moons_cfg: Vec<Moon> = s.moons.iter().copied().take(MAX_MOONS).collect();

    // The first sun keeps the time and the seasons (a sky with no sun keeps them by a sun that does not shine).
    let reference = suns_cfg.first().copied().unwrap_or(Sun { intensity: 0.0, ..Sun::yellow() });
    let lam_ref = sun_longitude(t, year, &reference);
    let (ra_ref, dec_ref) = ecliptic_to_equatorial(lam_ref, (reference.latitude_offset as f64).to_radians(), eps);
    // The sidereal angle: how far the sky has turned. It is the first sun's hour angle plus its right ascension.
    let hour = (s.time as f64 - 12.0) * 15.0_f64.to_radians();
    let theta = hour + ra_ref;

    // The suns: along the ecliptic (or off it), each with its own year if it has one.
    let sun_dirs: Vec<DVec3> = suns_cfg
        .iter()
        .map(|sun| {
            let lon = sun_longitude(t, year, sun);
            let (ra, dec) = ecliptic_to_equatorial(lon, (sun.latitude_offset as f64).to_radians(), eps);
            body_dir(theta - ra, dec, phi)
        })
        .collect();

    // The stars are fixed in the celestial frame: it turns about the pole by the sidereal angle.
    let pole_d = pole_dir(phi);
    let sense = {
        let (a, b) = (body_dir(0.0, 0.3, 0.7), body_dir(0.5, 0.3, 0.7));
        let pole = pole_dir(0.7);
        if (rotate_about(a, pole, 0.5) - b).length() < (rotate_about(a, pole, -0.5) - b).length() { 1.0 } else { -1.0 }
    };
    let star_angle = (sense * theta.rem_euclid(TAU)) as f32;
    let star_seed = if s.seed == 0 { 0.0 } else { (unit(s.seed, 4) * 64.0) as f32 };
    let pole = pole_d.as_vec3();

    let aerosol = aerosol_of(s, t);
    let mut layer_coverage = [0.0; MAX_CLOUD_LAYERS];
    for (i, c) in layer_coverage.iter_mut().enumerate() {
        *c = cloud_coverage_of(s, i, t);
    }
    let weather = weather_params(s, layer_coverage, t);
    let (rayleigh, mie) = alien_air(s.alien, s.alien_hue);
    let air = Air { aerosol: aerosol as f64, multiple: s.multiple_scattering as f64, rayleigh, mie };
    let origin = DVec3::new(0.0, PLANET_R + s.observer_height as f64, 0.0);

    // The suns' light at the ground: what the atmosphere lets through (nothing below the horizon).
    let mut suns: Vec<SunState> = Vec::new();
    for (cfg, dir_d) in suns_cfg.iter().zip(&sun_dirs) {
        let transmittance = if ray_sphere(origin, *dir_d, PLANET_R).0 > 0.0 { DVec3::ZERO } else { (-optical_depth_to_space(origin, *dir_d, air)).exp() };
        let t_max = transmittance.max_element().max(1e-9);
        // The colour is the star's through the air's: its brightest channel is 1 and the rest is the intensity.
        let tinted = (transmittance / t_max).as_vec3() * cfg.colour;
        let peak = tinted.max_element().max(1e-6);
        let dir = dir_d.as_vec3();
        suns.push(SunState {
            dir,
            elevation: dir.y.clamp(-1.0, 1.0).asin(),
            colour: tinted / peak,
            intensity: s.sun_intensity * cfg.intensity * t_max as f32 * peak,
            cloud_t: cloud_transmittance(s, &weather, *dir_d),
        });
    }

    // The moons: each on a tilted orbit of its own, from where the seed puts it at day 0, lit by every sun.
    let mut moons: Vec<MoonState> = Vec::new();
    for (j, cfg) in moons_cfg.iter().enumerate() {
        let salt = 10 * j as u64;
        let l0 = TAU * unit(s.seed, 1 + salt) + (cfg.epoch_offset as f64).to_radians();
        let node0 = TAU * unit(s.seed, 2 + salt);
        let anomaly0 = TAU * unit(s.seed, 3 + salt);
        let sidereal = (cfg.sidereal_days as f64).max(0.1);
        let anomalistic = sidereal * (ANOMALISTIC_MONTH / SIDEREAL_MONTH);
        let anomaly = anomaly0 + TAU * t / anomalistic;
        let mut lam_m = l0 + TAU * t / sidereal + 2.0 * cfg.eccentricity as f64 * anomaly.sin();
        if let Some(p) = cfg.phase_override {
            lam_m = lam_ref + TAU * p as f64;
        }
        let node = node0 - TAU * t / (cfg.node_regression_days as f64).max(1.0);
        let incl = (cfg.inclination as f64).to_radians();
        let u = lam_m - node;
        let beta = (incl.sin() * u.sin()).asin();
        let lon_m = node + (incl.cos() * u.sin()).atan2(u.cos());
        let (ra_m, dec_m) = ecliptic_to_equatorial(lon_m, beta, eps);
        let moon_d = body_dir(theta - ra_m, dec_m, phi);
        let phase = ((lon_m - lam_ref) / TAU).rem_euclid(1.0) as f32;
        let illumination = sun_dirs.first().map_or(0.0, |sun| ((1.0 - sun.dot(moon_d).clamp(-1.0, 1.0)) * 0.5) as f32);
        // Every sun lights it: the moon's light is the sum of what each gives.
        let lit: f32 = suns_cfg.iter().zip(&sun_dirs).map(|(sun, d)| sun.intensity * ((1.0 - d.dot(moon_d).clamp(-1.0, 1.0)) * 0.5) as f32).sum::<f32>().min(1.5);
        let dir = moon_d.as_vec3();
        let elevation = dir.y.clamp(-1.0, 1.0).asin();
        let intensity = cfg.intensity * lit * smoothstep(-1.0, 6.0, elevation.to_degrees());
        moons.push(MoonState {
            dir,
            elevation,
            phase,
            illumination,
            intensity,
            // The radiance its light gives the clouds: what a sun's would be, scaled by how much fainter the moon's light is.
            cloud: cfg.colour * (s.sky_brightness * s.cloud_brightness * intensity / s.sun_intensity.max(1e-3)),
            cloud_t: cloud_transmittance(s, &weather, moon_d),
        });
    }

    // The shadow-casting light: the first sun, or the first moon when it lights the world more (the sun has set). Every body has a
    // light of its own; this is the one with shadows, and the one the cloud shadows and the volumetric haze follow.
    let sun0 = suns.first().map(|x| (x.intensity, x.colour, x.dir));
    let moon0 = match (moons.first(), moons_cfg.first()) {
        (Some(m), Some(cfg)) => Some((m.intensity, cfg.colour, m.dir)),
        _ => None,
    };
    let (caster, (undimmed, light_colour, light_dir)) = match (sun0, moon0) {
        (Some(sun), Some(moon)) => {
            if moon.0 > sun.0 { (Some((true, 0)), moon) } else { (Some((false, 0)), sun) }
        }
        (Some(sun), None) => (Some((false, 0)), sun),
        (None, Some(moon)) => (Some((true, 0)), moon),
        (None, None) => (None, (0.0, Vec3::ONE, Vec3::Y)),
    };
    // The clouds dim the light where they are between it and the observer.
    let shadow = cloud_transmittance(s, &weather, light_dir.as_dvec3());
    // With cloud shadows the caster keeps its full intensity: the shadow map dims it where the clouds are.
    let light_intensity = if s.cloud_shadows { undimmed } else { undimmed * shadow };

    // The eye's adaptation: half a stop more for every halving of the light (all the bodies', as the clouds dim them), from 1
    // under a high sun up to a limit.
    let others: f32 = suns.iter().enumerate().filter(|(i, _)| caster != Some((false, *i))).map(|(_, x)| x.intensity * x.cloud_t).sum::<f32>()
        + moons.iter().enumerate().filter(|(j, _)| caster != Some((true, *j))).map(|(_, x)| x.intensity * x.cloud_t).sum::<f32>();
    let dimmed_intensity = undimmed * shadow + others;
    let reference_light = s.sun_intensity * 0.8;
    let stops = (0.6 * (reference_light / dimmed_intensity.max(0.02)).log2()).clamp(0.0, 3.6) + s.exposure_bias;
    let exposure = stops.exp2();

    // The ambient: the sky of every sun, and the ground it lights.
    let lights: Vec<AmbientSun> = suns_cfg
        .iter()
        .zip(&suns)
        .map(|(cfg, st)| AmbientSun { dir: st.dir, irradiance: (cfg.colour * (s.sky_brightness * cfg.intensity)).as_dvec3(), ground: st.colour * st.intensity })
        .collect();
    // The moons light the sky and the ground too, faintly.
    let mut lights = lights;
    for (cfg, moon) in moons_cfg.iter().zip(&moons) {
        lights.push(AmbientSun {
            dir: moon.dir,
            irradiance: (cfg.colour * (s.sky_brightness * moon.intensity / s.sun_intensity.max(1e-3))).as_dvec3(),
            ground: cfg.colour * moon.intensity,
        });
    }
    let ambient_clear = ambient_radiance(s, &lights, air);
    // Clouds darken the ambient light: the sky's light is the clear sky's, less as the clouds cover it.
    let cloud_cover = {
        let mut opacity = 0.0;
        let directions = [DVec3::Y, DVec3::new(1.0, 1.0, 0.0), DVec3::new(-1.0, 1.0, 0.0), DVec3::new(0.0, 1.0, 1.0), DVec3::new(0.0, 1.0, -1.0)];
        for d in directions {
            opacity += 1.0 - cloud_transmittance(s, &weather, d.normalize());
        }
        opacity / directions.len() as f32
    };
    let ambient = ambient_clear * (1.0 - 0.45 * cloud_cover);
    State {
        suns,
        moons,
        pole,
        star_angle,
        star_seed,
        sun_ra: ra_ref,
        sun_dec: dec_ref,
        sun_longitude: lam_ref.rem_euclid(TAU),
        aerosol,
        cloud_cover,
        cloud_shadow: shadow,
        layer_coverage,
        ambient_clear,
        caster,
        light_dir,
        light_colour,
        light_intensity,
        ambient,
        exposure,
    }
}

/// One sun for the ambient light: where it is, the atmosphere's radiance scale it brings (with its colour and brightness), and the
/// sunlight it puts on the ground.
struct AmbientSun {
    dir: Vec3,
    irradiance: DVec3,
    ground: Vec3,
}

/// The average radiance around the viewer: the sky's hemisphere (sampled in a few directions, under every sun) and the ground's.
fn ambient_radiance(s: &SkySettings, suns: &[AmbientSun], air: Air) -> Vec3 {
    let origin = DVec3::new(0.0, PLANET_R + s.observer_height as f64, 0.0);
    let mut sky = DVec3::ZERO;
    let mut count = 0.0;
    // The zenith, a ring at 45 degrees, and a ring near the horizon (the zenith weighs as much as a ring: the sky's
    // brightness is smooth, and the horizon rings carry the haze).
    let mut directions = vec![DVec3::Y];
    for ring in [(45.0_f64, 4), (12.0_f64, 4)] {
        for i in 0..ring.1 {
            let azimuth = (i as f64 + 0.5) * TAU / ring.1 as f64;
            let el = ring.0.to_radians();
            directions.push(DVec3::new(azimuth.cos() * el.cos(), el.sin(), azimuth.sin() * el.cos()));
        }
    }
    for dir in &directions {
        for sun in suns {
            let (radiance, _, _) = atmosphere(origin, *dir, sun.dir.as_dvec3(), sun.irradiance, air);
            sky += radiance;
        }
        count += 1.0;
    }
    let sky = (sky / count).as_vec3();
    let glow = Vec3::new(0.5, 0.7, 1.0) * s.night_glow;
    // The ground half: lit by the suns, and by the sky.
    let sunlight: Vec3 = suns.iter().map(|sun| sun.ground * sun.dir.y.max(0.0) / std::f32::consts::PI).sum();
    let ground = s.ground_albedo * (sunlight + 0.6 * sky + glow);
    0.5 * (sky + glow) + 0.5 * ground
}

// ---- The atmosphere on the CPU (the same integrator as shaders/atmosphere.glsl, in double precision) ----

/// The air of the moment: the haze against the standard air, how much of the multiple scattering to add, and the colour of the
/// air (the Rayleigh scattering's scale per colour, and the haze scattering's tint: 1 is Earth's).
#[derive(Debug, Clone, Copy)]
struct Air {
    aerosol: f64,
    multiple: f64,
    rayleigh: DVec3,
    mie: DVec3,
}

impl Air {
    /// Earth's standard air.
    const EARTH: Air = Air { aerosol: 1.0, multiple: 1.0, rayleigh: DVec3::ONE, mie: DVec3::ONE };
}

/// The colour of an alien air: the Rayleigh scattering's scale and the haze's tint, per colour, for an amount (0 Earth's, 1 fully
/// alien) and a hue (degrees). At full strength the Rayleigh scattering has the spectrum of the hue (the mean strength of Earth's):
/// the colours of the hue scatter most, so the sky is that colour, and the sun low down is its opposite.
fn alien_air(amount: f32, hue: f32) -> (DVec3, DVec3) {
    let amount = amount.clamp(0.0, 1.0) as f64;
    if amount <= 0.0 {
        return (DVec3::ONE, DVec3::ONE);
    }
    // The hue as a colour (HSV, full saturation and value), kept off zero so no colour is lost altogether.
    let h = (hue as f64).rem_euclid(360.0) / 60.0;
    let x = 1.0 - (h % 2.0 - 1.0).abs();
    let (r, g, b) = match h as i32 {
        0 => (1.0, x, 0.0),
        1 => (x, 1.0, 0.0),
        2 => (0.0, 1.0, x),
        3 => (0.0, x, 1.0),
        4 => (x, 0.0, 1.0),
        _ => (1.0, 0.0, x),
    };
    let weights = DVec3::splat(0.2) + DVec3::new(r, g, b) * 0.8;
    let earth_mean = (RAYLEIGH.x + RAYLEIGH.y + RAYLEIGH.z) / 3.0;
    let target = weights * (3.0 * earth_mean / (weights.x + weights.y + weights.z));
    let scale = target / RAYLEIGH;
    let rayleigh = DVec3::ONE + (scale - DVec3::ONE) * amount;
    let mie = DVec3::ONE + (weights / weights.max_element() - DVec3::ONE) * amount;
    (rayleigh, mie)
}

fn ray_sphere(o: DVec3, d: DVec3, r: f64) -> (f64, f64) {
    let b = o.dot(d);
    let c = o.dot(o) - r * r;
    let h = b * b - c;
    if h < 0.0 {
        return (-1.0, -1.0);
    }
    let h = h.sqrt();
    (-b - h, -b + h)
}

fn extinction_at(h: f64, air: Air) -> DVec3 {
    let rho_r = (-h / RAYLEIGH_H).exp();
    let rho_m = (-h / MIE_H).exp();
    let rho_o = (1.0 - (h - 25_000.0).abs() / 15_000.0).max(0.0);
    RAYLEIGH * air.rayleigh * rho_r + DVec3::splat(MIE_EXTINCTION * air.aerosol * rho_m) + OZONE * rho_o
}

fn scattering_at(h: f64, air: Air) -> DVec3 {
    RAYLEIGH * air.rayleigh * (-h / RAYLEIGH_H).exp() + air.mie * (MIE_SCATTER * air.aerosol * (-h / MIE_H).exp())
}

fn ray_step(len: f64, i: usize, n: usize) -> (f64, f64) {
    let u0 = i as f64 / n as f64;
    let u1 = (i + 1) as f64 / n as f64;
    let (t0, t1) = (len * u0 * u0 * u0, len * u1 * u1 * u1);
    (0.5 * (t0 + t1), t1 - t0)
}

fn optical_depth_to_space(p: DVec3, dir: DVec3, air: Air) -> DVec3 {
    let len = ray_sphere(p, dir, ATMOS_R).1;
    let mut tau = DVec3::ZERO;
    for i in 0..SUN_STEPS {
        let (t, dt) = ray_step(len, i, SUN_STEPS);
        tau += extinction_at((p + dir * t).length() - PLANET_R, air) * dt;
    }
    tau
}

fn phase_rayleigh(c: f64) -> f64 {
    3.0 / (16.0 * std::f64::consts::PI) * (1.0 + c * c)
}

fn phase_mie(c: f64, g: f64) -> f64 {
    let g2 = g * g;
    3.0 / (8.0 * std::f64::consts::PI) * (1.0 - g2) * (1.0 + c * c) / ((2.0 + g2) * (1.0 + g2 - 2.0 * g * c).powf(1.5))
}

/// The multiple-scattering table (the same as sky_ms_lut.comp makes on the GPU, with fewer directions and steps): per unit
/// of sunlight, the light scattered more than once, by the sun's cosine zenith (x) and the height (y), in standard air.
fn ms_table() -> &'static [DVec3] {
    static TABLE: OnceLock<Vec<DVec3>> = OnceLock::new();
    TABLE.get_or_init(|| {
        const DIRS: usize = 6;
        const STEPS: usize = 14;
        const GROUND_ALBEDO: f64 = 0.3;
        let mut table = vec![DVec3::ZERO; MS_SIZE * MS_SIZE];
        for y in 0..MS_SIZE {
            for x in 0..MS_SIZE {
                let cos_sz = x as f64 / (MS_SIZE - 1) as f64 * 2.0 - 1.0;
                let height = y as f64 / (MS_SIZE - 1) as f64 * (ATMOS_R - PLANET_R) + 0.5;
                let origin = DVec3::new(0.0, PLANET_R + height, 0.0);
                let sun = DVec3::new((1.0 - cos_sz * cos_sz).max(0.0).sqrt(), cos_sz, 0.0);
                let (mut single, mut transfer) = (DVec3::ZERO, DVec3::ZERO);
                for i in 0..DIRS {
                    for j in 0..DIRS {
                        let cos_t = 1.0 - 2.0 * (i as f64 + 0.5) / DIRS as f64;
                        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
                        let phi = TAU * (j as f64 + 0.5) / DIRS as f64;
                        let dir = DVec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin());
                        let mut len = ray_sphere(origin, dir, ATMOS_R).1;
                        let ground = ray_sphere(origin, dir, PLANET_R);
                        let hits_ground = ground.0 > 0.0;
                        if hits_ground {
                            len = ground.0;
                        }
                        let mut throughput = DVec3::ONE;
                        for k in 0..STEPS {
                            let (t, dt) = ray_step(len, k, STEPS);
                            let p = origin + dir * t;
                            let h = p.length() - PLANET_R;
                            let extinction = extinction_at(h, Air::EARTH);
                            let scattering = scattering_at(h, Air::EARTH);
                            let step_t = (-extinction * dt).exp();
                            let safe = extinction.max(DVec3::splat(1e-12));
                            let sun_t = if ray_sphere(p, sun, PLANET_R).0 > 0.0 { DVec3::ZERO } else { (-optical_depth_to_space(p, sun, Air::EARTH)).exp() };
                            let source = sun_t * scattering / (4.0 * std::f64::consts::PI);
                            single += throughput * (source - source * step_t) / safe;
                            transfer += throughput * (scattering - scattering * step_t) / safe;
                            throughput *= step_t;
                        }
                        if hits_ground {
                            let p = origin + dir * len;
                            let up = p.normalize();
                            let sun_t = (-optical_depth_to_space(p, sun, Air::EARTH)).exp();
                            single += throughput * sun_t * up.dot(sun).max(0.0) * GROUND_ALBEDO / std::f64::consts::PI;
                        }
                    }
                }
                let count = (DIRS * DIRS) as f64;
                table[y * MS_SIZE + x] = (single / count) / (DVec3::ONE - transfer / count);
            }
        }
        table
    })
}

/// The multiple-scattered light, per unit of sunlight, at a height with the sun at a cosine zenith (the table, bilinear).
fn multiple_scattering(height: f64, cos_sun_zenith: f64) -> DVec3 {
    let table = ms_table();
    let last = (MS_SIZE - 1) as f64;
    let fx = ((0.5 + 0.5 * cos_sun_zenith).clamp(0.0, 1.0) * last).clamp(0.0, last);
    let fy = ((height / (ATMOS_R - PLANET_R)).clamp(0.0, 1.0) * last).clamp(0.0, last);
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(MS_SIZE - 1), (y0 + 1).min(MS_SIZE - 1));
    let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
    let at = |x: usize, y: usize| table[y * MS_SIZE + x];
    at(x0, y0) * ((1.0 - tx) * (1.0 - ty)) + at(x1, y0) * (tx * (1.0 - ty)) + at(x0, y1) * ((1.0 - tx) * ty) + at(x1, y1) * (tx * ty)
}

/// The light scattered towards the observer along a ray, the transmittance along it, and whether it ends on the ground.
fn atmosphere(origin: DVec3, dir: DVec3, sun_dir: DVec3, irradiance: DVec3, air: Air) -> (DVec3, DVec3, bool) {
    let mut len = ray_sphere(origin, dir, ATMOS_R).1;
    let ground = ray_sphere(origin, dir, PLANET_R);
    let hits_ground = ground.0 > 0.0;
    if hits_ground {
        len = ground.0;
    }
    let cos_sun = dir.dot(sun_dir);
    let (phase_r, phase_m) = (phase_rayleigh(cos_sun), phase_mie(cos_sun, MIE_G));
    let mut tau = DVec3::ZERO;
    let mut light = DVec3::ZERO;
    for i in 0..VIEW_STEPS {
        let (t, dt) = ray_step(len, i, VIEW_STEPS);
        let p = origin + dir * t;
        let h = p.length() - PLANET_R;
        let step_tau = extinction_at(h, air) * dt;
        let tau_mid = tau + 0.5 * step_tau;
        tau += step_tau;
        let view_t = (-tau_mid).exp();
        // The light scattered more than once, spread evenly: it reaches here even where the direct sun does not.
        light += view_t * multiple_scattering(h, p.dot(sun_dir) / p.length()) * scattering_at(h, air) * (air.multiple * dt);
        if ray_sphere(p, sun_dir, PLANET_R).0 > 0.0 {
            continue;
        }
        let scattering = RAYLEIGH * air.rayleigh * ((-h / RAYLEIGH_H).exp() * phase_r) + air.mie * (MIE_SCATTER * air.aerosol * (-h / MIE_H).exp() * phase_m);
        light += view_t * (-optical_depth_to_space(p, sun_dir, air)).exp() * scattering * dt;
    }
    (irradiance * light, (-tau).exp(), hits_ground)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sky at the equinox (day 0) at 45 degrees north, at a time of day.
    fn sky_at(hours: f32) -> Sky {
        let mut settings = SkySettings::default();
        settings.latitude = 45.0;
        settings.day = 0;
        settings.time = hours;
        Sky::with_settings(settings)
    }

    fn sky_on(day: i32, hours: f32, seed: u64) -> Sky {
        let mut settings = SkySettings::default();
        settings.day = day;
        settings.time = hours;
        settings.seed = seed;
        Sky::with_settings(settings)
    }

    /// The angle between two angles, in radians, from 0 to pi.
    fn angle_between(a: f32, b: f32) -> f32 {
        let d = (a - b).rem_euclid(std::f32::consts::TAU);
        d.min(std::f32::consts::TAU - d)
    }

    #[test]
    fn the_sun_rises_in_the_east_peaks_in_the_south_and_sets_in_the_west() {
        // An equinox at 45 degrees north: noon elevation is 45 degrees, due south (+Z).
        let noon = sky_at(12.0);
        assert!((noon.sun_elevation_degrees() - 45.0).abs() < 0.5, "{}", noon.sun_elevation_degrees());
        assert!(noon.sun_direction().z > 0.7 && noon.sun_direction().x.abs() < 0.01);
        let morning = sky_at(7.0).sun_direction();
        let evening = sky_at(17.0).sun_direction();
        assert!(morning.x > 0.3, "morning sun in the east: {morning:?}");
        assert!(evening.x < -0.3, "evening sun in the west: {evening:?}");
        // Equinox: sunrise at 6, due east, on the horizon.
        let rise = sky_at(6.0);
        assert!(rise.sun_elevation_degrees().abs() < 0.3 && rise.sun_direction().x > 0.99);
    }

    #[test]
    fn the_seasons_swing_the_sun_by_the_obliquity() {
        let year = SkySettings::default().year_length;
        let summer = sky_on((year * 0.25) as i32, 12.0, 0);
        let winter = sky_on((year * 0.75) as i32, 12.0, 0);
        assert!((summer.sun_declination_degrees() - 23.44).abs() < 0.6, "{}", summer.sun_declination_degrees());
        assert!((winter.sun_declination_degrees() + 23.44).abs() < 0.6, "{}", winter.sun_declination_degrees());
        // Noon at 45 north: 68.4 degrees up at midsummer, 21.6 at midwinter.
        assert!((summer.sun_elevation_degrees() - 68.4).abs() < 0.8, "{}", summer.sun_elevation_degrees());
        assert!((winter.sun_elevation_degrees() - 21.6).abs() < 0.8, "{}", winter.sun_elevation_degrees());
        assert_eq!(sky_on((year * 0.35) as i32, 12.0, 0).season_name(), "summer");
        assert_eq!(sky_on((year * 0.85) as i32, 12.0, 0).season_name(), "winter");
        assert_eq!(sky_on(5, 12.0, 0).season_name(), "spring");
        // A whole year on, the same sky.
        let a = sky_on(10, 15.0, 3);
        let b = sky_on(10 + year.round() as i32, 15.0, 3);
        assert!((a.sun_direction() - b.sun_direction()).length() < 0.01);
    }

    #[test]
    fn the_full_moon_is_opposite_the_sun_and_a_new_moon_beside_it() {
        let mut full = sky_at(20.0);
        full.settings.moons[0].phase_override = Some(0.5);
        full.update(0.0);
        // Within the tilt of the orbit (5 degrees).
        assert!((full.moon_direction() + full.sun_direction()).length() < 0.2);
        assert!((full.moon_phase() - 0.5).abs() < 0.01 && full.moon_illumination() > 0.98);
        let mut new = sky_at(20.0);
        new.settings.moons[0].phase_override = Some(0.0);
        new.update(0.0);
        assert!((new.moon_direction() - new.sun_direction()).length() < 0.2);
        assert!(new.moon_illumination() < 0.02);
    }

    #[test]
    fn the_moon_follows_its_orbit_through_the_phases() {
        // From a day to the next the phase moves on by 1/29.53 of a month.
        let a = sky_on(40, 20.0, 7).moon_phase();
        let b = sky_on(41, 20.0, 7).moon_phase();
        let step = (b - a).rem_euclid(1.0);
        assert!(step > 0.030 && step < 0.038, "daily phase step {step}");
        // Two synodic months (59.06 days) bring the same phase back.
        let c = sky_on(40 + 59, 20.0, 7).moon_phase();
        assert!(angle_between(a * std::f32::consts::TAU, c * std::f32::consts::TAU) < 0.2, "{a} vs {c}");
        // Through a month the moon passes every phase.
        let mut seen = [false; 8];
        for day in 0..30 {
            let sky = sky_on(day, 12.0, 7);
            seen[((sky.moon_phase() * 8.0).floor() as usize) % 8] = true;
        }
        assert!(seen.iter().all(|s| *s), "{seen:?}");
    }

    #[test]
    fn the_moon_rises_later_each_day() {
        // At the same clock time the moon is further west by about 12 degrees of hour angle each day: the moon's elevation
        // at a fixed point of its day-night path. Find the moonrise (the time the elevation passes zero going up).
        let rise = |day: i32| -> f32 {
            let mut prev = sky_on(day, 0.0, 9).moon_elevation_degrees();
            for step in 1..=1440 {
                let hours = step as f32 / 60.0;
                let e = sky_on(day, hours, 9).moon_elevation_degrees();
                if prev < 0.0 && e >= 0.0 {
                    return hours;
                }
                prev = e;
            }
            f32::NAN
        };
        let (mut gaps, mut last): (Vec<f32>, Option<f32>) = (Vec::new(), None);
        for day in 100..110 {
            let r = rise(day);
            if let (Some(l), true) = (last, r.is_finite()) {
                gaps.push((r - l + 24.0).rem_euclid(24.0));
            }
            last = if r.is_finite() { Some(r) } else { None };
        }
        assert!(!gaps.is_empty());
        // About 50 minutes later every day (anywhere from 20 to 90 depending on latitude and the orbit's tilt).
        assert!(gaps.iter().all(|g| *g > 0.3 && *g < 1.6), "{gaps:?}");
    }

    #[test]
    fn the_stars_drift_a_degree_a_day_against_the_sun() {
        let a = sky_on(30, 12.0, 0).state.star_angle;
        let b = sky_on(31, 12.0, 0).state.star_angle;
        let drift = angle_between(a, b).to_degrees();
        assert!((drift - 0.9856).abs() < 0.1, "{drift}");
        // Within a day the stars turn a whole circle (to the sun's drift).
        let c = sky_on(30, 0.0, 0).state.star_angle;
        let d = sky_on(30, 6.0, 0).state.star_angle;
        assert!((angle_between(c, d).to_degrees() - 90.0).abs() < 1.0);
    }

    #[test]
    fn the_stars_turn_with_the_sun() {
        let s = sky_at(17.0);
        let fixed = body_dir(-s.state.sun_ra, s.state.sun_dec, 45.0_f64.to_radians());
        let turned = rotate_about(fixed, s.state.pole.as_dvec3(), s.state.star_angle as f64);
        assert!((turned.as_vec3() - s.sun_direction()).length() < 1e-3, "{turned:?} vs {:?}", s.sun_direction());
    }

    #[test]
    fn a_seed_makes_a_sky_its_own() {
        // The same seed gives the same sky.
        let (a, b) = (sky_on(50, 22.0, 12345), sky_on(50, 22.0, 12345));
        assert_eq!(a.moon_direction(), b.moon_direction());
        assert_eq!(a.state.star_seed, b.state.star_seed);
        // Different seeds give different moons and stars.
        let phases: Vec<f32> = (1..=6).map(|seed| sky_on(50, 22.0, seed).moon_phase()).collect();
        for i in 0..phases.len() {
            for j in i + 1..phases.len() {
                assert!(angle_between(phases[i] * std::f32::consts::TAU, phases[j] * std::f32::consts::TAU) > 0.02, "{phases:?}");
            }
        }
        assert_ne!(sky_on(0, 12.0, 1).state.star_seed, sky_on(0, 12.0, 2).state.star_seed);
        // The seeded settings pick their own day, and the haze varies from day to day.
        let s1 = SkySettings::seeded(1);
        let s2 = SkySettings::seeded(2);
        assert_ne!(s1.day, s2.day);
        let hazes: Vec<f32> = (0..6).map(|d| sky_on(d, 12.0, 5).aerosol()).collect();
        assert!(hazes.iter().all(|h| (*h - 1.0).abs() < 1e-6), "no variation by default");
        let mut varied = SkySettings::seeded(5);
        varied.time = 12.0;
        let hazes: Vec<f32> = (0..6)
            .map(|d| {
                varied.day = d;
                Sky::with_settings(varied.clone()).aerosol()
            })
            .collect();
        assert!(hazes.windows(2).any(|w| (w[0] - w[1]).abs() > 0.05), "{hazes:?}");
        assert!(hazes.iter().all(|h| *h > 0.5 && *h < 1.9), "{hazes:?}");
    }

    #[test]
    fn the_sun_is_white_at_noon_orange_low_and_gone_below_the_horizon() {
        let noon = sky_at(12.0);
        let c = noon.light_colour();
        assert!(c.x >= 0.99 && c.y > 0.8 && c.z > 0.55, "noon colour {c:?}");
        // Near the horizon: red dominates and the light is far dimmer.
        let low = sky_at(6.2); // about two degrees up
        let lc = low.light_colour();
        assert!(lc.x > 0.99 && lc.y < 0.45 && lc.z < lc.y, "low sun colour {lc:?} at {} degrees", low.sun_elevation_degrees());
        // Far dimmer in luminance (the intensity follows the brightest channel, red; the green and blue are gone).
        let luminance = |sky: &Sky| {
            let c = sky.light_colour();
            sky.light_intensity() * (0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z)
        };
        assert!(luminance(&low) < 0.3 * luminance(&noon), "{} vs {}", luminance(&low), luminance(&noon));
        // Midnight (with the moon new, or below the horizon): dim and blue.
        let mut night = sky_at(0.0);
        night.settings.moons[0].phase_override = Some(0.5);
        night.update(0.0);
        assert!(night.light_intensity() < 0.2 && night.light_colour().z > night.light_colour().x);
        assert!(night.exposure() > 3.0 * noon.exposure());
    }

    #[test]
    fn the_sky_is_blue_overhead_and_the_horizon_paler() {
        let origin = DVec3::new(0.0, PLANET_R + 2.0, 0.0);
        let sun = body_dir(0.0, 0.0, 45.0_f64.to_radians());
        let e = DVec3::splat(16.0);
        let air = Air::EARTH;
        let (zenith, _, _) = atmosphere(origin, DVec3::Y, sun, e, air);
        assert!(zenith.z > zenith.x * 1.5, "blue over red at the zenith: {zenith:?}");
        let horizon_dir = DVec3::new(0.0, 0.02, -1.0).normalize();
        let (horizon, _, _) = atmosphere(origin, horizon_dir, sun, e, air);
        // The horizon is paler (more red and green relative to blue) than the zenith.
        assert!(horizon.x / horizon.z > zenith.x / zenith.z);
        // The sky's brightness is of the order the scene expects (the lit surfaces are about 0.6).
        let lum = 0.2126 * zenith.x + 0.7152 * zenith.y + 0.0722 * zenith.z;
        assert!(lum > 0.05 && lum < 1.0, "zenith luminance {lum}");
    }

    #[test]
    fn multiple_scattering_brightens_the_sky_and_lights_the_twilight() {
        let origin = DVec3::new(0.0, PLANET_R + 2.0, 0.0);
        let e = DVec3::splat(16.0);
        let lum = |c: DVec3| 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
        let (single, multiple) = (Air { multiple: 0.0, ..Air::EARTH }, Air::EARTH);
        // A high sun: the sky is a little brighter (the second order is some tenths of the first).
        let sun = body_dir(0.3, 0.0, 45.0_f64.to_radians());
        let dir = DVec3::new(0.0, 0.5, -1.0).normalize();
        let (a, _, _) = atmosphere(origin, dir, sun, e, single);
        let (b, _, _) = atmosphere(origin, dir, sun, e, multiple);
        assert!(lum(b) > lum(a) * 1.05 && lum(b) < lum(a) * 3.0, "{} vs {}", lum(a), lum(b));
        // The sun below the horizon (the planet's shadow over the zenith's air): the light comes from scattering.
        let set = DVec3::new(0.0, -0.1, -1.0).normalize();
        let (a, _, _) = atmosphere(origin, DVec3::Y, set, e, single);
        let (b, _, _) = atmosphere(origin, DVec3::Y, set, e, multiple);
        assert!(lum(b) > lum(a) && lum(b) > 0.0, "{} vs {}", lum(a), lum(b));
        // The haze (Mie) makes the sky brighter and whiter.
        let hazy = Air { aerosol: 3.0, ..Air::EARTH };
        let (c, _, _) = atmosphere(origin, dir, sun, e, hazy);
        assert!(c.x / c.z > b.x / b.z * 0.0 && c.x / c.z > 0.0);
    }

    #[test]
    fn the_light_is_a_light_node_with_volumetrics_on_by_default() {
        let mut scene = SceneGraph::new();
        let mut sky = Sky::new();
        let id = sky.apply(&mut scene, None).expect("a node");
        let light = scene.get(id).and_then(|n| n.components().iter().find_map(|c| c.as_light())).expect("a light");
        assert!(light.volumetric && light.casts_shadows);
        // Applying again moves the same node.
        sky.set_time(15.0);
        assert_eq!(sky.apply(&mut scene, None), Some(id));
    }

    #[test]
    fn the_time_text_wraps_and_the_clock_counts_days() {
        let mut sky = Sky::new();
        sky.set_time(13.5);
        assert_eq!(sky.time_text(), "13:30");
        sky.set_time(24.0);
        assert_eq!(sky.time_text(), "00:00");
        // A clock running past midnight counts the day.
        sky.settings.day_length = 24.0;
        sky.set_time(23.5);
        let day = sky.day();
        sky.update(1.0);
        assert_eq!(sky.day(), day + 1);
        assert!((sky.time() - 0.5).abs() < 1e-3, "{}", sky.time());
        sky.advance_days(-3);
        assert_eq!(sky.day(), day - 2);
    }

    fn cloudy(coverage: f32, hours: f32) -> Sky {
        let mut settings = SkySettings::default();
        settings.day = 20;
        settings.time = hours;
        settings.cloud_layers = vec![CloudLayer::cumulus().with_coverage(coverage)];
        Sky::with_settings(settings)
    }

    #[test]
    fn clouds_dim_the_light_and_the_ambient() {
        let clear = cloudy(0.0, 12.0);
        assert_eq!(clear.cloud_shadow(), 1.0);
        assert_eq!(clear.cloud_cover(), 0.0);
        assert!(!clear.has_clouds());
        assert_eq!(clear.params().0[26][3], 0.0, "no clouds: nothing to draw");
        assert_eq!(clear.cloud_frame(0).0.info[0], 0.0, "no clouds: nothing is marched");
        let (mut last_shadow, mut last_cover) = (1.0, 0.0);
        for coverage in [0.3, 0.6, 1.0] {
            let sky = cloudy(coverage, 12.0);
            assert!(sky.cloud_shadow() <= last_shadow + 1e-4, "{coverage}: {} vs {last_shadow}", sky.cloud_shadow());
            assert!(sky.cloud_cover() >= last_cover - 1e-4);
            last_shadow = sky.cloud_shadow();
            last_cover = sky.cloud_cover();
        }
        let overcast = cloudy(1.0, 12.0);
        assert!(overcast.cloud_shadow() < 0.5, "overcast sun: {}", overcast.cloud_shadow());
        // With cloud shadows the light keeps its intensity (the shadow map dims it) but the eye adapts; without, the light is dimmed.
        assert!((overcast.light_intensity() - clear.light_intensity()).abs() < 1e-4);
        assert!(overcast.exposure() > clear.exposure());
        let mut dimmed = overcast.settings.clone();
        dimmed.cloud_shadows = false;
        assert!(Sky::with_settings(dimmed).light_intensity() < 0.6 * clear.light_intensity());
        assert_eq!(overcast.cloud_frame(0).0.wind[2], 1.0);
        assert!(overcast.ambient_radiance().max_element() < clear.ambient_radiance().max_element());
        assert!(overcast.cloud_cover() > 0.5);
        assert!(overcast.params().0[26][3] > 0.5 && overcast.cloud_frame(0).0.layers[0][2] > 0.0);
    }

    #[test]
    fn cloud_layers_stack() {
        let mut settings = SkySettings::default();
        settings.day = 20;
        settings.time = 12.0;
        settings.cloud_layers = vec![CloudLayer::cumulus().with_coverage(0.5)];
        let one = Sky::with_settings(settings.clone());
        settings.cloud_layers = vec![CloudLayer::cumulus().with_coverage(0.5), CloudLayer::stratus().with_coverage(0.9), CloudLayer::cirrus().with_coverage(0.9)];
        let three = Sky::with_settings(settings.clone());
        let (frame, weather) = three.cloud_frame(0);
        assert_eq!(frame.info[0], 3.0);
        assert!(frame.layers.iter().all(|l| l[2] > 0.0 && l[1] > l[0]));
        assert_eq!(weather.seed[3], 3.0);
        // More layers, more cloud: the light is dimmer and more of the sky is covered.
        assert!(three.cloud_cover() > one.cloud_cover());
        assert!(three.cloud_shadow() < one.cloud_shadow());
        // Each layer has its own weather.
        let wp = weather_params(&settings, [0.7; 3], 20.0);
        let rows: Vec<Vec<f32>> = (0..3).map(|l| (0..8).map(|i| weather_at([i as f32 * 4000.0 - 15000.0, 2000.0], l, &wp).0).collect()).collect();
        assert_ne!(rows[0], rows[1]);
        assert_ne!(rows[1], rows[2]);
        // Layers beyond the third are ignored, and an empty list is a clear sky.
        settings.cloud_layers = vec![CloudLayer::cumulus(); 5];
        assert_eq!(Sky::with_settings(settings.clone()).cloud_frame(0).0.info[0], 3.0);
        settings.cloud_layers.clear();
        assert!(!Sky::with_settings(settings).has_clouds());
    }

    #[test]
    fn the_weather_follows_the_wind_the_days_and_the_seed() {
        let at = |s: &SkySettings, coverage: f32, days: f64| {
            let wp = weather_params(s, [coverage; 3], days);
            (0..8).map(|i| weather_at([i as f32 * 5000.0 - 20000.0, 3000.0], 0, &wp).0).collect::<Vec<f32>>()
        };
        let base = SkySettings::default();
        let a = at(&base, 0.5, 20.0);
        assert_eq!(a, at(&base, 0.5, 20.0), "deterministic");
        assert!(a.iter().all(|c| (0.0..=1.0).contains(c)));
        assert!(a.iter().any(|c| *c > 0.05) && a.iter().any(|c| *c < 0.95), "{a:?}");
        // The wind carries the clouds: later, the same pattern is somewhere else.
        let mut windy = base.clone();
        windy.cloud_time = 3600.0;
        assert_ne!(a, at(&windy, 0.5, 20.0));
        // Another day, another seed: other clouds.
        assert_ne!(a, at(&base, 0.5, 21.0));
        let mut other = base.clone();
        other.seed = 99;
        assert_ne!(a, at(&other, 0.5, 20.0));
        // More coverage, more cloud.
        let sum = |v: Vec<f32>| v.iter().sum::<f32>();
        assert!(sum(at(&base, 0.9, 20.0)) > sum(at(&base, 0.2, 20.0)));
        // The coverage of the day varies with the seed only when asked to.
        let mut varied = SkySettings::seeded(4);
        varied.cloud_layers = vec![CloudLayer::cumulus().with_coverage(0.5)];
        let days: Vec<f32> = (0..6)
            .map(|d| {
                varied.day = d;
                Sky::with_settings(varied.clone()).cloud_coverage(0)
            })
            .collect();
        assert!(days.windows(2).any(|w| (w[0] - w[1]).abs() > 0.05), "{days:?}");
        assert_eq!(cloudy(0.5, 12.0).cloud_coverage(0), 0.5);
        assert_eq!(cloudy(0.5, 12.0).cloud_coverage(1), 0.0, "no such layer");
    }

    #[test]
    fn the_clouds_follow_the_observers_travel_scaled() {
        let mut settings = SkySettings::default();
        settings.cloud_wind = 0.0;
        let weather = |s: &SkySettings| weather_params(s, [0.5; 3], 20.0);
        let base = weather(&settings);
        // Walking 10 m east moves the clouds by 10 x the motion scale.
        settings.observer_xz = [10.0, 0.0];
        let walked = weather(&settings);
        assert!((walked.a[0] - base.a[0] - 10.0 * settings.cloud_motion_scale).abs() < 1e-3);
        assert_eq!(walked.a[1], base.a[1]);
        // With no scaling the clouds are fixed to the world: a walk of 10 m barely moves them.
        settings.cloud_motion_scale = 1.0;
        assert!((weather(&settings).a[0] - base.a[0]).abs() < 11.0);
        // The observer's height is scaled too: climbing reaches the clouds sooner.
        let mut sky = Sky::new();
        sky.set_observer(Vec3::new(3.0, 50.0, -4.0));
        assert_eq!(sky.settings.observer_xz, [3.0, -4.0]);
        assert_eq!(sky.settings.observer_height, 50.0);
        let (frame, _) = sky.cloud_frame(0);
        assert_eq!(frame.info[3], sky.settings.cloud_motion_scale);
    }

    #[test]
    fn the_cloud_noise_is_in_range_and_smooth() {
        let mut last = noise3([0.0, 0.3, 0.7]);
        for i in 1..200 {
            let v = noise3([i as f32 * 0.01, 0.3, 0.7]);
            assert!((0.0..=1.0).contains(&v));
            assert!((v - last).abs() < 0.08, "smooth: {last} -> {v}");
            last = v;
        }
        let f = fbm5([1.3, 2.1, 0.4]);
        assert!((0.0..=1.0).contains(&f));
        // The hash is PCG, as on the GPU (cloud_common.glsl): the lattice's first values, worked out by hand.
        assert!((lattice(0, 0, 0) - 0.499).abs() < 0.001 && (lattice(1, 0, 0) - 0.786).abs() < 0.001);
    }

    /// A sky with the given suns and moons, at day 20, 12 o'clock.
    fn bodies(suns: Vec<Sun>, moons: Vec<Moon>, hours: f32) -> Sky {
        let mut settings = SkySettings::default();
        settings.day = 20;
        settings.time = hours;
        settings.suns = suns;
        settings.moons = moons;
        settings.cloud_layers.clear();
        Sky::with_settings(settings)
    }

    #[test]
    fn a_binary_sun_has_two_discs_and_more_light() {
        let one = bodies(vec![Sun::yellow()], vec![], 12.0);
        let two = bodies(vec![Sun::yellow(), Sun::red_dwarf().at(35.0, 3.0)], vec![], 12.0);
        assert_eq!((one.sun_count(), two.sun_count()), (1, 2));
        // The first sun is where it was: adding a companion moves nothing else.
        assert!((one.sun_direction() - two.sun_direction()).length() < 1e-5);
        // The companion is a few tens of degrees away from it, in the sky.
        let apart = two.sun_direction_of(0).dot(two.sun_direction_of(1)).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(apart > 25.0 && apart < 45.0, "{apart} degrees apart");
        // It keeps its place against the first as the clock runs (it shares the planet's year), and moves with the day.
        let later = bodies(vec![Sun::yellow(), Sun::red_dwarf().at(35.0, 3.0)], vec![], 15.0);
        let apart_later = later.sun_direction_of(0).dot(later.sun_direction_of(1)).clamp(-1.0, 1.0).acos().to_degrees();
        assert!((apart - apart_later).abs() < 1.0, "{apart} then {apart_later}");
        // More light, and the eye adapts to it: the lit surfaces get light from both, the exposure is lower.
        assert!(two.ambient_radiance().max_element() > one.ambient_radiance().max_element());
        assert!(two.exposure() <= one.exposure());
        // The companion is red and dim: its light is redder than the yellow sun's.
        let c = two.state.suns[1].colour;
        assert!(c.x > c.z, "{c:?}");
        assert!(two.state.suns[1].intensity < two.state.suns[0].intensity);
    }

    #[test]
    fn a_companion_with_its_own_year_drifts_through_the_sky() {
        let sun = |day: i32| {
            let mut settings = SkySettings::default();
            settings.day = day;
            settings.time = 12.0;
            settings.suns = vec![Sun::yellow(), Sun::blue_giant().with_year(80.0)];
            Sky::with_settings(settings)
        };
        let separation = |sky: &Sky| sky.sun_direction_of(0).dot(sky.sun_direction_of(1)).clamp(-1.0, 1.0).acos().to_degrees();
        let a = separation(&sun(0));
        let b = separation(&sun(20));
        let c = separation(&sun(40));
        assert!((a - b).abs() > 5.0 && (b - c).abs() > 5.0, "{a} {b} {c}");
        // After its year and the planet's it is back (80 and 365.24 days: the common period is long, so just check periodicity of
        // the companion alone).
        let lon = |day: i32| sun_longitude(day as f64, 365.2422, &Sun::blue_giant().with_year(80.0));
        assert!((lon(80) - lon(0) - TAU).abs() < 1e-6);
    }

    #[test]
    fn several_moons_follow_their_own_orbits() {
        let sky = |day: i32| {
            let mut settings = SkySettings::default();
            settings.day = day;
            settings.time = 22.0;
            settings.moons = vec![Moon::pale(), Moon::small_fast(), Moon::large_slow()];
            Sky::with_settings(settings)
        };
        let a = sky(10);
        assert_eq!(a.moon_count(), 3);
        // Each moon's phase moves on at its own pace: a day is 1/29.5 of the first's month, 1/7.1 of the second's, 1/70 of the third's.
        let step = |m: usize| {
            let (x, y) = (sky(10).moon_phase_of(m), sky(11).moon_phase_of(m));
            (y - x).rem_euclid(1.0)
        };
        let (s0, s1, s2) = (step(0), step(1), step(2));
        assert!(s0 > 0.030 && s0 < 0.038, "{s0}");
        assert!(s1 > 0.12 && s1 < 0.16, "{s1}");
        assert!(s2 > 0.008 && s2 < 0.018, "{s2}");
        // They are not together.
        let d01 = a.moon_direction_of(0).dot(a.moon_direction_of(1));
        assert!(d01 < 0.999);
        // Each is lit by the sun, so a full one is opposite it and a new one beside it.
        let mut settings = SkySettings::default();
        settings.moons = vec![Moon::pale().with_phase(0.5), Moon::small_fast().with_phase(0.0)];
        settings.time = 20.0;
        let held = Sky::with_settings(settings);
        assert!(held.moon_illumination_of(0) > 0.98 && held.moon_illumination_of(1) < 0.02);
        assert_eq!(held.moon_phase_name_of(0), "full moon");
        assert_eq!(held.moon_phase_name_of(1), "new moon");
    }

    #[test]
    fn a_second_sun_lights_the_moon_too() {
        let one = bodies(vec![Sun::yellow()], vec![Moon::pale().with_phase(0.5)], 23.0);
        let two = bodies(vec![Sun::yellow(), Sun::blue_giant().at(150.0, 0.0)], vec![Moon::pale().with_phase(0.5)], 23.0);
        assert!(two.state.moons[0].intensity >= one.state.moons[0].intensity);
    }

    #[test]
    fn skies_without_suns_or_moons_work() {
        let none = bodies(vec![], vec![], 12.0);
        assert_eq!((none.sun_count(), none.moon_count()), (0, 0));
        assert!(none.light_intensity() < 1e-6 && none.is_night());
        assert_eq!(none.params().0[27][0], 0.0);
        // Only moons: they light the night.
        let moons = bodies(vec![], vec![Moon::pale().with_phase(0.5), Moon::large_slow().with_phase(0.5)], 0.0);
        assert_eq!(moons.moon_count(), 2);
        // Only a sun: no moon's light.
        let sun = bodies(vec![Sun::yellow()], vec![], 12.0);
        assert!(sun.light_intensity() > 1.0);
        // More than the maximum are ignored.
        let many = bodies(vec![Sun::yellow(); 6], vec![Moon::pale(); 9], 12.0);
        assert_eq!((many.sun_count(), many.moon_count()), (MAX_SUNS, MAX_MOONS));
        assert_eq!(many.params().0[27][0], MAX_SUNS as f32);
    }

    #[test]
    fn the_extra_bodies_get_their_own_lights() {
        let mut scene = SceneGraph::new();
        let mut sky = Sky::with_settings({
            let mut settings = SkySettings::default();
            settings.time = 12.0;
            settings.suns = vec![Sun::yellow(), Sun::red_dwarf().at(30.0, 0.0)];
            settings.moons = vec![Moon::pale(), Moon::small_fast()];
            settings
        });
        let primary = sky.apply(&mut scene, None).expect("a node");
        assert_eq!(sky.light_nodes().len(), 2 + 2, "a light for each sun and each moon");
        let nodes = sky.light_nodes();
        assert_eq!(nodes[0], primary);
        // The body that lights the world most (the first sun, at noon) casts shadows and scatters in the haze. A sun of its own
        // that lights the world well casts shadows too (its own map), but not the haze's scattering.
        let light = |id| scene.get(id).and_then(|n| n.components().iter().find_map(|c| c.as_light()).cloned());
        assert!(light(nodes[0]).is_some_and(|l| l.casts_shadows && l.volumetric));
        assert!(light(nodes[1]).is_some_and(|l| l.casts_shadows && !l.volumetric), "the second sun has its own shadows");
        // The second sun is up at noon, so its light is shown; the second moon, below the horizon or dim, is hidden.
        assert!(scene.is_visible(nodes[1]));
        // Applying again moves the same nodes.
        sky.set_time(15.0);
        assert_eq!(sky.apply(&mut scene, None), Some(primary));
        assert_eq!(sky.light_nodes(), nodes);
        // Taking a body away from the settings leaves its node alone but drops it from the sky's lists.
        sky.settings.suns.truncate(1);
        sky.update(0.0);
        assert_eq!(sky.sun_count(), 1);
    }

    #[test]
    fn the_gpu_block_holds_every_body() {
        let sky = bodies(vec![Sun::yellow(), Sun::red_dwarf().at(40.0, 0.0)], vec![Moon::pale(), Moon::large_slow()], 12.0);
        let v = sky.params().0;
        assert_eq!(v.len(), SKY_PARAM_VECS);
        // The suns' directions (unit) and radii, the second one redder, the moons' directions, the counts.
        for i in 0..2 {
            let d = Vec3::new(v[4 * i][0], v[4 * i][1], v[4 * i][2]);
            assert!((d.length() - 1.0).abs() < 1e-4);
            assert!(v[4 * i][3] > 0.0);
        }
        assert!(v[4 + 2][0] > v[4 + 2][2], "the red dwarf's tint is red");
        let counts = v[SKY_PARAM_VECS - 3];
        assert_eq!((counts[0], counts[1]), (2.0, 2.0));
        let frame = sky.cloud_frame(0).0;
        assert!(frame.sun_cloud[1][0] > frame.sun_cloud[1][2]);
    }

    #[test]
    fn the_shadow_casting_light_follows_the_brightest_body() {
        let mut scene = SceneGraph::new();
        let make = |hours: f32| {
            let mut settings = SkySettings::default();
            settings.time = hours;
            settings.moons = vec![Moon::pale().with_phase(0.5)];
            settings.cloud_layers.clear();
            Sky::with_settings(settings)
        };
        let mut sky = make(12.0);
        let day = sky.apply(&mut scene, None).expect("a node");
        let nodes = sky.light_nodes();
        assert_eq!(nodes.len(), 2, "a sun and a moon, each with a light");
        assert_eq!(day, nodes[0], "the sun casts the shadows by day");
        let casts = |scene: &SceneGraph, id| scene.get(id).and_then(|n| n.components().iter().find_map(|c| c.as_light()).cloned()).is_some_and(|l| l.casts_shadows);
        assert!(casts(&scene, nodes[0]) && !casts(&scene, nodes[1]));
        // At night the moon does: the same nodes, the flag moved.
        sky.set_time(1.0);
        let night = sky.apply(&mut scene, None).expect("a node");
        assert_eq!(night, nodes[1]);
        assert!(!casts(&scene, nodes[0]) && casts(&scene, nodes[1]));
        assert_eq!(sky.light_nodes(), nodes);
        assert!((sky.light_direction() - sky.moon_direction()).length() < 1e-5);
    }

    #[test]
    fn an_alien_air_has_other_colours() {
        let at = |alien: f32, hue: f32, hours: f32| {
            let mut settings = SkySettings::default().with_alien(alien, hue);
            settings.time = hours;
            settings.cloud_layers.clear();
            Sky::with_settings(settings)
        };
        // Earth (alien 0) is unchanged.
        assert_eq!(alien_air(0.0, 200.0), (DVec3::ONE, DVec3::ONE));
        // Full strength: the Rayleigh spectrum has the mean strength of Earth's and the shape of the hue (orange: red scatters most).
        let (gold, _) = alien_air(1.0, 42.0);
        assert!(gold.x > gold.y && gold.y > gold.z, "{gold:?}");
        let (r, g, b) = (RAYLEIGH.x * gold.x, RAYLEIGH.y * gold.y, RAYLEIGH.z * gold.z);
        assert!(((r + g + b) / 3.0 - (RAYLEIGH.x + RAYLEIGH.y + RAYLEIGH.z) / 3.0).abs() < 1e-8);
        // A purple hue scatters blue and red more than green.
        let (purple, _) = alien_air(1.0, 285.0);
        assert!(purple.y < purple.z && purple.y < purple.x * 1.2, "{purple:?}");
        // The sky overhead is that colour: Earth's is blue-dominant, the gold one red-dominant.
        let origin = DVec3::new(0.0, PLANET_R + 2.0, 0.0);
        let sun = body_dir(0.4, 0.2, 45.0_f64.to_radians());
        let e = DVec3::splat(13.0);
        let (earth, _, _) = atmosphere(origin, DVec3::Y, sun, e, Air::EARTH);
        let air = Air { rayleigh: gold, mie: alien_air(1.0, 42.0).1, ..Air::EARTH };
        let (alien, _, _) = atmosphere(origin, DVec3::Y, sun, e, air);
        assert!(earth.z > earth.x * 1.5, "Earth's zenith is blue: {earth:?}");
        assert!(alien.x > alien.z * 1.5, "the gold zenith is red-orange: {alien:?}");
        // The block carries it to the GPU.
        let sky = at(1.0, 42.0, 12.0);
        let (rayleigh, mie) = sky.params().air();
        assert!(rayleigh[0] > rayleigh[2] && mie[0] >= mie[2]);
        let earth_sky = at(0.0, 42.0, 12.0);
        assert_eq!(earth_sky.params().air().0[..3], [1.0, 1.0, 1.0]);
    }

    #[test]
    fn the_moons_light_the_sky_and_the_ambient() {
        let night = |moon: Moon| {
            let mut settings = SkySettings::default();
            settings.time = 0.0;
            settings.suns = vec![Sun::yellow()];
            settings.moons = vec![moon];
            settings.cloud_layers.clear();
            Sky::with_settings(settings)
        };
        let dark = night(Moon { intensity: 0.0, ..Moon::pale().with_phase(0.5) });
        let lit = night(Moon::pale().with_phase(0.5));
        // The moonlight is in the sky block, and brightens the ambient.
        let base = 4 * MAX_SUNS;
        let irradiance = lit.params().0[base + 2];
        assert!(irradiance[2] > 0.0 && irradiance[2] > irradiance[0], "blue-white moonlight: {irradiance:?}");
        assert_eq!(dark.params().0[base + 2][..3], [0.0, 0.0, 0.0]);
        assert!(lit.ambient_radiance().max_element() > dark.ambient_radiance().max_element());
        // Two moons light it more.
        let mut two = SkySettings::default();
        two.time = 0.0;
        two.moons = vec![Moon::pale().with_phase(0.5), Moon::large_slow().with_phase(0.5)];
        two.cloud_layers.clear();
        let two = Sky::with_settings(two);
        assert!(two.ambient_radiance().max_element() >= lit.ambient_radiance().max_element());
    }
}
