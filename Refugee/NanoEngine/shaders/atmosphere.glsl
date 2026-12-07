// The sky: a single-scattering atmosphere (Rayleigh, Mie and ozone, with Hillaire's coefficients from "A Scalable and
// Production Ready Sky and Atmosphere Rendering Technique", 2020), ray marched from an observer on the ground, plus the
// sun and moon discs and a field of stars. Shared by sky_procedural.frag (the sky as seen) and sky_cube.comp (the
// environment that lights the scene), so the background and the lighting always match.
// Distances are in metres, the planet's centre is at the origin, the observer on its +y axis.

const float PI = 3.14159265359;
const float PLANET_R = 6360000.0;
const float ATMOS_R = 6460000.0;
const vec3 RAYLEIGH = vec3(5.802e-6, 13.558e-6, 33.1e-6);
const float RAYLEIGH_H = 8000.0;
const float MIE_SCATTER = 3.996e-6;
const float MIE_EXTINCTION = 4.44e-6;
const float MIE_H = 1200.0;
const float MIE_G = 0.8;
const vec3 OZONE = vec3(0.650e-6, 1.881e-6, 0.085e-6);
const int VIEW_STEPS = 24;
const int SUN_STEPS = 8;
const int MS_LUT_SIZE = 32;

// The multiple-scattering table (see sky_ms_lut.comp): per unit of sunlight, the light that has been scattered more than once,
// seen from a height with the sun at a cosine zenith. Shaders that sample it define MS_LUT_BINDING (its binding in set 0).
#ifdef MS_LUT_BINDING
layout(set = 0, binding = MS_LUT_BINDING) uniform sampler2D ms_lut;
#endif

// The air of the moment (set by sky_colour): how much aerosol (haze) there is, against the standard air; and how much of the
// multiple scattering to add (1: all of it).
float aerosol_scale = 1.0;
float ms_strength = 1.0;
// The air's colour (see SkySettings::alien): the Rayleigh scattering and the haze's scattering are tinted per colour; 1 is Earth's.
vec3 rayleigh_scale = vec3(1.0);
vec3 mie_tint = vec3(1.0);

// Everything that changes with the time (see render3d/sky.rs SkyParams): up to MAX_SUNS suns and MAX_MOONS moons, then the rest.
//   sun i, 4 vectors from 4i: [xyz towards it, w sin of its angular radius], [rgb the sunlight above the atmosphere (the atmosphere's
//     radiance scale, with its colour and brightness), a its disc's radiance], [rgb its colour, a its brightness against a
//     standard sun], [rgb the sunlight on the ground (colour x intensity, as the lit surfaces get it)]
//   moon j, 3 vectors from 4 * MAX_SUNS + 3j: [xyz towards it, w sin of its angular radius], [rgb its disc's radiance],
//     [rgb the moonlight above the atmosphere (the atmosphere's radiance scale, with its colour: a moon lights the sky too)]
//   then stars [xyz the celestial pole, w how far the stars have turned], misc [x the stars' brightness, z the night glow, w the
//   observer's height (m)], extra [x the stars' seed, y the aerosol scale (1: the standard air), z the multiple scattering's
//   strength, w 1 when there are clouds], counts [x suns, y moons, z the ground's albedo], then the air's colour: [rgb the Rayleigh
//   scattering's scale], [rgb the haze scattering's tint] (1: Earth's air; see SkySettings::alien).
const int MAX_SUNS = 3;
const int MAX_MOONS = 4;
struct SkyParams {
    vec4 v[30];
};
vec3 sun_dir_of(SkyParams p, int i) { return p.v[4 * i].xyz; }
float sun_radius_of(SkyParams p, int i) { return p.v[4 * i].w; }
vec3 sun_irradiance_of(SkyParams p, int i) { return p.v[4 * i + 1].rgb; }
float sun_disc_of(SkyParams p, int i) { return p.v[4 * i + 1].a; }
vec3 sun_tint_of(SkyParams p, int i) { return p.v[4 * i + 2].rgb; }
float sun_weight_of(SkyParams p, int i) { return p.v[4 * i + 2].a; }
vec3 sun_ground_of(SkyParams p, int i) { return p.v[4 * i + 3].rgb; }
vec3 moon_dir_of(SkyParams p, int j) { return p.v[4 * MAX_SUNS + 3 * j].xyz; }
float moon_radius_of(SkyParams p, int j) { return p.v[4 * MAX_SUNS + 3 * j].w; }
vec3 moon_light_of(SkyParams p, int j) { return p.v[4 * MAX_SUNS + 3 * j + 1].rgb; }
vec3 moon_irradiance_of(SkyParams p, int j) { return p.v[4 * MAX_SUNS + 3 * j + 2].rgb; }
vec4 sky_stars(SkyParams p) { return p.v[4 * MAX_SUNS + 3 * MAX_MOONS]; }
vec4 sky_misc(SkyParams p) { return p.v[4 * MAX_SUNS + 3 * MAX_MOONS + 1]; }
vec4 sky_extra(SkyParams p) { return p.v[4 * MAX_SUNS + 3 * MAX_MOONS + 2]; }
vec4 sky_counts(SkyParams p) { return p.v[4 * MAX_SUNS + 3 * MAX_MOONS + 3]; }
vec3 sky_rayleigh(SkyParams p) { return p.v[4 * MAX_SUNS + 3 * MAX_MOONS + 4].xyz; }
vec3 sky_mie(SkyParams p) { return p.v[4 * MAX_SUNS + 3 * MAX_MOONS + 5].xyz; }

// Sets the air of the moment from the sky block: the haze, the multiple scattering and the air's colour (every pass that marches
// the atmosphere calls this first).
void set_air(SkyParams p) {
    aerosol_scale = sky_extra(p).y;
    ms_strength = sky_extra(p).z;
    rayleigh_scale = sky_rayleigh(p);
    mie_tint = sky_mie(p);
}

// The distances along a ray (origin o, unit direction d) where it meets a sphere of radius r about the planet's centre:
// (-1, -1) when it misses.
vec2 ray_sphere(vec3 o, vec3 d, float r) {
    float b = dot(o, d);
    float c = dot(o, o) - r * r;
    float h = b * b - c;
    if (h < 0.0) {
        return vec2(-1.0);
    }
    h = sqrt(h);
    return vec2(-b - h, -b + h);
}

// The extinction coefficient (per metre) at a height above the ground: Rayleigh, Mie and the ozone layer.
vec3 extinction_at(float h) {
    float rho_r = exp(-h / RAYLEIGH_H);
    float rho_m = exp(-h / MIE_H);
    float rho_o = max(0.0, 1.0 - abs(h - 25000.0) / 15000.0);
    return RAYLEIGH * rayleigh_scale * rho_r + vec3(MIE_EXTINCTION * aerosol_scale) * rho_m + OZONE * rho_o;
}

// Step i of n along a ray of length len: its midpoint and its length. The steps grow with the distance (cubic), so the
// dense air near the observer gets the most, however long the ray.
void ray_step(float len, int i, int n, out float t, out float dt) {
    float u0 = float(i) / float(n);
    float u1 = float(i + 1) / float(n);
    float t0 = len * u0 * u0 * u0;
    float t1 = len * u1 * u1 * u1;
    t = 0.5 * (t0 + t1);
    dt = t1 - t0;
}

// The optical depth (per colour) from a point along a direction to the top of the atmosphere.
vec3 optical_depth_to_space(vec3 p, vec3 dir) {
    float len = ray_sphere(p, dir, ATMOS_R).y;
    vec3 tau = vec3(0.0);
    for (int i = 0; i < SUN_STEPS; i++) {
        float t;
        float dt;
        ray_step(len, i, SUN_STEPS, t, dt);
        tau += extinction_at(length(p + dir * t) - PLANET_R) * dt;
    }
    return tau;
}

float phase_rayleigh(float c) {
    return 3.0 / (16.0 * PI) * (1.0 + c * c);
}

// Cornette-Shanks: Henyey-Greenstein corrected so that it behaves for g near 1.
float phase_mie(float c, float g) {
    float g2 = g * g;
    return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + c * c) / ((2.0 + g2) * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}

// The light scattered more than once, per unit of sunlight, at a height with the sun at a cosine zenith.
vec3 multiple_scattering(float height, float cos_sun_zenith) {
#ifdef MS_LUT_BINDING
    vec2 uv = vec2(clamp(0.5 + 0.5 * cos_sun_zenith, 0.0, 1.0), clamp(height / (ATMOS_R - PLANET_R), 0.0, 1.0));
    uv = (uv * float(MS_LUT_SIZE - 1) + 0.5) / float(MS_LUT_SIZE);
    return textureLod(ms_lut, uv, 0.0).rgb;
#else
    return vec3(0.0);
#endif
}

// The light scattered towards the observer along a ray (`irradiance`: the sunlight above the atmosphere), the
// transmittance along it (to the ground it meets, or to space), and whether it ends on the ground.
vec3 atmosphere_limited(vec3 origin, vec3 dir, vec3 sun_dir, vec3 irradiance, float limit, out vec3 transmittance, out bool hits_ground) {
    float len = ray_sphere(origin, dir, ATMOS_R).y;
    vec2 ground = ray_sphere(origin, dir, PLANET_R);
    hits_ground = ground.x > 0.0;
    if (hits_ground) {
        len = ground.x;
    }
    // Only as far as `limit` (the air between the observer and a cloud, say).
    len = min(len, limit);
    float cos_sun = dot(dir, sun_dir);
    float phase_r = phase_rayleigh(cos_sun);
    float phase_m = phase_mie(cos_sun, MIE_G);
    vec3 tau = vec3(0.0);
    vec3 light = vec3(0.0);
    for (int i = 0; i < VIEW_STEPS; i++) {
        float t;
        float dt;
        ray_step(len, i, VIEW_STEPS, t, dt);
        vec3 p = origin + dir * t;
        float h = length(p) - PLANET_R;
        vec3 step_tau = extinction_at(h) * dt;
        // The transmittance to the step's middle.
        vec3 tau_mid = tau + 0.5 * step_tau;
        tau += step_tau;
        vec3 view_t = exp(-tau_mid);
        // The light scattered more than once is spread evenly (an isotropic source), and reaches here even where the
        // direct sun does not (the table knows the planet's shadow).
        vec3 scattering_coefficient = RAYLEIGH * rayleigh_scale * exp(-h / RAYLEIGH_H) + vec3(MIE_SCATTER * aerosol_scale) * mie_tint * exp(-h / MIE_H);
        light += view_t * multiple_scattering(h, dot(p, sun_dir) / length(p)) * scattering_coefficient * (ms_strength * dt);
        // In the planet's shadow: no sunlight reaches this point directly.
        if (ray_sphere(p, sun_dir, PLANET_R).x > 0.0) {
            continue;
        }
        vec3 scattering = RAYLEIGH * rayleigh_scale * exp(-h / RAYLEIGH_H) * phase_r + vec3(MIE_SCATTER * aerosol_scale) * mie_tint * exp(-h / MIE_H) * phase_m;
        light += view_t * exp(-optical_depth_to_space(p, sun_dir)) * scattering * dt;
    }
    transmittance = exp(-tau);
    return irradiance * light;
}

vec3 atmosphere(vec3 origin, vec3 dir, vec3 sun_dir, vec3 irradiance, out vec3 transmittance, out bool hits_ground) {
    return atmosphere_limited(origin, dir, sun_dir, irradiance, 1e30, transmittance, hits_ground);
}

// Hashes: a pseudo-random number (or three) from a position.
float hash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

vec3 hash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

// Smooth value noise in 3D (for the moon's dark seas).
float value_noise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash13(i), hash13(i + vec3(1, 0, 0)), f.x), mix(hash13(i + vec3(0, 1, 0)), hash13(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash13(i + vec3(0, 0, 1)), hash13(i + vec3(1, 0, 1)), f.x), mix(hash13(i + vec3(0, 1, 1)), hash13(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

// A rotation of v about the unit axis by `angle` (Rodrigues).
vec3 rotate_about(vec3 v, vec3 axis, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

// The stars seen in a direction: fixed to the celestial sphere, which turns about the pole as the night goes on. The
// sphere is cut into small cells, a few of which hold a star, of random brightness and colour.
vec3 star_field(vec3 dir, vec4 stars, float seed) {
    vec3 d = rotate_about(dir, stars.xyz, -stars.w);
    const float CELLS = 150.0;
    // The seed shifts the sphere's cells, so every seed has other stars.
    vec3 p = d * CELLS + seed * vec3(37.1, 11.3, 53.7);
    vec3 cell = floor(p);
    vec3 h = hash33(cell);
    if (h.x > 0.045) {
        return vec3(0.0);
    }
    // The star lies well inside its cell, so its glow is not cut at the cell's edge.
    vec3 centre = cell + 0.2 + 0.6 * hash33(cell + 17.3);
    float angle = length(normalize(centre) - d);
    float magnitude = h.y * h.y * h.y;
    float radius = 0.0007 + 0.0011 * magnitude;
    float core = smoothstep(radius, 0.15 * radius, angle);
    vec3 colour = mix(vec3(0.65, 0.78, 1.0), vec3(1.0, 0.72, 0.45), h.z);
    return colour * core * (0.15 + 3.0 * magnitude);
}

// The light scattered towards the observer along a ray, under every sun of the sky (the sum of each's), the transmittance along it
// and whether it ends on the ground. Only as far as `limit` (the air between the observer and a cloud, say).
vec3 sky_atmosphere(SkyParams p, vec3 origin, vec3 dir, float limit, out vec3 transmittance, out bool hits_ground) {
    int suns = int(sky_counts(p).x + 0.5);
    vec3 colour = vec3(0.0);
    transmittance = vec3(1.0);
    hits_ground = false;
    for (int i = 0; i < MAX_SUNS; i++) {
        if (i >= suns) {
            break;
        }
        vec3 t;
        bool g;
        colour += atmosphere_limited(origin, dir, sun_dir_of(p, i), sun_irradiance_of(p, i), limit, t, g);
        transmittance = t;
        hits_ground = g;
    }
    if (suns == 0) {
        // No sun: no light, but the air still dims what is behind it.
        atmosphere_limited(origin, dir, vec3(0.0, 1.0, 0.0), vec3(0.0), limit, transmittance, hits_ground);
    }
    // The moons light the sky too (faintly, in their own colour): each scatters like a sun a great deal dimmer.
    int moons = int(sky_counts(p).y + 0.5);
    for (int j = 0; j < MAX_MOONS; j++) {
        if (j >= moons) {
            break;
        }
        vec3 irradiance = moon_irradiance_of(p, j);
        if (dot(irradiance, vec3(1.0)) > 1e-5) {
            vec3 t;
            bool g;
            colour += atmosphere_limited(origin, dir, moon_dir_of(p, j), irradiance, limit, t, g);
        }
    }
    return colour;
}

// A moon seen in a direction: a disc lit by the suns (so it has phases), with dark seas, and a faint glow.
vec3 moon_body(vec3 dir, SkyParams p, int j, vec3 transmittance) {
    vec3 moon_dir = moon_dir_of(p, j);
    float radius = moon_radius_of(p, j);
    vec3 moon_light = moon_light_of(p, j);
    float c = dot(dir, moon_dir);
    if (c <= 0.0) {
        return vec3(0.0);
    }
    float s = length(cross(dir, moon_dir));
    vec3 colour = vec3(0.0);
    // The glow around it.
    colour += moon_light * (0.02 * exp(-s / (6.0 * radius)));
    if (s < radius * 1.1) {
        vec3 up_ref = abs(moon_dir.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 r = normalize(cross(up_ref, moon_dir));
        vec3 u = cross(moon_dir, r);
        vec3 offset = dir - moon_dir * c;
        vec2 xy = vec2(dot(offset, r), dot(offset, u)) / radius;
        float rr = dot(xy, xy);
        float edge = smoothstep(1.1 * 1.1, 0.95 * 0.95, rr);
        float z = sqrt(max(1.0 - rr, 0.0));
        // The point's normal on the moon's sphere; the suns light its far side from us, each as much as it shines.
        vec3 n = r * xy.x + u * xy.y - moon_dir * z;
        float lit = 0.0;
        int suns = int(sky_counts(p).x + 0.5);
        for (int i = 0; i < MAX_SUNS; i++) {
            if (i >= suns) {
                break;
            }
            lit += sun_weight_of(p, i) * smoothstep(-0.04, 0.12, dot(n, sun_dir_of(p, i)));
        }
        lit = min(lit, 1.3);
        float seas = 1.0 - 0.4 * smoothstep(0.45, 0.62, value_noise(vec3(xy * 2.2 + float(j) * 7.0, 3.0)));
        colour += moon_light * (lit + 0.025) * seas * edge;
    }
    return colour * transmittance;
}

// The sky in a direction without the suns, moons and stars: the atmosphere (under every sun), the ground below the horizon and
// the night glow; with the transmittance along the ray, and whether it ends on the ground. It changes smoothly with the
// direction, so sky_view.comp tabulates it once per sky (see sky_view.glsl) and the sky draw reads the table.
vec3 sky_base(SkyParams p, vec3 dir, out vec3 transmittance, out bool on_ground) {
    set_air(p);
    vec3 origin = vec3(0.0, PLANET_R + sky_misc(p).w, 0.0);
    int suns = int(sky_counts(p).x + 0.5);
    int moons = int(sky_counts(p).y + 0.5);
    vec3 colour = sky_atmosphere(p, origin, dir, 1e30, transmittance, on_ground);
    vec3 glow = sky_misc(p).z * vec3(0.5, 0.7, 1.0);
    if (on_ground) {
        // The ground: lit by the suns as the surfaces are, and by the sky.
        vec3 up_transmittance;
        bool up_ground;
        vec3 ambient = 0.6 * sky_atmosphere(p, origin, vec3(0.0, 1.0, 0.0), 1e30, up_transmittance, up_ground) + glow;
        vec3 sunlight = vec3(0.0);
        for (int i = 0; i < MAX_SUNS; i++) {
            if (i >= suns) {
                break;
            }
            sunlight += sun_ground_of(p, i) * max(sun_dir_of(p, i).y, 0.0) / PI;
        }
        vec3 radiance = sky_counts(p).z * (sunlight + ambient);
        return colour + transmittance * radiance;
    }
    return colour + glow;
}

// The suns, the moons and the stars seen in a direction above the horizon, added to the sky behind them (`colour`, from
// sky_base, and its transmittance).
vec3 sky_bodies(SkyParams p, vec3 dir, vec3 colour, vec3 transmittance) {
    int suns = int(sky_counts(p).x + 0.5);
    int moons = int(sky_counts(p).y + 0.5);
    {
        // The suns' discs, reddened by the air in their way (the transmittance), darker at their edge.
        for (int i = 0; i < MAX_SUNS; i++) {
            if (i >= suns) {
                break;
            }
            vec3 sun_dir = sun_dir_of(p, i);
            float cos_sun = dot(dir, sun_dir);
            if (cos_sun > 0.0) {
                float radius = sun_radius_of(p, i);
                float s = length(cross(dir, sun_dir));
                float edge = smoothstep(1.08 * radius, 0.92 * radius, s);
                float mu = sqrt(max(1.0 - (s / radius) * (s / radius), 0.0));
                colour += transmittance * sun_tint_of(p, i) * sun_disc_of(p, i) * edge * (1.0 - 0.45 * (1.0 - mu));
            }
        }
        for (int j = 0; j < MAX_MOONS; j++) {
            if (j >= moons) {
                break;
            }
            colour += moon_body(dir, p, j, transmittance);
        }
        // Stars show only against a dark sky.
        float brightness = dot(colour, vec3(0.2126, 0.7152, 0.0722));
        float stars = sky_misc(p).x * exp(-brightness * 60.0);
        if (stars > 1e-6) {   // (in daylight they cannot show: skip them)
            colour += star_field(dir, sky_stars(p), sky_extra(p).x) * stars * transmittance;
        }
    }
    return colour;
}

// The sky in a direction: sky_base and, if `bodies`, the suns, the moons and the stars (the environment cube leaves them out:
// they are lights, or too small to light anything).
vec3 sky_colour(SkyParams p, vec3 dir, bool bodies) {
    vec3 transmittance;
    bool on_ground;
    vec3 colour = sky_base(p, dir, transmittance, on_ground);
    if (bodies && !on_ground) {
        colour = sky_bodies(p, dir, colour, transmittance);
    }
    return colour;
}
