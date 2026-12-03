// The cloud march, shared by the screen pass (cloud_screen.comp: from the camera, to the scene's depth) and the lighting cube
// (sky_cube.comp: from the observer, to the sky). The includer includes atmosphere.glsl and cloud_common.glsl first and
// defines the bindings (in set 0) of CLOUD_SHAPE_BINDING, CLOUD_DETAIL_BINDING, CLOUD_WEATHER_BINDING and CLOUD_FRAME_BINDING.
//
// The technique follows the modern real-time cloud renderers:
//  - Guerrilla's Nubis / "Horizon Zero Dawn" (Schneider 2015, 2017, 2022): a weather map (coverage and cloud type, made by
//    cloud_weather.comp every frame, one per layer) gives where the clouds are; a height gradient from the type gives their
//    profile; a 128^3 Perlin-Worley / Worley base shape carves the density, a 32^3 Worley detail erodes its edges (more
//    towards the top). The clouds are a volume: up to three layers (altitude bands), each marched on its own, and a camera
//    may be inside, between or above them.
//  - Frostbite (Hillaire 2016): energy-conserving integration of the light scattered along each step, and a multiple scattering
//    approximation from Wrenninge: octaves of scattering, each with its extinction, scattering and phase anisotropy scaled
//    down, so the thick parts of a cloud are bright and the silver lining is kept.
//  - The light is the sun (reddened, and cut off by the planet's shadow *at the cloud's height*, so clouds glow after sunset)
//    or, when it is brighter, the moon; the ambient is the sky's. The air between the observer and the cloud is added from the
//    atmosphere (aerial perspective), so far clouds fade into the haze.

struct CloudFrame {
    SkyParams sky;
    vec4 layers[3];   // per layer: x the base height (m), y the top, z the extinction at full density (0: no such layer), w 1 / the scale
    vec4 info;        // x: the number of layers; y: the frame; z: the sun's cloud light (radiance scale); w: the motion scale
    vec4 sun_cloud[3];   // rgb: what each sun lights the clouds with (its colour x its brightness; the air takes its share)
    vec4 moon_cloud[4];  // rgb: what each moon lights them with (radiance)
    vec4 ambient;     // rgb: the sky's ambient radiance
    vec4 wind;        // x, y: the wind's offset (m), with the observer's scaled travel (the weather is centred on the observer)
};

layout(set = 0, binding = CLOUD_FRAME_BINDING, std140) uniform CloudBlock {
    CloudFrame cf;
};
layout(set = 0, binding = CLOUD_SHAPE_BINDING) uniform sampler3D shape_tex;
layout(set = 0, binding = CLOUD_DETAIL_BINDING) uniform sampler3D detail_tex;
layout(set = 0, binding = CLOUD_WEATHER_BINDING) uniform sampler2DArray weather_tex;

const float SHAPE_PERIOD = 6000.0;   // metres one tile of the base shape covers
const float DETAIL_PERIOD = 700.0;
const float CLOUD_REACH = 30000.0;   // how far along a ray the clouds are marched (metres)

float cloud_remap(float x, float a, float b, float c, float d) {
    return c + (x - a) / (b - a) * (d - c);
}

// Henyey-Greenstein.
float hg(float c, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}

// The cloud's profile with height (0 at the base, 1 at the top): a thin, low layer for flat stratus, tall for cumulus.
float height_gradient(float h, float type) {
    float stratus = smoothstep(0.0, 0.1, h) * smoothstep(0.45, 0.3, h);
    float cumulus = smoothstep(0.0, 0.1, h) * smoothstep(1.0, 0.6, h);
    return mix(stratus, cumulus, type);
}

// The density (0 to 1) of a layer at a point (relative to the planet's centre, which is under the observer; `base_xz` is the
// observer's place in the world) at a height above the ground.
float cloud_density(int layer, vec2 base_xz, vec3 p, float height, bool fine) {
    vec4 band = cf.layers[layer];
    float hf = (height - band.x) / (band.y - band.x);
    if (hf <= 0.0 || hf >= 1.0) {
        return 0.0;
    }
    vec2 xz = base_xz + p.xz;
    vec2 weather = textureLod(weather_tex, vec3(xz / (2.0 * CLOUD_WINDOW) + 0.5, float(layer)), 0.0).rg;
    if (weather.x < 0.01) {
        return 0.0;
    }
    vec3 sp = vec3(xz.x + cf.wind.x, height, xz.y + cf.wind.y) + vec3(1531.0, 0.0, 977.0) * float(layer);
    vec4 s = textureLod(shape_tex, sp / SHAPE_PERIOD * band.w, 0.0);
    float fbm = dot(s.gba, vec3(0.625, 0.25, 0.125));
    float d = cloud_remap(s.r, fbm - 1.0, 1.0, 0.0, 1.0) * height_gradient(hf, weather.y);
    d = cloud_remap(d, 1.0 - weather.x, 1.0, 0.0, 1.0) * weather.x;
    if (fine && d > 0.0) {
        vec3 detail = textureLod(detail_tex, sp / DETAIL_PERIOD * band.w, 0.0).rgb;
        float erosion = dot(detail, vec3(0.625, 0.25, 0.125));
        erosion = mix(erosion, 1.0 - erosion, clamp(hf * 8.0, 0.0, 1.0));
        d = cloud_remap(d, erosion * 0.4, 1.0, 0.0, 1.0);
    }
    return clamp(d, 0.0, 1.0);
}

// What one layer adds along a ray: the light scattered to the observer (with the air in front of it), the transmittance, and
// where the layer's segment starts (a large number when the ray misses it).
struct LayerResult {
    vec3 rgb;
    float transmittance;
    float start;
    float distance;   // the mean distance of its scattering
};

LayerResult march_layer(int layer, vec2 base_xz, vec3 origin, vec3 dir, float t_max, int budget, float jitter) {
    LayerResult none = LayerResult(vec3(0.0), 1.0, 1e30, 0.0);
    vec4 band = cf.layers[layer];
    float sigma_full = band.z;
    if (sigma_full <= 0.0) {
        return none;
    }
    // The ray's part inside the layer (a shell about the planet).
    vec2 outer = ray_sphere(origin, dir, PLANET_R + band.y);
    if (outer.y <= 0.0) {
        return none;
    }
    vec2 inner = ray_sphere(origin, dir, PLANET_R + band.x);
    float t0 = max(outer.x, 0.0);
    float t1 = outer.y;
    if (inner.y > 0.0) {
        if (inner.x > 0.0) {
            t1 = min(t1, inner.x);        // from outside, down into the shell: the ground is beyond
        } else {
            t0 = max(t0, inner.y);        // from under the layer: the shell starts where the ray leaves the inner sphere
        }
    }
    // As far as the weather's window reaches, the scene's depth and no further.
    // (Clouds beyond 30 km are in the haze anyway, and shorter rays are sampled finer: no streaks.)
    t1 = min(t1, 0.95 * CLOUD_WINDOW / max(sqrt(max(1.0 - dir.y * dir.y, 0.0)), 1e-3));
    t1 = min(t1, t0 + CLOUD_REACH);
    t1 = min(t1, t_max);
    if (t1 <= t0) {
        return none;
    }

    // The light: whichever body lights the cloud most. A sun, reddened by the air up to the cloud (and gone when the planet's shadow
    // covers it there), or a moon. (The others still light it through the ambient: the sky's.)
    vec3 mid = origin + dir * (0.5 * (t0 + t1));
    vec3 weights = vec3(0.2126, 0.7152, 0.0722);
    vec3 light_dir = vec3(0.0, 1.0, 0.0);
    vec3 light_radiance = vec3(0.0);
    float light_luma = -1.0;
    int suns = int(sky_counts(cf.sky).x + 0.5);
    int moons = int(sky_counts(cf.sky).y + 0.5);
    for (int i = 0; i < MAX_SUNS; i++) {
        if (i >= suns) {
            break;
        }
        vec3 sun_dir = sun_dir_of(cf.sky, i);
        vec3 sun_t = ray_sphere(mid, sun_dir, PLANET_R).x > 0.0 ? vec3(0.0) : exp(-optical_depth_to_space(mid, sun_dir));
        vec3 radiance = cf.info.z * cf.sun_cloud[i].rgb * sun_t;
        float luma = dot(radiance, weights);
        if (luma > light_luma) {
            light_luma = luma;
            light_dir = sun_dir;
            light_radiance = radiance;
        }
    }
    for (int j = 0; j < MAX_MOONS; j++) {
        if (j >= moons) {
            break;
        }
        vec3 radiance = cf.moon_cloud[j].rgb;
        float luma = dot(radiance, weights);
        if (luma > light_luma) {
            light_luma = luma;
            light_dir = moon_dir_of(cf.sky, j);
            light_radiance = radiance;
        }
    }
    float cos_view = dot(dir, light_dir);
    // The multiple scattering octaves (Wrenninge): scattering a, extinction b and anisotropy c, each scaled down per octave.
    float octave_phase[4];
    for (int n = 0; n < 4; n++) {
        float k = pow(0.5, float(n));
        octave_phase[n] = mix(hg(cos_view, 0.62 * k), hg(cos_view, -0.3 * k), 0.25);
    }

    float len = t1 - t0;
    int steps = max(budget, 8);
    vec3 radiance = vec3(0.0);
    float transmittance = 1.0;
    float depth_sum = 0.0;
    float weight_sum = 0.0;
    for (int i = 0; i < steps; i++) {
        // The steps grow with the distance (quadratically): fine near the observer, where it matters (and inside a cloud).
        float u0 = float(i) / float(steps);
        float u1 = float(i + 1) / float(steps);
        float ta = t0 + len * pow(u0, 1.7);
        float tb = t0 + len * pow(u1, 1.7);
        float step_len = tb - ta;
        float t = mix(ta, tb, jitter);
        vec3 p = origin + dir * t;
        float height = length(p) - PLANET_R;
        // The fine detail only near: far away it is smaller than a texel, and the steps are too long to sample it (it would be noise).
        float density = cloud_density(layer, base_xz, p, height, t < 9000.0);
        // Fade out towards the end of the reach, so the clouds do not end in a line.
        density *= 1.0 - smoothstep(0.6 * CLOUD_REACH, CLOUD_REACH, t - t0);
        if (density < 0.002) {
            continue;
        }
        float sigma = density * sigma_full;
        // How much light reaches the point: the density towards the light, in steps that grow.
        float tau_light = 0.0;
        float offset = 0.0;
        float light_step = 70.0;
        for (int j = 0; j < 6; j++) {
            vec3 lp = p + light_dir * (offset + 0.5 * light_step);
            tau_light += cloud_density(layer, base_xz, lp, length(lp) - PLANET_R, j < 2) * sigma_full * light_step;
            offset += light_step;
            light_step *= 1.9;
        }
        float scattered = 0.0;
        for (int n = 0; n < 4; n++) {
            float a = pow(0.5, float(n));
            scattered += a * octave_phase[n] * exp(-tau_light * a);
        }
        // The ambient: the sky from above, less of it deep in and low in the cloud (a cloud's base is dark).
        float hf = clamp((height - band.x) / (band.y - band.x), 0.0, 1.0);
        vec3 ambient = cf.ambient.rgb * mix(0.35, 1.0, hf) * exp(-tau_light * 0.05);
        vec3 source = light_radiance * scattered + ambient;
        // The light scattered over the step, with the extinction in it (Hillaire's energy-conserving integral).
        float step_t = exp(-sigma * step_len);
        radiance += transmittance * source * (1.0 - step_t);
        depth_sum += transmittance * (1.0 - step_t) * t;
        weight_sum += transmittance * (1.0 - step_t);
        transmittance *= step_t;
        if (transmittance < 0.01) {
            break;
        }
    }
    if (weight_sum <= 0.0) {
        return none;
    }
    // The air between the observer and the cloud: it dims the cloud and adds its own light (aerial perspective).
    float distance_mean = depth_sum / weight_sum;
    vec3 air_t;
    bool unused;
    vec3 air = sky_atmosphere(cf.sky, origin, dir, distance_mean, air_t, unused);
    // Seen through the cloud: the air up to the cloud, the cloud, then what is behind (which already holds the air).
    return LayerResult((1.0 - transmittance) * air + air_t * radiance, transmittance, t0, distance_mean);
}

// The clouds along a ray from `origin` (relative to the planet's centre; `base_xz` is the observer's place in the world) as
// far as `t_max`: rgb the light to add, a the transmittance. The picture becomes picture * a + rgb. `budget` is the steps a
// layer gets. Sets the atmosphere's globals (the haze and the multiple scattering) from the frame.
// `mean_distance` is the distance the clouds' light comes from on average (5 km if there are none): for reprojecting the result.
vec4 cloud_march(vec2 base_xz, vec3 origin, vec3 dir, float t_max, int budget, float jitter, out float mean_distance) {
    set_air(cf.sky);
    LayerResult r[3];
    r[0] = march_layer(0, base_xz, origin, dir, t_max, budget, jitter);
    r[1] = cf.info.x > 1.5 ? march_layer(1, base_xz, origin, dir, t_max, budget, jitter) : LayerResult(vec3(0.0), 1.0, 1e30, 0.0);
    r[2] = cf.info.x > 2.5 ? march_layer(2, base_xz, origin, dir, t_max, budget, jitter) : LayerResult(vec3(0.0), 1.0, 1e30, 0.0);
    // Nearest first.
    if (r[1].start < r[0].start) { LayerResult t = r[0]; r[0] = r[1]; r[1] = t; }
    if (r[2].start < r[1].start) { LayerResult t = r[1]; r[1] = r[2]; r[2] = t; }
    if (r[1].start < r[0].start) { LayerResult t = r[0]; r[0] = r[1]; r[1] = t; }
    vec3 light = vec3(0.0);
    float transmittance = 1.0;
    float distance_sum = 0.0;
    float weight_sum = 0.0;
    for (int i = 0; i < 3; i++) {
        float weight = transmittance * (1.0 - r[i].transmittance);
        distance_sum += weight * r[i].distance;
        weight_sum += weight;
        light += transmittance * r[i].rgb;
        transmittance *= r[i].transmittance;
    }
    mean_distance = weight_sum > 1e-4 ? distance_sum / weight_sum : 5000.0;
    return vec4(min(light, vec3(60000.0)), transmittance);
}

vec4 cloud_march(vec2 base_xz, vec3 origin, vec3 dir, float t_max, int budget, float jitter) {
    float unused_distance;
    return cloud_march(base_xz, origin, dir, t_max, budget, jitter, unused_distance);
}
