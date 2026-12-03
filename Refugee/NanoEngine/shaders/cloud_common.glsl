// What the cloud shaders share: the hash and the value noise the weather is made of (sky.rs has the same functions in Rust, so
// the CPU can estimate the clouds' shadow on the sun from the same weather), and the weather's frame.

// The weather map covers a square of this half-width (metres) about the observer.
const float CLOUD_WINDOW = 64000.0;
// One cell of the weather's lowest octave (metres).
const float WEATHER_CELL = 24000.0;

// PCG hash: an unsigned integer from an unsigned integer.
uint pcg(uint v) {
    v = v * 747796405u + 2891336453u;
    uint word = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (word >> 22u) ^ word;
}

uint hash3(ivec3 p) {
    return pcg(uint(p.x) + pcg(uint(p.y) + pcg(uint(p.z))));
}

// A number in [0, 1) at a lattice point.
float lattice(ivec3 p) {
    return float(hash3(p)) * (1.0 / 4294967296.0);
}

// Smooth value noise in 3D.
float noise3(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    ivec3 c = ivec3(i);
    return mix(mix(mix(lattice(c), lattice(c + ivec3(1, 0, 0)), f.x), mix(lattice(c + ivec3(0, 1, 0)), lattice(c + ivec3(1, 1, 0)), f.x), f.y),
               mix(mix(lattice(c + ivec3(0, 0, 1)), lattice(c + ivec3(1, 0, 1)), f.x), mix(lattice(c + ivec3(0, 1, 1)), lattice(c + ivec3(1, 1, 1)), f.x), f.y), f.z);
}

// Five octaves of it, from 0 to 1.
float fbm5(vec3 x) {
    float sum = 0.0;
    float amplitude = 0.5;
    for (int i = 0; i < 5; i++) {
        sum += amplitude * noise3(x);
        x = x * 2.0 + vec3(17.0, 31.0, 53.0);
        amplitude *= 0.5;
    }
    return sum / 0.96875;
}

// The weather of a layer at a place (xz, metres): x the coverage (0 clear, 1 overcast), y the cloud type (0 flat stratus,
// 1 tall cumulus). `a` is (wind offset x, wind offset z, evolution), `coverage_setting` and `type_setting` hold each layer's
// setting, and `seed` the seed's noise offset (xyz).
vec2 weather_at(vec2 xz, int layer, vec4 a, vec4 coverage_setting, vec4 type_setting, vec4 seed) {
    vec3 q = vec3((xz + a.xy) / WEATHER_CELL, a.z) + seed.xyz + vec3(7.3, 3.1, 11.9) * float(layer);
    float raw = fbm5(q);
    float threshold = 0.72 - 0.5 * coverage_setting[layer];
    float coverage = smoothstep(threshold, threshold + 0.12, raw);
    // Clouds that exist are solid: a sparse weather value would otherwise make them thin (the density scales with it twice).
    coverage = 0.6 * coverage + 0.4 * smoothstep(0.0, 0.15, coverage);
    // Fewer clouds towards the edge of the window (the map ends there).
    coverage *= 1.0 - smoothstep(0.62 * CLOUD_WINDOW, 0.95 * CLOUD_WINDOW, length(xz));
    float type = clamp(type_setting[layer] + (fbm5(q * 1.7 + vec3(101.0, 7.0, 29.0)) - 0.5) * 0.9, 0.0, 1.0);
    return vec2(coverage, type);
}
