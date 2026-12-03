#version 450
// Motion blur, last step: a gather in mirrored pairs, after Jimenez, "Next Generation Post
// Processing in Call of Duty: Advanced Warfare" (SIGGRAPH 2014), as described by later papers and
// implementations (the slides themselves were not read).
//
// Each pixel samples along the fastest motion near it (its neighbour tile's velocity), in pairs
// at +o and -o. Each sample is classified softly by depth against this pixel (in front, or behind)
// and weighted by reach:
//  - a sample in front counts as far as its own blur reaches this pixel;
//  - a sample behind counts as far as this pixel's own blur reaches it.
// Reach uses only the motion along the sampling direction (same-motion sampling): a surface moving
// another way does not count as covering this pixel. The pair is then mirrored: where one sample is
// in front and the other behind, the behind one takes the front one's weight, so the background
// under a moving edge is rebuilt from its own side. What the samples do not cover keeps this
// pixel's own colour, so a still surface stays sharp unless something really passes in front of it.
//
// params.x = exposure scale (the fraction of a frame's motion the shutter sees), params.yz = full
// size, params.w = debug view. tint.xy = the camera's near and far planes (to compare depths in
// scene units).

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1) uniform sampler2D velocity;
layout(set = 0, binding = 2) uniform sampler2D neighbours;
layout(set = 0, binding = 3) uniform sampler2D depth;
layout(location = 0) out vec4 out_color;

const int TILE = 16;
// Sample pairs: about one pair every four pixels of the search, between MIN_PAIRS and MAX_PAIRS.
const int MIN_PAIRS = 2;
const int MAX_PAIRS = 12;
const float MAX_PX = 96.0;
// Depths closer than this (in scene units) blend between in front and behind; farther apart, a
// sample is wholly one or the other.
const float SOFT_DEPTH = 0.5;

// Interleaved gradient noise: a per-pixel offset that turns banding into fine grain.
float noise(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// The depth buffer's value as a distance from the camera (a [0, 1] perspective depth).
float linear_depth(float d) {
    float near = pc.tint.x;
    float far = pc.tint.y;
    return near * far / (far - d * (far - near));
}

// Soft depth classification of a sample against this pixel: (behind, in front), each 0 to 1.
vec2 depth_compare(float centre_z, float sample_z) {
    float t = (sample_z - centre_z) / SOFT_DEPTH;
    return clamp(vec2(0.5 + t, 0.5 - t), 0.0, 1.0);
}

// How far each spread reaches a sample at `offset` pixels: (this pixel's, the sample's), 0 to 1.
// The spread is half the blur's length (the exposure is centred on the frame).
vec2 spread_compare(float offset, vec2 spreads) {
    return clamp(spreads - max(offset - 0.5, 0.0), 0.0, 1.0);
}

void main() {
    ivec2 pix = ivec2(gl_FragCoord.xy);
    ivec2 full = ivec2(pc.params.yz);
    vec2 full_f = vec2(full);
    float exposure = pc.params.x;

    vec3 centre = texelFetch(src, pix, 0).rgb;
    vec2 tile_v = texelFetch(neighbours, pix / TILE, 0).rg;
    // Debug view (params.w = 1): the neighbourhood blur as colour, red across and green down, 16 px = full.
    if (pc.params.w > 0.5) {
        vec2 d = tile_v * full_f * exposure / 16.0;
        out_color = vec4(abs(d.x), abs(d.y), 0.0, 1.0);
        return;
    }
    vec2 dir_px = tile_v * full_f * exposure;
    float len = length(dir_px);
    if (len < 1e-3) {
        out_color = vec4(centre, 1.0);
        return;
    }
    vec2 dir = dir_px / len;
    len = min(len, MAX_PX);
    float half_len = 0.5 * len;

    float centre_z = linear_depth(texelFetch(depth, pix, 0).r);
    vec2 centre_v = texelFetch(velocity, pix, 0).rg * full_f * exposure;
    // Same-motion: only the motion along the sampling direction spreads along it.
    float centre_spread = min(0.5 * abs(dot(centre_v, dir)), 0.5 * MAX_PX);

    int pairs = clamp(int(ceil(len * 0.25)), MIN_PAIRS, MAX_PAIRS);
    float jitter = noise(gl_FragCoord.xy);

    // Two accumulations: what lies behind (or on) this pixel's surface, weighted by this pixel's
    // reach, and what lies in front, weighted by its own reach.
    vec3 behind_sum = vec3(0.0);
    float behind_w = 0.0;
    vec3 front_sum = vec3(0.0);
    float front_w = 0.0;
    for (int i = 0; i < pairs; i++) {
        float offset = (float(i) + jitter) / float(pairs) * half_len;
        vec2 delta = dir * offset;
        ivec2 p1 = clamp(ivec2(floor(gl_FragCoord.xy + delta)), ivec2(0), full - ivec2(1));
        ivec2 p2 = clamp(ivec2(floor(gl_FragCoord.xy - delta)), ivec2(0), full - ivec2(1));

        float z1 = linear_depth(texelFetch(depth, p1, 0).r);
        float z2 = linear_depth(texelFetch(depth, p2, 0).r);
        float spread1 = min(0.5 * abs(dot(texelFetch(velocity, p1, 0).rg * full_f * exposure, dir)), 0.5 * MAX_PX);
        float spread2 = min(0.5 * abs(dot(texelFetch(velocity, p2, 0).rg * full_f * exposure, dir)), 0.5 * MAX_PX);

        // Weights: (behind * this pixel's reach, in front * the sample's reach).
        vec2 w1 = depth_compare(centre_z, z1) * spread_compare(offset, vec2(centre_spread, spread1));
        vec2 w2 = depth_compare(centre_z, z2) * spread_compare(offset, vec2(centre_spread, spread2));

        // The mirror: when sample 1 is behind sample 2 and sample 2 spreads farther, sample 1 is the
        // background under sample 2's moving edge, and takes its weight (and the same the other way).
        bool farther = z1 > z2;
        bool spreads_more = spread2 > spread1;
        vec2 m1 = (farther && spreads_more) ? w2 : w1;
        vec2 m2 = (farther || spreads_more) ? w2 : w1;

        vec3 c1 = texelFetch(src, p1, 0).rgb;
        vec3 c2 = texelFetch(src, p2, 0).rgb;
        behind_sum += c1 * m1.x + c2 * m2.x;
        behind_w += m1.x + m2.x;
        front_sum += c1 * m1.y + c2 * m2.y;
        front_w += m1.y + m2.y;
    }

    // Behind: averaged with this pixel itself, so a moving surface smooths evenly however far the
    // search reaches (and a still one, which reaches nothing, keeps its own colour).
    vec3 behind = (behind_sum + centre) / (behind_w + 1.0);
    // In front: laid over the rest by how much of the search it covers (see-through trails).
    float total = 2.0 * float(pairs);
    float coverage = clamp(front_w / total, 0.0, 1.0);
    vec3 front = front_w > 0.0 ? front_sum / front_w : behind;
    out_color = vec4(mix(behind, front, coverage), 1.0);
}
