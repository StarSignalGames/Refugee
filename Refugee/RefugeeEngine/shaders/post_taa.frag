#version 450
// Temporal anti-aliasing, the resolve: this frame's picture (drawn with the camera nudged by a sub-pixel jitter) is blended with last
// frame's resolved picture, which is read where each pixel was last frame (the motion pass's velocity). The jitter makes every frame
// sample each pixel at a different place, so over a few frames the blend gathers the samples a supersampled picture would.
// The history is kept honest by the neighbourhood: where it lies outside the colours of the 3x3 pixels around it (a surface that
// changed, was uncovered, or moved), it is clipped towards them. That is what stops the ghosts of a plain average.
//
// Colour is blended as tone-mapped, in YCoCg: the HDR light is compressed first (c / (1 + max)) so one very bright pixel cannot
// outweigh its neighbours (fireflies), and the luma/chroma split lets the clip be tight on luma and loose on colour.
//
// The velocity of a pixel is taken from the nearest pixel (by depth) of its 3x3 neighbourhood, so a moving edge carries its own motion.
//
// Inputs: 0 this frame's picture, 1 history (the last resolve), 2 velocity (now - last, UV), 3 depth (the motion pass's).
// params: x = the weight of this frame (0..1), y = the clip width (in standard deviations), z = unused, w = the speed (pixels per
//         frame) where the weight starts to rise towards a moving pixel's (the weight of fast pixels is higher: less ghost).
// tint:   x = the speed (pixels) where that rise is complete, y = 1 when the history is valid (0 on the first frame or after a cut),
//         z = unused.
// ext[0]: the region the effect works in (x0, y0, x1, y1 in UV); outside it the picture is passed through as it is.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D current;
layout(set = 0, binding = 1) uniform sampler2D history;
layout(set = 0, binding = 2) uniform sampler2D velocity;
layout(set = 0, binding = 3) uniform sampler2D depth;
layout(location = 0) out vec4 out_color;

vec3 compress(vec3 c) {
    return c / (1.0 + max(max(c.r, c.g), c.b));
}

vec3 expand(vec3 c) {
    return c / max(1.0 - max(max(c.r, c.g), c.b), 1e-4);
}

vec3 to_ycocg(vec3 c) {
    return vec3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

vec3 from_ycocg(vec3 c) {
    return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// Clips `p` towards the centre of the box (lo, hi) if it lies outside it, along the line to the centre.
vec3 clip_to_box(vec3 lo, vec3 hi, vec3 p) {
    vec3 centre = 0.5 * (lo + hi);
    vec3 extent = 0.5 * (hi - lo) + 1e-5;
    vec3 v = p - centre;
    vec3 a = abs(v / extent);
    float m = max(a.x, max(a.y, a.z));
    return m > 1.0 ? centre + v / m : p;
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 size = ivec2(pc.screen.zw);
    vec2 uv = (vec2(p) + 0.5) * pc.screen.xy;
    vec3 raw = max(texelFetch(current, p, 0).rgb, vec3(0.0));

    vec4 region = pc.ext[0];
    if (any(lessThan(uv, region.xy)) || any(greaterThan(uv, region.zw))) {
        out_color = vec4(raw, 1.0);
        return;
    }

    // The neighbourhood: its colour statistics, and the velocity of its nearest pixel.
    vec3 m1 = vec3(0.0);
    vec3 m2 = vec3(0.0);
    vec3 lo = vec3(1e9);
    vec3 hi = vec3(-1e9);
    float nearest = 2.0;
    ivec2 nearest_px = p;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            ivec2 q = clamp(p + ivec2(x, y), ivec2(0), size - 1);
            vec3 c = to_ycocg(compress(max(texelFetch(current, q, 0).rgb, vec3(0.0))));
            m1 += c;
            m2 += c * c;
            lo = min(lo, c);
            hi = max(hi, c);
            float d = texelFetch(depth, q, 0).r;
            if (d < nearest) {
                nearest = d;
                nearest_px = q;
            }
        }
    }
    vec3 mean = m1 / 9.0;
    vec3 sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3(0.0)));
    vec3 box_lo = max(mean - pc.params.y * sigma, lo);
    vec3 box_hi = min(mean + pc.params.y * sigma, hi);

    vec3 now = to_ycocg(compress(raw));
    vec2 v = texelFetch(velocity, nearest_px, 0).rg;
    vec2 last_uv = uv - v;

    float weight = pc.params.x;
    bool inside = all(greaterThanEqual(last_uv, vec2(0.0))) && all(lessThanEqual(last_uv, vec2(1.0)));
    if (pc.tint.y < 0.5 || !inside) {
        weight = 1.0;
    }
    // A fast pixel trusts its history less.
    float speed = length(v * pc.screen.zw);
    weight = mix(weight, max(weight, 0.5), smoothstep(pc.params.w, max(pc.tint.x, pc.params.w + 1e-3), speed));

    vec3 old = to_ycocg(compress(max(texture(history, last_uv).rgb, vec3(0.0))));
    old = clip_to_box(box_lo, box_hi, old);
    vec3 result = mix(old, now, clamp(weight, 0.0, 1.0));
    out_color = vec4(expand(from_ycocg(result)), 1.0);
}
