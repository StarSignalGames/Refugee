#version 450
// Temporal anti-aliasing, the output: the resolved picture (the history just written) into the chain, with an optional sharpen. The
// blend with a bilinearly read history is slightly soft; the sharpen adds back some of the difference between a pixel and its four
// neighbours (in the tone-mapped space, so a bright highlight does not ring). The history itself is kept unsharpened, so the sharpen
// does not build up from frame to frame.
// params: x = the sharpen amount (0 none).

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D resolved;
layout(location = 0) out vec4 out_color;

vec3 compress(vec3 c) {
    return c / (1.0 + max(max(c.r, c.g), c.b));
}

vec3 expand(vec3 c) {
    return c / max(1.0 - max(max(c.r, c.g), c.b), 1e-4);
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 size = ivec2(pc.screen.zw);
    vec3 centre = max(texelFetch(resolved, p, 0).rgb, vec3(0.0));
    if (pc.params.x <= 0.0) {
        out_color = vec4(centre, 1.0);
        return;
    }
    vec3 c = compress(centre);
    vec3 around = vec3(0.0);
    vec3 lo = c;
    vec3 hi = c;
    ivec2 offsets[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
    for (int i = 0; i < 4; i++) {
        vec3 n = compress(max(texelFetch(resolved, clamp(p + offsets[i], ivec2(0), size - 1), 0).rgb, vec3(0.0)));
        around += n;
        lo = min(lo, n);
        hi = max(hi, n);
    }
    vec3 sharp = c + pc.params.x * (c - around * 0.25);
    // Never beyond the pixel's own neighbourhood (no ringing), and kept displayable by the compression.
    sharp = clamp(sharp, lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo));
    sharp = clamp(sharp, vec3(0.0), vec3(0.999));
    out_color = vec4(expand(sharp), 1.0);
}
