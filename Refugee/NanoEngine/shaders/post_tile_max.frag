#version 450
// Motion blur, first step: for each 16x16 tile, the velocity of its fastest pixel (fastest in
// pixels). params.xy = the full picture's size in pixels.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D velocity;
layout(location = 0) out vec2 out_velocity;

const int TILE = 16;

void main() {
    ivec2 full = ivec2(pc.params.xy);
    vec2 full_f = vec2(full);
    ivec2 origin = ivec2(gl_FragCoord.xy) * TILE;
    vec2 best = vec2(0.0);
    float best_len = -1.0;
    for (int y = 0; y < TILE; y++) {
        for (int x = 0; x < TILE; x++) {
            ivec2 p = origin + ivec2(x, y);
            if (p.x >= full.x || p.y >= full.y) {
                continue;
            }
            vec2 v = texelFetch(velocity, p, 0).rg;
            float len = length(v * full_f);
            if (len > best_len) {
                best_len = len;
                best = v;
            }
        }
    }
    out_velocity = best;
}
