#version 450
// Motion blur, second step: each tile takes the fastest velocity among the tiles around it, in
// one direction (params.zw: (1, 0) across, then (0, 1) down). Run once each way: the maximum over
// a square is the maximum over its row, then over its column, so this costs 2 * (2 * REACH + 1)
// reads per tile instead of the square's (2 * REACH + 1)^2. params.xy = full size.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D tiles;
layout(location = 0) out vec2 out_velocity;

const int REACH = 6;

void main() {
    ivec2 t = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(tiles, 0);
    vec2 full_f = pc.params.xy;
    ivec2 step = ivec2(pc.params.zw);
    vec2 best = vec2(0.0);
    float best_len = -1.0;
    for (int k = -REACH; k <= REACH; k++) {
        ivec2 q = clamp(t + step * k, ivec2(0), size - ivec2(1));
        vec2 v = texelFetch(tiles, q, 0).rg;
        float len = length(v * full_f);
        if (len > best_len) {
            best_len = len;
            best = v;
        }
    }
    out_velocity = best;
}
