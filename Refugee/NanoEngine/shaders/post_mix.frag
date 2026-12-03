#version 450
// Blends two pictures: params.x of the second into the first (the bloom keeps its last frame and lets the new one in by this much).

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D previous;
layout(set = 0, binding = 1) uniform sampler2D current;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    out_color = vec4(mix(texture(previous, uv).rgb, texture(current, uv).rgb, clamp(pc.params.x, 0.0, 1.0)), 1.0);
}
