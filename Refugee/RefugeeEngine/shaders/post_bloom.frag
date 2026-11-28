#version 450
// Adds the bloom to the picture: the blurred bright parts (two levels: a tight glow and a wide
// streak) in a tint, on top of the source. params.x = intensity, params.z = weight of the half
// level, params.w = weight of the quarter level. tint = the colour of the bloom.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1) uniform sampler2D glow_half;
layout(set = 0, binding = 2) uniform sampler2D glow_quarter;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    vec3 base = texture(src, uv).rgb;
    vec3 glow = texture(glow_half, uv).rgb * pc.params.z + texture(glow_quarter, uv).rgb * pc.params.w;
    out_color = vec4(base + glow * pc.tint.rgb * pc.params.x, 1.0);
}
