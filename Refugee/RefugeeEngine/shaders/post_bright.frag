#version 450
// Bright pass: keeps what is brighter than the threshold (soft knee), so the bloom only comes
// from light that is over 1.0 in the HDR scene. params.x = threshold, params.y = knee.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    vec3 c = texture(src, uv).rgb;
    float lum = max(max(c.r, c.g), c.b);
    float threshold = pc.params.x;
    float knee = max(pc.params.y, 1e-4);
    float soft = clamp(lum - threshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee);
    float contribution = max(lum - threshold, soft) / max(lum, 1e-4);
    out_color = vec4(c * contribution, 1.0);
}
