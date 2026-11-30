#version 450
// Adds the indirect light to the picture: its colour tinted by the albedo, darkened where the
// surface is enclosed (the occlusion in alpha). params.x = intensity. tint = the albedo colour.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1) uniform sampler2D gi;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    vec3 base = texture(src, uv).rgb;
    vec4 bounced = texture(gi, uv);
    vec3 indirect = max(bounced.rgb, vec3(0.0));
    // Guard against a bad value anywhere upstream: it is dropped, not spread.
    if (any(isnan(indirect)) || any(isinf(indirect))) {
        indirect = vec3(0.0);
    }
    float openness = isnan(bounced.a) ? 1.0 : clamp(bounced.a, 0.0, 1.0);
    out_color = vec4(base + indirect * pc.tint.rgb * pc.params.x * openness, 1.0);
}
