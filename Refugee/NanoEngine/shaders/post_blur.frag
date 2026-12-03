#version 450
// A 9-tap gaussian along one direction. params.xy = the step between taps, in UV units: a
// horizontal step gives a horizontal blur (the anamorphic streaks use a wide one), a vertical
// step a vertical one. A zero step copies the source.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    vec2 step_uv = pc.params.xy;
    vec3 sum = texture(src, uv).rgb * 0.2270270270;
    sum += (texture(src, uv + step_uv * 1.0).rgb + texture(src, uv - step_uv * 1.0).rgb) * 0.1945945946;
    sum += (texture(src, uv + step_uv * 2.0).rgb + texture(src, uv - step_uv * 2.0).rgb) * 0.1216216216;
    sum += (texture(src, uv + step_uv * 3.0).rgb + texture(src, uv - step_uv * 3.0).rgb) * 0.0540540541;
    sum += (texture(src, uv + step_uv * 4.0).rgb + texture(src, uv - step_uv * 4.0).rgb) * 0.0162162162;
    out_color = vec4(sum, 1.0);
}
