#version 450
// The last pass: the finished HDR picture onto the screen. The swapchain encodes it to sRGB, so
// this only limits it to the displayable range.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    out_color = vec4(clamp(texture(src, uv).rgb, 0.0, 1.0), 1.0);
}
