#version 450
// Writes the linear depth of the scene (at half size) into a history image, so a later frame can tell
// whether a reprojected sample belongs to the same surface.
// tint: x = near plane, y = far plane.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    float d = texture(depth_tex, uv).r;
    float near = pc.tint.x;
    float far = pc.tint.y;
    out_color = vec4(near * far / (far - d * (far - near)), 0.0, 0.0, 1.0);
}
