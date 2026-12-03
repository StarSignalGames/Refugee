#version 450
// Depth of field, first step: the picture at half size, each pixel with its circle of confusion
// (alpha: the blur diameter in full-size pixels, negative in front of the focus). Of the four
// pixels averaged, the one with the largest blur gives the circle, so a blurred edge is not lost.

#include "post_common.glsl"
#include "dof_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1) uniform sampler2D depth;
layout(location = 0) out vec4 out_color;

void main() {
    ivec2 size = textureSize(src, 0);
    ivec2 base = ivec2(gl_FragCoord.xy) * 2;
    vec3 colour = vec3(0.0);
    float coc = 0.0;
    for (int i = 0; i < 4; i++) {
        ivec2 p = min(base + ivec2(i & 1, i >> 1), size - ivec2(1));
        colour += texelFetch(src, p, 0).rgb;
        float c = dof_coc_px(dof_linear_depth(texelFetch(depth, p, 0).r));
        if (abs(c) > abs(coc)) {
            coc = c;
        }
    }
    out_color = vec4(colour * 0.25, coc);
}
