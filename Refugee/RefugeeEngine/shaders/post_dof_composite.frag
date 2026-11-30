#version 450
// Depth of field, last step: the sharp picture where it is in focus, the blurred one where it is
// not, by each pixel's own circle of confusion (so in-focus pixels keep their full resolution). A
// blurred foreground also covers the sharp pixels behind it, as far as its blur reaches (the
// gather's alpha). The half-size blur is read with a tent filter (four bilinear reads half a
// texel apart), which hides its texels when it is enlarged.

#include "post_common.glsl"
#include "dof_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1) uniform sampler2D blurred;
layout(set = 0, binding = 2) uniform sampler2D depth;
layout(location = 0) out vec4 out_color;

void main() {
    ivec2 pix = ivec2(gl_FragCoord.xy);
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    vec3 sharp = texelFetch(src, pix, 0).rgb;
    vec2 h = 0.5 / vec2(textureSize(blurred, 0));
    vec4 soft = 0.25 * (texture(blurred, uv + vec2(-h.x, -h.y)) + texture(blurred, uv + vec2(h.x, -h.y))
                      + texture(blurred, uv + vec2(-h.x, h.y)) + texture(blurred, uv + vec2(h.x, h.y)));
    float coc = abs(dof_coc_px(dof_linear_depth(texelFetch(depth, pix, 0).r)));
    // In focus below a pixel of blur, fully blurred from four.
    float t = max(smoothstep(1.0, 4.0, coc), soft.a);
    out_color = vec4(mix(sharp, soft.rgb, t), 1.0);
}
