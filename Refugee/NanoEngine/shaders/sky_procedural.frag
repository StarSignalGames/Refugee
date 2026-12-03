#version 450
#define MS_LUT_BINDING 0
#include "atmosphere.glsl"
// The procedural sky: the atmosphere (under every sun), the suns, the moons and the stars (see atmosphere.glsl), seen in the
// direction of each pixel. It fills the pixels no mesh covers. Output is linear HDR light, tone mapped at the end of the post chain.
// The sky comes from the frame's block (the first member of the cloud frame: see render3d/sky_clouds.rs).

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 1, std140) uniform SkyBlock {
    SkyParams sky;
} block;

layout(push_constant) uniform Push {
    mat4 inverse_view_proj;
} pc;

void main() {
    vec4 near = pc.inverse_view_proj * vec4(v_ndc, 0.0, 1.0);
    vec4 far = pc.inverse_view_proj * vec4(v_ndc, 1.0, 1.0);
    vec3 dir = normalize(far.xyz / far.w - near.xyz / near.w);
    vec3 colour = sky_colour(block.sky, dir, true);
    // A touch of noise (2% of the value), so the smooth gradients do not band in 8 bits.
    float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    out_color = vec4(colour * (1.0 + (n - 0.5) * 0.02), 1.0);
}
