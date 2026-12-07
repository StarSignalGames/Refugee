#version 450
// The last pass: the finished HDR picture onto the screen. The swapchain encodes it to sRGB.
// A frame the 3D renderer drew holds linear light (any brightness, the sun far above 1): it is scaled by the
// exposure and put through the tone curve here, once, after every post effect has worked on the real light values.
// A frame of 2D drawing only (menus) is shown as drawn, limited to the displayable range.
// params: x = 1 to tone map (a 3D frame), 0 not; y = exposure; z = the curve (0 the extended Reinhard below, 1 AgX); w = saturation.
// The colour grade of a 3D frame, after the curve: tint.rgb the highlights' multiplier, tint.w the contrast, ext[0].rgb the shadows'
// multiplier, ext[0].w the vignette (how much the corners darken).

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(location = 0) out vec4 out_color;

// Tone curve: extended Reinhard with a white point of 4 (light at 4 and above shows white), a soft shoulder so
// highlights roll off instead of clipping. The same curve the lit passes used before the pipeline went HDR.
const float WHITE_POINT = 4.0;
vec3 tonemap(vec3 x) {
    return x * (1.0 + x / (WHITE_POINT * WHITE_POINT)) / (1.0 + x);
}

// AgX, as Blender shows a render with its AgX view transform (Troy Sobotka's): the light goes to the Rec.2020 primaries, is squeezed in
// (inset), encoded as log2 between -12.47 and 4.03 stops, and put through a sigmoid (a polynomial fit of the base contrast curve);
// highlights roll off towards white without clipping hard or turning a hue. The two constants after the sigmoid are the "Medium
// High Contrast" look, fitted to Blender's own output for greys and for the blues and whites this scene uses (error about 0.01).
const mat3 REC709_TO_2020 = mat3(0.6274, 0.0691, 0.0164, 0.3293, 0.9195, 0.0880, 0.0433, 0.0113, 0.8956);
const mat3 REC2020_TO_709 = mat3(1.6605, -0.1246, -0.0182, -0.5876, 1.1329, -0.1006, -0.0728, -0.0083, 1.1187);
const mat3 AGX_INSET = mat3(0.856627153315983, 0.137318972929847, 0.11189821299995, 0.0951212405381588, 0.761241990602591, 0.0767994186031903, 0.0482516061458583, 0.101439036467562, 0.811302368396859);
const mat3 AGX_OUTSET = mat3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826, -0.11060664309660323, 1.157823702216272, -0.11060664309660294, -0.016493938717834573, -0.016493938717834257, 1.2519364065950405);
const float AGX_MIN_EV = -12.47393;
const float AGX_MAX_EV = 4.026069;
const float AGX_PIVOT = 0.6062;  // (log2(0.18) - min) / (max - min): where middle grey sits in the encoded range
const float AGX_LOOK_CONTRAST = 1.15;
const float AGX_LOOK_POWER = 1.1;

vec3 agx_sigmoid(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

vec3 agx(vec3 c) {
    c = AGX_INSET * (REC709_TO_2020 * c);
    c = clamp((log2(max(c, vec3(1e-10))) - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV), 0.0, 1.0);
    c = clamp(AGX_PIVOT + (c - AGX_PIVOT) * AGX_LOOK_CONTRAST, 0.0, 1.0);
    c = pow(max(agx_sigmoid(c), vec3(0.0)), vec3(AGX_LOOK_POWER));
    c = pow(max(AGX_OUTSET * c, vec3(0.0)), vec3(2.2));
    return clamp(REC2020_TO_709 * c, 0.0, 1.0);
}

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    vec3 colour = max(texture(src, uv).rgb, vec3(0.0));
    if (pc.params.x > 0.5) {
        colour = pc.params.z > 0.5 ? agx(colour * pc.params.y) : tonemap(colour * pc.params.y);
        float luma = dot(colour, vec3(0.2126, 0.7152, 0.0722));
        colour = mix(vec3(luma), colour, pc.params.w);
        colour = clamp((colour - 0.5) * pc.tint.w + 0.5, 0.0, 1.0);
        colour *= mix(pc.ext[0].rgb, pc.tint.rgb, smoothstep(0.0, 0.8, luma));
        vec2 corner = (uv - 0.5) * vec2(pc.screen.w / pc.screen.z, 1.0) * 1.6;
        colour *= 1.0 - pc.ext[0].w * clamp(dot(corner, corner), 0.0, 1.0);
    }
    out_color = vec4(clamp(colour, 0.0, 1.0), 1.0);
}
