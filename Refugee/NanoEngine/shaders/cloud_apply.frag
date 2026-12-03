#version 450
// The picture seen through the clouds (see post/clouds.rs). The clouds are marched at half the picture's size, so they are
// upsampled with the depth (joint bilateral upsampling, as volume_apply.frag): of the four texels around the pixel, each is
// weighted by its bilinear weight and by how close the depth it marched to is to this pixel's depth, so the clouds of the sky
// do not bleed onto a near pillar's edge. The picture becomes picture * transmittance + scattering.
// tint: x = near plane, y = far plane.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;            // the picture
layout(set = 0, binding = 1) uniform sampler2D medium;         // the march's output, at its own size
layout(set = 0, binding = 2) uniform sampler2D medium_depth;   // the view depth each texel marched to
layout(set = 0, binding = 3) uniform sampler2D scene_depth;    // the rasteriser's depth, at full size
layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    vec3 base = texture(src, uv).rgb;
    float near = pc.tint.x;
    float far = pc.tint.y;
    float z = near * far / (far - texture(scene_depth, uv).r * (far - near));

    ivec2 size = textureSize(medium, 0);
    vec2 f = uv * vec2(size) - 0.5;
    ivec2 p0 = ivec2(floor(f));
    vec2 w = f - vec2(p0);
    vec4 sum = vec4(0.0);
    float weight = 0.0;
    for (int k = 0; k < 4; k++) {
        ivec2 o = ivec2(k & 1, k >> 1);
        ivec2 p = clamp(p0 + o, ivec2(0), size - 1);
        float bilinear = (o.x == 1 ? w.x : 1.0 - w.x) * (o.y == 1 ? w.y : 1.0 - w.y);
        float zk = texelFetch(medium_depth, p, 0).r;
        float closeness = 1.0 / (1.0 + abs(z - zk) / (0.01 * z));
        float wk = bilinear * closeness * closeness + 1e-6;
        sum += texelFetch(medium, p, 0) * wk;
        weight += wk;
    }
    vec4 m = sum / weight;
    out_color = vec4(base * m.a + m.rgb, 1.0);
}
