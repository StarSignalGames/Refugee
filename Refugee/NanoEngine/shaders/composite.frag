#version 450
// Combines the rasterised picture with the ray traced pass (see raytrace.comp):
//  - a Raytraced hit that is nearer than the rasterised surface replaces that surface;
//  - a RasterizerRT surface (drawn by the rasteriser) gets its traced reflection added, where the
//    traced hit and the rasterised surface are the same surface.
// tint: x = near plane, y = far plane.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;         // the rasterised picture (HDR)
layout(set = 0, binding = 1) uniform sampler2D rt_colour;   // rgb: Raytraced colour; a: view depth or -1
layout(set = 0, binding = 2) uniform sampler2D rt_reflect;  // rgb: reflection on a RasterizerRT surface; a: kind
layout(set = 0, binding = 3) uniform sampler2D scene_depth; // the rasteriser's depth
layout(set = 0, binding = 4) uniform sampler2D coverage;     // the share of each pixel the traced surfaces cover (r)
layout(location = 0) out vec4 out_color;

float linear_depth(float d) {
    float near = pc.tint.x;
    float far = pc.tint.y;
    return near * far / (far - d * (far - near));
}

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    vec3 base = texture(src, uv).rgb;
    float raster_depth = linear_depth(texture(scene_depth, uv).r);
    vec4 traced = texture(rt_colour, uv);
    vec4 reflection = texture(rt_reflect, uv);
    vec3 result = base;
    if (traced.a > 0.0 && reflection.a < 1.5) {
        // A Raytraced object: it replaces the rasterised picture where it is nearer.
        if (traced.a < raster_depth) {
            // Blended by the coverage: an edge of a thin surface shows both, in proportion.
            result = mix(base, traced.rgb, texture(coverage, uv).r);
        }
    }
    if (reflection.a > 1.5) {
        // A RasterizerRT surface: its reflection is added where the rasteriser drew this same surface.
        float tolerance = 0.02 * raster_depth + 0.05;
        if (abs(traced.a - raster_depth) < tolerance) {
            result += reflection.rgb;
        }
    }
    // Debug view (RT_DEBUG_VIEW=1): the traced colour alone; magenta where nothing was traced.
    if (pc.tint.z > 0.5) {
        out_color = vec4(traced.a > 0.0 ? traced.rgb + reflection.rgb : vec3(1.0, 0.0, 1.0), 1.0);
        return;
    }
    out_color = vec4(result, 1.0);
}
