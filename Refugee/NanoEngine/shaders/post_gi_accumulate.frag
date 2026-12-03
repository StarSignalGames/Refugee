#version 450
// Blends this frame's bounced light into the history, reprojected to where the surface was when the
// history was built. The history is used only where the surface there has the same depth (so
// disocclusions and edges do not bring in the wrong surface), and only once it has been built.
// params: x = how much of this frame goes in (the rest is the history), y = 1 when the history is
//         built, z = tan(fov_y / 2), w = aspect.
// tint: x = near plane, y = far plane.
// ext: rows of the transform from this frame's view space to the history's view space.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D current;       // this frame: bounced light (rgb), openness (a)
layout(set = 0, binding = 1) uniform sampler2D history;       // the accumulated history (rgb, a)
layout(set = 0, binding = 2) uniform sampler2D history_depth; // the linear depth of the history (r)
layout(set = 0, binding = 3) uniform sampler2D depth_tex;     // this frame's depth buffer
layout(location = 0) out vec4 out_color;

float linear_depth(float d) {
    float near = pc.tint.x;
    float far = pc.tint.y;
    return near * far / (far - d * (far - near));
}

vec3 view_point(vec2 uv, float z) {
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return vec3(ndc.x * z * pc.params.z * pc.params.w, ndc.y * z * pc.params.z, -z);
}

vec2 screen_of(vec3 p) {
    float z = -p.z;
    vec2 ndc = vec2(p.x / (z * pc.params.z * pc.params.w), p.y / (z * pc.params.z));
    return vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    vec4 now = texture(current, uv);
    if (pc.params.y > 0.5) {
        vec3 p = view_point(uv, linear_depth(texture(depth_tex, uv).r));
        vec3 q = vec3(dot(pc.ext[0].xyz, p) + pc.ext[0].w, dot(pc.ext[1].xyz, p) + pc.ext[1].w, dot(pc.ext[2].xyz, p) + pc.ext[2].w);
        vec2 past = screen_of(q);
        if (all(greaterThanEqual(past, vec2(0.0))) && all(lessThanEqual(past, vec2(1.0)))) {
            float expected = -q.z;
            float stored = texture(history_depth, past).r;
            if (abs(stored - expected) < 0.05 * expected + 0.05) {
                out_color = mix(texture(history, past), now, pc.params.x);
                return;
            }
        }
    }
    out_color = now;
}
