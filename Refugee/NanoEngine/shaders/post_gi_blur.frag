#version 450
// Smooths the indirect light, weighting each neighbour by how close it lies to the centre pixel's
// surface plane (so light does not cross creases or depth edges). Runs at half size.
// With the world probes on (params.x = 1), adds the light the probes give the centre pixel's surface:
// light from off-screen geometry, which the screen trace cannot see (layout in src/render3d/probes.rs).
// params: x = 1 when the probes are used, z = tan(fov_y / 2), w = aspect.
// tint: x = near plane, y = far plane.
// ext: rows of the transform from this frame's view space to the world.

#include "post_common.glsl"
#include "probes_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D gi;
layout(set = 0, binding = 1) uniform sampler2D depth_tex;
layout(set = 0, binding = 2) uniform sampler2D probes; // the baked world probes, read by texel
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

vec3 view_point_at(vec2 uv) {
    return view_point(uv, linear_depth(texture(depth_tex, uv).r));
}

vec3 to_world_point(vec3 p) {
    return vec3(dot(pc.ext[0].xyz, p) + pc.ext[0].w, dot(pc.ext[1].xyz, p) + pc.ext[1].w, dot(pc.ext[2].xyz, p) + pc.ext[2].w);
}

vec3 to_world_dir(vec3 d) {
    return vec3(dot(pc.ext[0].xyz, d), dot(pc.ext[1].xyz, d), dot(pc.ext[2].xyz, d));
}

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    float z0 = linear_depth(texture(depth_tex, uv).r);
    vec3 p0 = view_point(uv, z0);
    vec3 px = view_point_at(uv + vec2(pc.screen.x, 0.0)) - p0;
    vec3 py = view_point_at(uv + vec2(0.0, pc.screen.y)) - p0;
    vec3 facing = cross(px, py);
    vec3 normal = dot(facing, facing) > 1e-16 ? normalize(facing) : normalize(-p0);
    vec4 sum = vec4(0.0);
    float total = 0.0;
    for (int y = -3; y <= 3; y++) {
        for (int x = -3; x <= 3; x++) {
            vec2 suv = uv + vec2(float(x), float(y)) * pc.screen.xy * 3.0;
            vec3 ps = view_point_at(suv);
            // Distance of the neighbour from the centre's plane, relative to the depth.
            float off_plane = abs(dot(normal, ps - p0)) / (0.05 * z0 + 0.02);
            float weight = exp(-off_plane * off_plane) * exp(-float(x * x + y * y) / 8.0);
            sum += texture(gi, suv) * weight;
            total += weight;
        }
    }
    vec4 smoothed = sum / max(total, 1e-4);
    if (pc.params.x > 0.5) {
        vec3 n_world = normalize(to_world_dir(normal));
        vec3 probe_light = probe_irradiance(probes, to_world_point(p0), n_world);
        if (!any(isnan(probe_light)) && !any(isinf(probe_light))) {
            smoothed.rgb += max(probe_light, vec3(0.0));
        }
    }
    out_color = smoothed;
}
