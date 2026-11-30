#version 450
// Indirect light in screen space: from each pixel, rays go out over the hemisphere of the surface
// there (cosine-weighted). The first surface a ray passes behind (in the depth buffer) contributes its
// lit colour; the rays are averaged. The normal is rebuilt from the depth buffer. Also records
// ambient occlusion: rays that hit something right next to the pixel darken it (alpha = openness).
// Half resolution: the accumulate, blur and combine passes finish it.
// params: x = tan(fov_y / 2), y = aspect, z = longest ray, as a fraction of the pixel's depth,
// w = the frame count (the noise changes with it).
// tint: x = near plane, y = far plane.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1) uniform sampler2D depth_tex;
layout(location = 0) out vec4 out_color;

const int RAYS = 12;
const int STEPS = 8;
const float MAX_RADIANCE = 64.0;

float linear_depth(float d) {
    float near = pc.tint.x;
    float far = pc.tint.y;
    return near * far / (far - d * (far - near));
}

vec3 view_point(vec2 uv, float z) {
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return vec3(ndc.x * z * pc.params.x * pc.params.y, ndc.y * z * pc.params.x, -z);
}

vec3 view_point_at(vec2 uv) {
    return view_point(uv, linear_depth(texture(depth_tex, uv).r));
}

vec2 screen_of(vec3 p) {
    float z = -p.z;
    vec2 ndc = vec2(p.x / (z * pc.params.x * pc.params.y), p.y / (z * pc.params.x));
    return vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    float z0 = linear_depth(texture(depth_tex, uv).r);
    vec3 origin = view_point(uv, z0);

    // The surface normal, from the neighbouring points, facing the camera. A degenerate neighbourhood
    // (a flat or edge-on patch) falls back to facing the camera, rather than dividing by zero.
    vec3 px = view_point_at(uv + vec2(pc.screen.x, 0.0)) - origin;
    vec3 py = view_point_at(uv + vec2(0.0, pc.screen.y)) - origin;
    vec3 facing = cross(px, py);
    vec3 normal = dot(facing, facing) > 1e-16 ? normalize(facing) : normalize(-origin);
    if (dot(normal, -origin) < 0.0) {
        normal = -normal;
    }
    vec3 helper = abs(normal.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(helper, normal));
    vec3 bitangent = cross(normal, tangent);

    float reach = pc.params.z * z0;
    float thickness = 0.05 * z0 + 0.02;
    float jitter = ign(gl_FragCoord.xy + pc.params.w * vec2(13.37, 7.13));
    vec3 sum = vec3(0.0);
    float near_hits = 0.0;
    for (int r = 0; r < RAYS; r++) {
        // Stratified cosine-weighted directions over the hemisphere; the cosine is in the distribution.
        float u1 = (float(r) + jitter) / float(RAYS);
        float u2 = fract(float(r) * 0.618034 + jitter * 0.5);
        float radius = sqrt(u1);
        float phi = 6.2831853 * u2;
        vec3 dir = normalize(tangent * (radius * cos(phi)) + bitangent * (radius * sin(phi)) + normal * sqrt(1.0 - u1));
        for (int s = 1; s <= STEPS; s++) {
            vec3 p = origin + dir * (reach * float(s) / float(STEPS));
            if (-p.z <= 0.0) break;
            vec2 suv = screen_of(p);
            if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0)))) break;
            float surface = linear_depth(texture(depth_tex, suv).r);
            if (-p.z > surface + thickness) {
                sum += min(texture(src, suv).rgb, vec3(MAX_RADIANCE));
                if (s <= 2) {
                    near_hits += 1.0;
                }
                break;
            }
        }
    }
    float openness = 1.0 - near_hits / float(RAYS);
    out_color = vec4(sum / float(RAYS), openness);
}
