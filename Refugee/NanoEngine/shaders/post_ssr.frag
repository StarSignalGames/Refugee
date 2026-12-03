#version 450
// Screen-space reflections. For each pixel of a shiny surface (its roughness is below the cutoff), the mirror direction is marched
// through the view-space positions the depth buffer holds; where the ray passes behind a surface (within a thickness) there is a hit,
// refined by a short binary search, and the picture's colour at the hit is added, weighted by the Fresnel reflectance, how smooth the
// surface is, and how far the ray is from the screen's edge and its end.
//
// What the pass knows of the scene is the motion pass's: the depth, and the surface target (the world normal in octahedral form in
// rg, roughness in b, the metallic factor in a, from the materials' factors). A rough surface reflects along a ray turned at random
// inside a cone (the noise differs each frame, so the temporal anti-aliasing after this pass averages it into a blur).
//
// Limits (the usual ones of screen space): only what is on screen can be reflected; a reflection of something behind the surface or
// off the screen's edge fades out, and the light the picture already holds on a surface (the lit pass's own specular) is not
// replaced, only added to.
//
// Inputs: 0 the picture, 1 the depth (the motion pass's), 2 the surface target.
// params: x = intensity, y = the longest ray (view units), z = the thickness (view units), w = steps.
// tint:   x = the roughness above which a surface does not reflect, y = debug (0 none, 1 the reflection alone, 2 the hit's confidence),
//         z = the frame number (the noise), w = the camera's far plane.
// ext:    the rows of the world-to-view rotation, with the view's half-extents at distance 1 and the near plane in the fourth
//         component: ext[0] = (R row 0, tan_x), ext[1] = (R row 1, tan_y), ext[2] = (R row 2, near).

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D picture;
layout(set = 0, binding = 1) uniform sampler2D depth;
layout(set = 0, binding = 2) uniform sampler2D surface;
layout(location = 0) out vec4 out_color;

const float EDGE_FADE = 0.1;
const int REFINE_STEPS = 6;

float near_plane() { return pc.ext[2].w; }
float far_plane() { return pc.tint.w; }

// The depth buffer's value as a distance along the view axis.
float linear_depth(float d) {
    return near_plane() * far_plane() / (far_plane() - d * (far_plane() - near_plane()));
}

// The point under a UV at the distance z, in view space (x right, y up, the camera looking down -z).
vec3 view_position(vec2 uv, float z) {
    vec2 ndc = uv * 2.0 - 1.0;
    return vec3(ndc.x * pc.ext[0].w * z, -ndc.y * pc.ext[1].w * z, -z);
}

// The UV a view-space point projects to.
vec2 project(vec3 q) {
    float z = -q.z;
    vec2 ndc = vec2(q.x / (pc.ext[0].w * z), -q.y / (pc.ext[1].w * z));
    return ndc * 0.5 + 0.5;
}

vec3 oct_decode(vec2 e) {
    vec3 n = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return normalize(n);
}

vec3 to_view(vec3 n) {
    return vec3(dot(pc.ext[0].xyz, n), dot(pc.ext[1].xyz, n), dot(pc.ext[2].xyz, n));
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 size = ivec2(pc.screen.zw);
    vec2 uv = (vec2(p) + 0.5) * pc.screen.xy;
    vec3 base = max(texelFetch(picture, p, 0).rgb, vec3(0.0));
    out_color = vec4(pc.tint.y > 0.5 ? vec3(0.0) : base, 1.0);

    vec4 s = texelFetch(surface, p, 0);
    float roughness = s.b;
    float metallic = s.a;
    float cutoff = max(pc.tint.x, 1e-3);
    float d = texelFetch(depth, p, 0).r;
    if (roughness >= cutoff || d >= 1.0 || pc.params.x <= 0.0) {
        return;
    }

    float z = linear_depth(d);
    vec3 pos = view_position(uv, z);
    vec3 n = to_view(oct_decode(s.rg));
    vec3 v = normalize(pos);
    // The normal as the viewer sees the surface (the stored one is the mesh's, which may face away).
    if (dot(n, v) > 0.0) {
        n = -n;
    }
    vec3 r = reflect(v, n);

    // A rough surface: the ray is turned at random inside a cone around the mirror direction.
    float frame = pc.tint.z;
    float u1 = ign(gl_FragCoord.xy + 5.588238 * frame);
    float u2 = ign(gl_FragCoord.xy + 17.0 + 5.588238 * frame);
    if (roughness > 0.01) {
        vec3 up = abs(r.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 t = normalize(cross(up, r));
        vec3 b = cross(r, t);
        float a = 6.2831853 * u2;
        float spread = roughness * roughness * 1.6 * sqrt(u1);
        vec3 turned = normalize(r + (t * cos(a) + b * sin(a)) * spread);
        r = dot(turned, n) > 0.0 ? turned : r;
    }

    // The march: the steps are spaced quadratically (fine near the surface, where the reflected detail is), shifted by a noise so the
    // steps do not band.
    float steps = max(pc.params.w, 4.0);
    float longest = pc.params.y;
    float jitter = ign(gl_FragCoord.xy + 91.0 + 5.588238 * frame);
    float prev_t = 0.0;
    float hit_t = -1.0;
    for (float i = 0.0; i < 256.0; i += 1.0) {
        if (i >= steps) {
            break;
        }
        float x = (i + jitter) / steps;
        float t = longest * x * x + 0.02;
        vec3 q = pos + r * t;
        if (-q.z < near_plane() || -q.z > far_plane()) {
            break;
        }
        vec2 quv = project(q);
        if (any(lessThan(quv, vec2(0.0))) || any(greaterThan(quv, vec2(1.0)))) {
            break;
        }
        float scene_z = linear_depth(texelFetch(depth, clamp(ivec2(quv * vec2(size)), ivec2(0), size - 1), 0).r);
        float gap = -q.z - scene_z;
        float thick = pc.params.z + (t - prev_t);
        if (gap > 0.0 && gap < thick) {
            // A hit: the exact place, by halving the span between the last step and this one.
            float lo = prev_t;
            float hi = t;
            for (int k = 0; k < REFINE_STEPS; k++) {
                float mid = 0.5 * (lo + hi);
                vec3 m = pos + r * mid;
                vec2 muv = project(m);
                float mz = linear_depth(texelFetch(depth, clamp(ivec2(muv * vec2(size)), ivec2(0), size - 1), 0).r);
                if (-m.z > mz) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            hit_t = hi;
            break;
        }
        prev_t = t;
    }
    if (hit_t < 0.0) {
        if (pc.tint.y > 1.5) {
            out_color = vec4(0.0, 0.0, 0.0, 1.0);
        }
        return;
    }

    vec3 hit = pos + r * hit_t;
    vec2 huv = project(hit);
    ivec2 hp = clamp(ivec2(huv * vec2(size)), ivec2(0), size - 1);
    // A hit on a surface that faces away from the ray (its back) is no reflection.
    vec3 hit_n = to_view(oct_decode(texelFetch(surface, hp, 0).rg));
    if (dot(hit_n, hit) > 0.0) {
        hit_n = -hit_n;
    }
    float facing = smoothstep(0.35, -0.1, dot(hit_n, r));

    vec2 edge = min(huv, 1.0 - huv);
    float screen_fade = smoothstep(0.0, EDGE_FADE, min(edge.x, edge.y));
    float reach_fade = 1.0 - clamp(hit_t / longest, 0.0, 1.0);
    float confidence = screen_fade * reach_fade * facing;

    // The reflectance: dielectrics reflect a little, more at grazing angles; metals reflect their own colour.
    float luma = dot(base, vec3(0.2126, 0.7152, 0.0722));
    vec3 chroma = clamp(base / max(luma, 1e-3), vec3(0.0), vec3(2.0));
    vec3 f0 = mix(vec3(0.04), chroma, metallic);
    float n_dot_v = clamp(dot(n, -v), 0.0, 1.0);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - n_dot_v, 5.0);
    float smoothness = 1.0 - smoothstep(0.0, cutoff, roughness);

    vec3 reflected = max(texelFetch(picture, hp, 0).rgb, vec3(0.0));
    vec3 add = reflected * fresnel * smoothness * confidence * pc.params.x;
    if (pc.tint.y > 1.5) {
        out_color = vec4(vec3(confidence), 1.0);
    } else if (pc.tint.y > 0.5) {
        out_color = vec4(add, 1.0);
    } else {
        out_color = vec4(base + add, 1.0);
    }
}
