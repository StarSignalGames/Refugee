#version 450
// Motion pass: where this pixel's surface is now, minus where it was last frame, in UV units
// (NDC runs -1..1, UV 0..1, so a half factor). The second target holds what the screen-space reflections need of the
// surface: its world normal (octahedral, in rg), its roughness (b) and its metallic factor (a), from the material's factors.

layout(location = 0) in vec4 v_now;
layout(location = 1) in vec4 v_prev;
layout(location = 2) in vec3 v_normal;
layout(location = 0) out vec2 out_velocity;
layout(location = 1) out vec4 out_surface;

layout(push_constant) uniform Push {
    mat4 now;
    mat4 prev;
    mat4 model;
    vec4 material;
} pc;

// The unit vector's octahedral encoding in -1..1 (see post_ssr.frag for the decoding).
vec2 oct_encode(vec3 n) {
    n /= (abs(n.x) + abs(n.y) + abs(n.z));
    vec2 e = n.xy;
    if (n.z < 0.0) {
        e = (1.0 - abs(e.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return e;
}

void main() {
    vec2 now = v_now.xy / v_now.w;
    vec2 prev = v_prev.xy / v_prev.w;
    out_velocity = (now - prev) * 0.5;
    // The mesh's normal as it is: the reflections turn it towards the viewer (the winding of the faces says nothing reliable).
    vec3 n = normalize(v_normal);
    out_surface = vec4(oct_encode(n), clamp(pc.material.x, 0.0, 1.0), clamp(pc.material.y, 0.0, 1.0));
}
