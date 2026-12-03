#version 450
// Motion pass: each vertex at its position now and at its position last frame. The fragment
// shader takes the difference per pixel, after the perspective divide. It also carries the surface's world normal
// (for the screen-space reflections: see velocity.frag).

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 0) out vec4 v_now;
layout(location = 1) out vec4 v_prev;
layout(location = 2) out vec3 v_normal;

layout(push_constant) uniform Push {
    mat4 now;
    mat4 prev;
    mat4 model;
    vec4 material;  // x: roughness, y: metallic
} pc;

void main() {
    vec4 p = vec4(in_position, 1.0);
    v_now = pc.now * p;
    v_prev = pc.prev * p;
    // The model's rotation (a rigid or uniformly scaled model; normalised in the fragment shader).
    v_normal = mat3(pc.model) * in_normal;
    gl_Position = v_now;
}
