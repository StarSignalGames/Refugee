#version 450
// Static mesh vertex stage, shared by the unlit and PBR pipelines.

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

// One push-constant block for both stages: the vertex stage uses the first 128 bytes, the
// fragment stage the rest.
layout(push_constant) uniform Push {
    mat4 model;
    mat4 view_proj;
    vec4 camera;      // xyz: camera position (fragment)
    vec4 light;       // xyz: direction towards the light, or position; w: 0 directional, 1 point
    vec4 light_color; // rgb: colour x intensity
    vec4 params;      // x: 1 in a light pass, 0 otherwise; y: range; z: env lod; w: ambient strength
    vec4 shadow;      // x: shadow map used; y: PCF samples; z: PCF radius; w: texel size at distance 1
} pc;

layout(location = 0) out vec3 v_world;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;

void main() {
    vec4 world = pc.model * vec4(in_position, 1.0);
    v_world = world.xyz;
    v_normal = mat3(pc.model) * in_normal;
    v_uv = in_uv;
    gl_Position = pc.view_proj * world;
}
