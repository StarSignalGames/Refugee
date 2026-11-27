#version 450
// Point-light shadow map: each texel stores the distance from the light to the surface seen
// along that direction, divided by the light's range (camera = light position, params.y = range).

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;

layout(location = 0) out vec4 out_distance;

layout(push_constant) uniform Push {
    mat4 model;
    mat4 view_proj;
    vec4 camera;
    vec4 light;
    vec4 light_color;
    vec4 params;
    vec4 shadow;
} pc;

void main() {
    out_distance = vec4(length(v_world - pc.camera.xyz) / max(pc.params.y, 1e-4), 0.0, 0.0, 1.0);
}
