#version 450
// Static mesh vertex stage for instanced draws (the culled G-buffer pass). The instance is found
// through the visible list: gl_InstanceIndex is a visible slot, and the slot holds the index of
// the instance whose transform to use. Outputs match mesh.vert.

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

struct Instance {
    mat4 model;
    vec4 sphere;
    uvec4 info;
};

layout(std430, set = 3, binding = 0) readonly buffer Instances { Instance instances[]; };
layout(std430, set = 3, binding = 1) readonly buffer Visible { uint visible[]; };

// The same block as mesh.vert: `model` is unused here (the instance supplies it).
layout(push_constant) uniform Push {
    mat4 unused;
    mat4 view_proj;
} pc;

layout(location = 0) out vec3 v_world;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;

void main() {
    mat4 model = instances[visible[gl_InstanceIndex]].model;
    vec4 world = model * vec4(in_position, 1.0);
    v_world = world.xyz;
    v_normal = mat3(model) * in_normal;
    v_uv = in_uv;
    gl_Position = pc.view_proj * world;
}
