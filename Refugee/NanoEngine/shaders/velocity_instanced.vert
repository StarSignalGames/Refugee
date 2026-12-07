#version 450
#extension GL_GOOGLE_include_directive : require
// Motion pass, for the static meshes the G-buffer's culling found visible (see render3d/gpu_cull.rs): like velocity.vert, with
// each instance's transform now and last frame taken from the instance list through the visible list (see mesh_instanced.vert).

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

struct Instance {
    mat4 model;
    vec4 sphere;
    uvec4 info;
    mat4 prior;
};

layout(std430, set = 0, binding = 0) readonly buffer Instances { Instance instances[]; };
layout(std430, set = 0, binding = 1) readonly buffer Visible { uint visible[]; };

layout(location = 0) out vec4 v_now;
layout(location = 1) out vec4 v_prev;
layout(location = 2) out vec3 v_normal;

#include "wind.glsl"

// The same block as velocity.vert: here `now` and `prev` are the cameras alone (the instance supplies the model), and
// `model` holds the wind's time now and last frame in its first two values.
layout(push_constant) uniform Push {
    mat4 now;
    mat4 prev;
    mat4 model;
    vec4 material;
} pc;

void main() {
    Instance instance = instances[visible[gl_InstanceIndex]];
    vec4 p = vec4(in_position, 1.0);
    vec4 world = instance.model * p;
    vec4 before = instance.prior * p;
    float strength = uintBitsToFloat(instance.info.z);
    if (strength > 0.0) {
        world.xyz += wind_offset(world.xyz, instance.model[3].y, strength, pc.model[0].x);
        before.xyz += wind_offset(before.xyz, instance.prior[3].y, strength, pc.model[0].y);
    }
    v_now = pc.now * world;
    v_prev = pc.prev * before;
    v_normal = mat3(instance.model) * in_normal;
    gl_Position = v_now;
}
