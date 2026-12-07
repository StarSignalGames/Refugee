#version 450
#extension GL_GOOGLE_include_directive : require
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
    mat4 prior;   // the transform last frame (for the motion pass)
};

layout(std430, set = 3, binding = 0) readonly buffer Instances { Instance instances[]; };
layout(std430, set = 3, binding = 1) readonly buffer Visible { uint visible[]; };

#include "wind.glsl"

// The same block as mesh.vert: `model` is not used for the transform here (the instance supplies it); its first value is the
// wind's time.
layout(push_constant) uniform Push {
    mat4 wind;
    mat4 view_proj;
} pc;

layout(location = 0) out vec3 v_world;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;

void main() {
    uint index = visible[gl_InstanceIndex];
    mat4 model = instances[index].model;
    vec4 world = model * vec4(in_position, 1.0);
    float strength = uintBitsToFloat(instances[index].info.z);      // 0: it does not sway
    if (strength > 0.0)
        world.xyz += wind_offset(world.xyz, model[3].y, strength, pc.wind[0].x);
    v_world = world.xyz;
    v_normal = mat3(model) * in_normal;
    v_uv = in_uv;
    gl_Position = pc.view_proj * world;
}
