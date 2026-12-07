#version 450
// Effects (see scene/fx.rs): world-space sprites and ribbons, transformed by the view-projection.

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in vec4 in_color;
layout(location = 3) in vec3 in_data;

layout(location = 0) out vec3 v_world;
layout(location = 1) out vec2 v_uv;
layout(location = 2) out vec4 v_color;
layout(location = 3) out vec3 v_data;

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 camera;     // xyz position, w time (seconds)
    vec4 sun_dir;    // towards the sun
    vec4 sun_color;
    vec4 zenith;
    vec4 horizon;
} pc;

void main() {
    v_world = in_pos;
    v_uv = in_uv;
    v_color = in_color;
    v_data = in_data;
    gl_Position = pc.view_proj * vec4(in_pos, 1.0);
}
