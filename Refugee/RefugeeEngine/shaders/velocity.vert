#version 450
// Motion pass: each vertex at its position now and at its position last frame. The fragment
// shader takes the difference per pixel, after the perspective divide.

layout(location = 0) in vec3 in_position;
layout(location = 0) out vec4 v_now;
layout(location = 1) out vec4 v_prev;

layout(push_constant) uniform Push {
    mat4 now;
    mat4 prev;
} pc;

void main() {
    vec4 p = vec4(in_position, 1.0);
    v_now = pc.now * p;
    v_prev = pc.prev * p;
    gl_Position = v_now;
}
