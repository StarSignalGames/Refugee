#version 450
// Motion pass: where this pixel's surface is now, minus where it was last frame, in UV units
// (NDC runs -1..1, UV 0..1, so a half factor).

layout(location = 0) in vec4 v_now;
layout(location = 1) in vec4 v_prev;
layout(location = 0) out vec2 out_velocity;

void main() {
    vec2 now = v_now.xy / v_now.w;
    vec2 prev = v_prev.xy / v_prev.w;
    out_velocity = (now - prev) * 0.5;
}
