#version 450
// The camera's motion for pixels with no mesh: the far-plane point under the pixel, in the world,
// projected with last frame's camera.

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec2 out_velocity;

layout(push_constant) uniform Push {
    mat4 inverse_view_proj;
    mat4 prev_view_proj;
} pc;

void main() {
    vec4 world = pc.inverse_view_proj * vec4(v_ndc, 1.0, 1.0);
    world /= world.w;
    vec4 prev = pc.prev_view_proj * world;
    out_velocity = (v_ndc - prev.xy / prev.w) * 0.5;
}
