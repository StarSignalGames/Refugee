#version 450

// Position is homogeneous screen space: pixels are (xyw.x / xyw.z, xyw.y / xyw.z). Keeping
// the weight lets the GPU interpolate uv and color perspective-correctly across quads that
// are rotated in 3D. For flat 2D geometry the weight is 1.
layout(location = 0) in vec3 in_xyw;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in vec4 in_color;

layout(push_constant) uniform Screen {
    vec2 size;                           // render target size in pixels
} screen;

layout(location = 0) out vec2 uv;
layout(location = 1) out vec4 color;

void main() {
    // ndc = pixels / size * 2 - 1, multiplied through by w to stay homogeneous.
    vec2 clip_xy = in_xyw.xy / screen.size * 2.0 - in_xyw.z;
    gl_Position = vec4(clip_xy, 0.0, in_xyw.z);
    uv = in_uv;
    color = in_color;
}
