#version 450

// Draws a video frame stored as three separate 8-bit planes (Y, U, V; 4:2:0 so U and V are
// half size). The YUV -> RGB conversion happens here on the GPU, so the CPU never has to
// convert pixels: decoded frames are uploaded exactly as the decoder produced them.

layout(set = 0, binding = 0) uniform sampler2D tex_y;
layout(set = 0, binding = 1) uniform sampler2D tex_u;
layout(set = 0, binding = 2) uniform sampler2D tex_v;

// rgb = M * (yuv - offset). Three matrix rows and the offset, as vec4s. The values bake in
// the colour standard (BT.601 / 709 / 2020) and the range (limited / full).
layout(push_constant) uniform Conversion {
    layout(offset = 16) vec4 row0;
    vec4 row1;
    vec4 row2;
    vec4 offset;
} conv;

layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 color;

layout(location = 0) out vec4 out_color;

// Video is gamma encoded; the framebuffer is sRGB and expects linear values from the shader
// (it encodes on write), so decode first or the picture comes out washed out.
vec3 to_linear(vec3 c) {
    vec3 low = c / 12.92;
    vec3 high = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(low, high, step(vec3(0.04045), c));
}

void main() {
    vec3 yuv = vec3(texture(tex_y, uv).r, texture(tex_u, uv).r, texture(tex_v, uv).r) - conv.offset.xyz;
    vec3 rgb = vec3(dot(conv.row0.xyz, yuv), dot(conv.row1.xyz, yuv), dot(conv.row2.xyz, yuv));
    out_color = vec4(to_linear(clamp(rgb, 0.0, 1.0)), 1.0) * color;
}
