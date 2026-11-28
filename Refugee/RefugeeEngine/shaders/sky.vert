#version 450
// The sky: one triangle covering the viewport (no vertex buffer). It is drawn at the far plane,
// and passes each pixel's normalised device position on, so the fragment stage can find the
// view direction of that pixel.

layout(location = 0) out vec2 v_ndc;

void main() {
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    v_ndc = p * 2.0 - 1.0;
    gl_Position = vec4(v_ndc, 1.0, 1.0);
}
