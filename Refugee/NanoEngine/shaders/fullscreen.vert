#version 450
// One triangle covering the whole viewport (draw 3 vertices, no vertex buffer). The scissor picks
// the part that is actually drawn.

void main() {
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
