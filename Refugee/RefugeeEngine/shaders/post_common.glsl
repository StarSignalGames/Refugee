// Shared by the post-process shaders: the push constants every pass takes.
// screen: 1/width, 1/height, width, height of the target being written.
// params: per pass (see each shader). tint: colour (bloom).
layout(push_constant) uniform PostPush {
    vec4 screen;
    vec4 params;
    vec4 tint;
    // Three rows of a transform (the indirect light's reprojection); most passes ignore them.
    vec4 ext[3];
} pc;
