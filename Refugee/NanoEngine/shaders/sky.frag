#version 450
// The sky: the environment cube map, seen in the direction of each pixel. It is the same map that
// lights the PBR models (see mesh_pbr.frag), so what the background shows is what lights the
// scene. Full resolution (mip 0), and tone-mapped like the lighting, so the two match in brightness.

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 out_color;

// The environment: the same descriptor the lighting uses.
layout(set = 0, binding = 0) uniform samplerCube env_map;

layout(push_constant) uniform Push {
    mat4 inverse_view_proj;
} pc;

// Output is linear HDR light (no tone curve here): the post effects work on real light values, and the
// tone curve runs once, at the end of the post chain (post_output.frag), with the exposure.

void main() {
    // The pixel's ray: from the near plane to the far plane, unprojected.
    vec4 near = pc.inverse_view_proj * vec4(v_ndc, 0.0, 1.0);
    vec4 far = pc.inverse_view_proj * vec4(v_ndc, 1.0, 1.0);
    vec3 dir = normalize(far.xyz / far.w - near.xyz / near.w);
    out_color = vec4((textureLod(env_map, dir, 0.0).rgb), 1.0);
}
