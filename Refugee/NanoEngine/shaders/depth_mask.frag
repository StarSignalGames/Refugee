#version 450
// The depth pass of the directional shadow maps: writes depth, and discards the cut-out parts of
// alpha-masked surfaces (the same test as mesh_pbr.frag), so their shadows have holes too.

layout(location = 2) in vec2 v_uv;

layout(set = 0, binding = 0) uniform sampler2D base_color;
layout(set = 0, binding = 5) uniform sampler2D emissive_map;
// The material's factors (see MaterialUniform in render3d/mod.rs): each one scales its map, or is the
// value itself when the material has no map for it (surface.z: 1 metallic map, 2 roughness map).
layout(set = 0, binding = 6) uniform MaterialFactors {
    vec4 base_color;
    vec4 emissive;
    vec4 surface;
} mf;

layout(push_constant) uniform Push {
    mat4 model;
    mat4 view_proj;
    vec4 camera;
    vec4 light;
    vec4 light_color;
    vec4 params;
    vec4 shadow;
    vec4 cascade_mid; // directional lights: the middle cascade's window origin xy, size, blur sigma
    vec4 cascade_far; // directional lights: the far cascade's, likewise
    vec4 material;    // x: alpha mask cutoff; y: 1 when the surface is an alpha mask
} pc;

void main() {
    // An alpha mask (a cut-out): nothing is drawn where the colour texture is transparent.
    if (pc.material.y > 0.5 && texture(base_color, v_uv).a * mf.base_color.a < pc.material.x) {
        discard;
    }
}
