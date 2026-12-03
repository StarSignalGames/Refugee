#version 450
// Point-light shadow map: each texel stores the distance from the light to the surface seen
// along that direction, divided by the light's range (camera = light position, params.y = range).

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;

layout(location = 0) out vec4 out_distance;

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
    vec4 cascade_mid;
    vec4 cascade_far;
    vec4 material;    // x: alpha mask cutoff; y: 1 when the surface is an alpha mask
} pc;

void main() {
    // An alpha mask (a cut-out): nothing is drawn where the colour texture is transparent.
    if (pc.material.y > 0.5 && texture(base_color, v_uv).a * mf.base_color.a < pc.material.x) {
        discard;
    }
    out_distance = vec4(length(v_world - pc.camera.xyz) / max(pc.params.y, 1e-4), 0.0, 0.0, 1.0);
}
