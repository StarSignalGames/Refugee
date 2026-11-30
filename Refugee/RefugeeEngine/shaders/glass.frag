#version 450
// Glass (a material with transmission): the light that passes through it is kept in proportion to
// its transmission and tint; the Fresnel reflection of the environment is added. Drawn after the
// opaque surfaces, blended over them (see Blend::Glass in render3d/mod.rs). No refraction yet.

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D base_color;
layout(set = 0, binding = 6) uniform MaterialFactors {
    vec4 base_color;
    vec4 emissive;
    vec4 surface;
} mf;
layout(set = 1, binding = 0) uniform samplerCube env_map;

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
    vec4 material;
} pc;

void main() {
    vec3 tint = texture(base_color, v_uv).rgb * mf.base_color.rgb;
    float transmission = mf.surface.w;
    vec3 n = normalize(v_normal);
    vec3 v = normalize(pc.camera.xyz - v_world);
    float ndotv = max(dot(n, v), 1e-4);
    float fresnel = 0.04 + 0.96 * pow(1.0 - ndotv, 5.0);
    float roughness = clamp(mf.surface.y, 0.045, 1.0);
    vec3 reflected = textureLod(env_map, reflect(-v, n), roughness * pc.params.z).rgb * pc.params.w;
    // The source keeps the reflection; the destination is multiplied by the source's alpha.
    float passing = transmission * (tint.r + tint.g + tint.b) / 3.0 * (1.0 - fresnel);
    out_color = vec4(reflected * fresnel, passing);
}
