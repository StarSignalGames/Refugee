#version 450
// The G-buffer pass of the deferred renderer: each surface's material, written to three targets
// instead of being lit. It reads the same material maps and builds the same normal (from the
// normal map) as mesh_pbr.frag, so the lighting that reads these targets matches the forward path.
// Targets: albedo (rgb: base colour), normal (xyz: world shading normal), material (x: metallic,
// y: roughness, z: occlusion). The depth buffer is written by the rasteriser as usual.

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;

layout(location = 0) out vec4 out_albedo;
layout(location = 1) out vec4 out_normal;
layout(location = 2) out vec4 out_material;
layout(location = 3) out vec4 out_emissive;

layout(set = 0, binding = 0) uniform sampler2D base_color;
layout(set = 0, binding = 1) uniform sampler2D normal_map;
layout(set = 0, binding = 2) uniform sampler2D roughness_map;
layout(set = 0, binding = 3) uniform sampler2D metallic_map;
layout(set = 0, binding = 4) uniform sampler2D occlusion_map;
layout(set = 0, binding = 5) uniform sampler2D emissive_map;
// The material's factors (see MaterialUniform in render3d/mod.rs): each one scales its map, or is the
// value itself when the material has no map for it (surface.z: 1 metallic map, 2 roughness map, 4 skin).
// Skin writes 2 + its thinness (from the map in the emissive slot) to material.a, and gives off no light.
// Hair (surface.z: 8) writes 4 to material.a, and to the emissive target its strands' world direction (xyz, root to tip) and
// highlight shift (w), from the flow map in the emissive slot.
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
    // Hair's cut-off is spread over a range by a fine screen pattern, so thin tips and the hairline fade instead of
    // ending on a hard line.
    bool hair = mf.surface.z >= 8.0;
    float cutoff = pc.material.x;
    if (hair) {
        cutoff *= mix(0.25, 1.05, fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))));
    }
    if (pc.material.y > 0.5 && texture(base_color, v_uv).a * mf.base_color.a < cutoff) {
        discard;
    }
    out_albedo = vec4(texture(base_color, v_uv).rgb * mf.base_color.rgb, 1.0);
    out_emissive = vec4(texture(emissive_map, v_uv).rgb * mf.emissive.rgb, 0.0);
    float roughness = clamp(mf.surface.y * (mod(mf.surface.z, 4.0) >= 2.0 ? texture(roughness_map, v_uv).r : 1.0), 0.045, 1.0);
    float metallic = clamp(mf.surface.x * (mod(mf.surface.z, 2.0) >= 1.0 ? texture(metallic_map, v_uv).r : 1.0), 0.0, 1.0);
    float occlusion = texture(occlusion_map, v_uv).r;

    // The shading normal, as in mesh_pbr.frag: the mesh normal bent by the normal map through a
    // tangent frame from screen-space derivatives.
    vec3 n = normalize(v_normal);
    vec3 map = texture(normal_map, v_uv).xyz * 2.0 - 1.0;
    vec3 dp1 = dFdx(v_world);
    vec3 dp2 = dFdy(v_world);
    vec2 duv1 = dFdx(v_uv);
    vec2 duv2 = dFdy(v_uv);
    vec3 dp2perp = cross(dp2, n);
    vec3 dp1perp = cross(n, dp1);
    vec3 t = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 b = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(max(dot(t, t), dot(b, b)), 1e-12));
    n = normalize(mat3(t * invmax, b * invmax, n) * map);

    out_normal = vec4(n, 1.0);
    out_material = vec4(metallic, roughness, occlusion, 1.0);
    if (hair) {
        vec3 flow = texture(emissive_map, v_uv).rgb;
        vec2 along = flow.rg * 2.0 - 1.0;
        vec3 strand = normalize(t) * along.x + normalize(b) * along.y;
        out_material.a = 4.0;
        out_emissive = vec4(normalize(strand + vec3(0.0, -1e-4, 0.0)), flow.b);
    } else if (mf.surface.z >= 4.0) {
        out_material.a = 2.0 + clamp(texture(emissive_map, v_uv).r, 0.0, 1.0);
        out_emissive = vec4(0.0);
    }
}
