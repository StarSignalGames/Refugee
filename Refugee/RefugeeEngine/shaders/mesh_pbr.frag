#version 450
// PBR (metallic-roughness, GGX). Two uses, chosen by push constant params.x:
//  - ambient pass (params.x = 0): a low constant fill from the base colour, opaque.
//  - light pass (params.x = 1): one light's direct lighting, added to the frame (additive blend).
// Colour textures are sRGB (decoded by the hardware when sampled); the other maps are linear.

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D base_color;
layout(set = 0, binding = 1) uniform sampler2D normal_map;
layout(set = 0, binding = 2) uniform sampler2D roughness_map;
layout(set = 0, binding = 3) uniform sampler2D metallic_map;
layout(set = 0, binding = 4) uniform sampler2D occlusion_map;

// The environment: a cube map, sampled with its mip chain (blurred for rough surfaces).
layout(set = 1, binding = 0) uniform samplerCube env_map;

// The light's shadow map (point lights): distance to the nearest surface, divided by the range.
layout(set = 2, binding = 0) uniform samplerCube shadow_map;
// The static cube: the distances of the static nodes, drawn once and kept (see the renderer). A point
// is in shadow if either cube says so: the lookup takes the nearer distance.
layout(set = 2, binding = 4) uniform samplerCube static_shadow_map;
// The light's shadow maps (directional lights): three cascades, near to far, each holding blurred
// EVSM moments (exp(c d), exp(c d)^2) of the light-space depth d over a square window that scrolls
// with the camera. Addressed toroidally (repeat): texel = light-space position / texel size, wrapped.
layout(set = 2, binding = 1) uniform sampler2D dir_shadow_near;
layout(set = 2, binding = 2) uniform sampler2D dir_shadow_mid;
layout(set = 2, binding = 3) uniform sampler2D dir_shadow_far;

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
} pc;

const float PI = 3.14159265359;

// Tone curve (extended Reinhard, white point 4): soft shoulder for bright values, so highlights
// roll off instead of clipping. Applied to each pass's contribution; the passes add up on screen.
const float WHITE_POINT = 4.0;
vec3 tonemap(vec3 x) {
    return x * (1.0 + x / (WHITE_POINT * WHITE_POINT)) / (1.0 + x);
}

float distribution_ggx(float ndoth, float a) {
    float a2 = a * a;
    float d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

// Environment BRDF (Karis's analytic fit): the scale and bias applied to the reflection colour
// for a given roughness and view angle.
vec2 env_brdf_approx(float roughness, float ndotv) {
    const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    return vec2(-1.04, 1.04) * a004 + r.zw;
}

// Soft shadow for a point light (PCF). The shadow map stores, per direction from the light, the
// distance to the nearest surface divided by the range.
//
// The samples lie on a disk on the receiving surface (a Vogel spiral, evenly spread), each one
// compared with the stored distance along its own direction against its own distance. Comparing
// every sample against the centre pixel's distance instead would make a surface seen at a grazing
// angle shadow itself (its neighbours are nearer the light or further from it).
//
// `radius`: filter radius as an angle seen from the light, turned into a disk radius at this
// distance. `texel`: one shadow texel's size at distance 1 (2 / face resolution); the receiver is
// pushed off its surface by about one texel footprint (more at grazing angles) so it does not
// compare against its own, rasterised, depth.
float shadow_visibility(vec3 frag, vec3 normal, vec3 light_pos, float range, float samples, float radius, float texel) {
    vec3 to_frag = frag - light_pos;
    float dist = length(to_frag);
    vec3 to_light = -to_frag / max(dist, 1e-4);
    // Two-sided: use the side of the surface that faces the light.
    vec3 n = dot(normal, to_light) < 0.0 ? -normal : normal;
    float cos_t = clamp(dot(n, to_light), 0.05, 1.0);
    float footprint = texel * dist;
    // Slope-scaled normal offset: a texel covers more of the surface at grazing angles.
    vec3 receiver = frag + n * footprint * min(1.0 / cos_t, 4.0);
    float bias = footprint * 0.5 / max(range, 1e-4);

    vec3 t = normalize(abs(n.y) < 0.99 ? cross(n, vec3(0.0, 1.0, 0.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
    vec3 b = cross(n, t);
    float disk = radius * dist;
    float visible = 0.0;
    int count = int(samples);
    for (int i = 0; i < 64; i++) {
        if (i >= count) break;
        float r = sqrt((float(i) + 0.5) / samples) * disk;
        float a = float(i) * 2.39996323;
        vec3 p = receiver + (t * cos(a) + b * sin(a)) * r;
        vec3 d = p - light_pos;
        float depth = length(d) / max(range, 1e-4);
        // The static map is read only when this light's static nodes are in it (cascade_mid.x).
        float stored = texture(shadow_map, d).r;
        if (pc.cascade_mid.x > 0.5) {
            stored = min(stored, texture(static_shadow_map, d).r);
        }
        visible += (depth - bias <= stored) ? 1.0 : 0.0;
    }
    return visible / max(samples, 1.0);
}

// Directional-light shadows: three cascades of scrolling EVSM maps, near to far. The nearer, the
// smaller the window and the sharper the texels; the far one reaches the whole shadow distance.
// Push constants (light pass, directional):
//   near cascade:   camera.w, params.y: window origin (light-space x, y); params.w: window size;
//                   shadow.w: blur sigma (world units)
//   middle cascade: cascade_mid.xy: window origin; .z: window size; .w: blur sigma
//   far cascade:    cascade_far, likewise
//   shared:         shadow.y: depth at 0; shadow.z: 1 / depth range
const float EVSM_EXPONENT = 40.0;           // must match the renderer (32-bit moments)
const float EVSM_DEPTH_TOLERANCE = 0.00015; // minimum variance, as a light-space depth spread
// How Chebyshev's bound becomes visibility: points at least half covered by the occluder (bound
// 0.5 or less) are fully dark, and the soft edge lies entirely outside them. So the dark core is
// the occluder's exact shadow at every quality, and a wider blur (lower quality) only widens the
// soft fringe outward: the shadow never shrinks. It also cuts light bleeding where shadows overlap.
const float EVSM_DARK_BOUND = 0.5;
// The band at a cascade's edge where it blends into the next one out, and the band at the far
// cascade's edge where shadows fade out, as fractions of their windows.
const float CASCADE_BLEND = 0.08;
const float WINDOW_FADE = 0.04;

// Visibility from one cascade. `edge` is set to how far inside the window the point is (0 at its
// border, 0.5 at its centre; negative outside, where the result is 1).
// `widen`: how much wider than the map's blur to filter, in blurs: more for surfaces seen edge-on
// by the light, where each texel step of an occluder's edge is stretched into a long streak.
float cascade_visibility(sampler2D map, vec2 light_xy, float depth, float slope, float widen, vec2 origin, float size, float sigma, out float edge) {
    vec2 local = (light_xy - origin) / size;
    edge = min(min(local.x, 1.0 - local.x), min(local.y, 1.0 - local.y));
    if (edge < 0.0) {
        return 1.0;
    }
    // Receiver-plane correction: the map is blurred, so for a surface sloping away from the light
    // it holds the average of exp(c d) over the blur, larger than this point's own value. A
    // Gaussian blur of exp(a x) along a ramp of slope g raises its mean by exp(0.5 (a g sigma)^2),
    // with a = 2c; raising this point's value by the same factor makes a sloped surface compare
    // like a flat one, so shadow edges stay put whatever the blur width. Capped, for surfaces seen
    // almost edge-on (which the light barely reaches anyway).
    // Slope-scaled filtering: average the moments over four taps around the point (averaging
    // moments is exact for variance maps), reaching `widen` blurs. It adds to the blur the
    // receiver correction allows for: a Gaussian of sigma, then +/- reach/2 on each axis.
    float reach = widen * sigma;
    float spread = 2.0 * EVSM_EXPONENT * slope * sqrt(sigma * sigma + 0.25 * reach * reach);
    float lift = min(0.5 * spread * spread, 2.0);
    float warped = exp(EVSM_EXPONENT * (2.0 * depth - 1.0) + lift);
    vec2 uv = light_xy / size;
    vec2 moments;
    if (reach > 0.0) {
        vec2 o = vec2(0.5 * reach / size);
        moments = 0.25 * (texture(map, uv + o).rg + texture(map, uv - o).rg
                        + texture(map, uv + vec2(o.x, -o.y)).rg + texture(map, uv + vec2(-o.x, o.y)).rg);
    } else {
        moments = texture(map, uv).rg;
    }
    if (warped <= moments.x) {
        return 1.0;
    }
    // Chebyshev's upper bound on the lit fraction.
    float rate = 2.0 * EVSM_EXPONENT * warped; // d(warped) / d(depth)
    float min_variance = rate * EVSM_DEPTH_TOLERANCE;
    float variance = max(moments.y - moments.x * moments.x, min_variance * min_variance);
    float diff = warped - moments.x;
    float p_max = variance / (variance + diff * diff);
    return clamp((p_max - EVSM_DARK_BOUND) / (1.0 - EVSM_DARK_BOUND), 0.0, 1.0);
}

float dir_shadow_visibility(vec3 frag, vec3 normal, vec3 to_light) {
    // The light's basis: the same construction as the renderer's.
    vec3 forward = -to_light;
    vec3 hint = abs(forward.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 right = normalize(cross(forward, hint));
    vec3 up = cross(right, forward);

    // No normal offset: it would move the lookup by a texel-sized amount, and so move the shadow
    // differently at each quality. The blurred moments keep flat receivers lit, and the minimum
    // variance absorbs what is left.
    vec2 light_xy = vec2(dot(frag, right), dot(frag, up));
    float depth = clamp((dot(frag, forward) - pc.shadow.y) * pc.shadow.z, 0.0, 1.0);
    // The surface's depth slope across the light, from its normal: a plane with normal n changes
    // depth by -(n . right) / (n . forward) per unit along right (likewise up). Exact per pixel,
    // unlike screen-space derivatives, which go wrong in 2x2 blocks at a mesh's edges.
    float n_forward = max(abs(dot(normal, forward)), 0.1);
    float tangent = length(vec2(dot(normal, right), dot(normal, up))) / n_forward; // tan of the light's angle
    float slope = tangent * pc.shadow.z;
    // Filter wider on surfaces the light grazes (past 45 degrees off their normal), a little: enough
    // to smooth the stair-steps of a shadow edge stretched across them, not so much that thin
    // occluders' shadows fade away.
    float widen = clamp(tangent - 1.0, 0.0, 1.5);

    // The nearest cascade that holds this point decides, blending into the next one out across a
    // band at its edge (so no cascade's edge shows).
    float near_edge;
    float near = cascade_visibility(dir_shadow_near, light_xy, depth, slope, widen, vec2(pc.camera.w, pc.params.y), pc.params.w, pc.shadow.w, near_edge);
    if (near_edge >= CASCADE_BLEND) {
        return near;
    }
    float mid_edge;
    float mid = cascade_visibility(dir_shadow_mid, light_xy, depth, slope, widen, pc.cascade_mid.xy, pc.cascade_mid.z, pc.cascade_mid.w, mid_edge);
    if (mid_edge < CASCADE_BLEND) {
        float far_edge;
        float far = cascade_visibility(dir_shadow_far, light_xy, depth, slope, widen, pc.cascade_far.xy, pc.cascade_far.z, pc.cascade_far.w, far_edge);
        // Fade out at the far cascade's edge, so the end of the shadow distance does not show.
        far = mix(1.0, far, smoothstep(0.0, WINDOW_FADE, far_edge));
        mid = mid_edge <= 0.0 ? far : mix(far, mid, smoothstep(0.0, CASCADE_BLEND, mid_edge));
    }
    return near_edge <= 0.0 ? mid : mix(mid, near, smoothstep(0.0, CASCADE_BLEND, near_edge));
}

float geometry_schlick(float ndot, float k) {
    return ndot / (ndot * (1.0 - k) + k);
}

vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    return f0 + (1.0 - f0) * pow(1.0 - cos_theta, 5.0);
}

void main() {
    vec3 albedo = texture(base_color, v_uv).rgb;
    float roughness = clamp(texture(roughness_map, v_uv).r, 0.045, 1.0);
    float metallic = clamp(texture(metallic_map, v_uv).r, 0.0, 1.0);
    float occlusion = texture(occlusion_map, v_uv).r;

    // Shading normal: the mesh normal, bent by the normal map through a tangent frame built from
    // screen-space derivatives (so the mesh needs no tangents).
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

    vec3 v = normalize(pc.camera.xyz - v_world);
    float ndotv = max(dot(n, v), 1e-4);

    if (pc.params.x < 0.5) {
        // Ambient pass: the whole environment lights the surface. Diffuse uses the most blurred
        // mip as the irradiance; the specular reflection uses a mip that grows with roughness.
        float max_lod = pc.params.z;
        vec3 f0 = mix(vec3(0.04), albedo, metallic);
        vec3 f = f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(1.0 - ndotv, 5.0);
        vec3 kd = (vec3(1.0) - f) * (1.0 - metallic);
        vec3 irradiance = textureLod(env_map, n, max_lod).rgb;
        vec3 diffuse_ibl = kd * albedo * irradiance;

        vec3 r = reflect(-v, n);
        vec3 prefiltered = textureLod(env_map, r, roughness * max_lod).rgb;
        vec2 ab = env_brdf_approx(roughness, ndotv);
        vec3 specular_ibl = prefiltered * (f0 * ab.x + ab.y);

        // params.w: ambient strength (0 leaves only the lights).
        out_color = vec4(tonemap((diffuse_ibl + specular_ibl) * occlusion * pc.params.w), 1.0);
        return;
    }

    vec3 l;
    float attenuation = 1.0;
    if (pc.light.w < 0.5) {
        l = normalize(pc.light.xyz);
        if (pc.shadow.x > 0.5) {
            attenuation *= dir_shadow_visibility(v_world, normalize(v_normal), l);
        }
    } else {
        vec3 d = pc.light.xyz - v_world;
        float dist2 = max(dot(d, d), 0.01);
        float dist = sqrt(dist2);
        l = d / dist;
        // Inverse-square falloff, faded smoothly to zero at the light's range.
        // Falloff set by the range alone: full strength at the light, smoothly zero at the range.
        // The intensity (in light_color.a) sets the brightness.
        float ratio = dist / max(pc.params.y, 1e-3);
        float window = clamp(1.0 - ratio * ratio, 0.0, 1.0);
        attenuation = window * window;
        if (pc.shadow.x > 0.5) {
            // The geometric normal (not the normal map): the offsets must follow the real surface.
            attenuation *= shadow_visibility(v_world, normalize(v_normal), pc.light.xyz, pc.params.y, pc.shadow.y, pc.shadow.z, pc.shadow.w);
        }
    }

    vec3 h = normalize(v + l);
    float ndotl = max(dot(n, l), 0.0);
    float ndoth = max(dot(n, h), 0.0);
    float vdoth = max(dot(v, h), 0.0);

    float a = roughness * roughness;
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    vec3 f = fresnel_schlick(vdoth, f0);
    float d = distribution_ggx(ndoth, a);
    float g = geometry_schlick(ndotv, k) * geometry_schlick(ndotl, k);
    vec3 specular = d * g * f / max(4.0 * ndotv * ndotl, 1e-4);
    vec3 kd = (vec3(1.0) - f) * (1.0 - metallic);
    vec3 diffuse = kd * albedo / PI;

    vec3 radiance = pc.light_color.rgb * pc.light_color.a * attenuation;
    out_color = vec4(tonemap((diffuse + specular) * radiance * ndotl), 1.0);
}
