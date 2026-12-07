#version 450
#include "probes_common.glsl"
// The deferred renderer's lighting: one full-screen pass for the ambient term, and one per light.
// It reads the G-buffer (see gbuffer.frag) and rebuilds each pixel's world position from the depth
// buffer, so no per-mesh work is repeated per light. The maths is the same as mesh_pbr.frag's
// ambient and light passes (the functions below are copied from it).
//   params.x: 0 ambient (environment), 1 one light, 2 no lights (the base colour as it is).
// Pixels nothing covered (depth 1) are discarded, so the sky shows through.

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D g_albedo;
layout(set = 0, binding = 1) uniform sampler2D g_normal;
layout(set = 0, binding = 2) uniform sampler2D g_material;
layout(set = 0, binding = 3) uniform sampler2D g_depth;
layout(set = 0, binding = 4) uniform sampler2D g_emissive; // emitted light (the emission map times its factor)

layout(set = 1, binding = 0) uniform samplerCube env_map;
// The world probes (see probes_common.glsl): the light bounced between surfaces.
layout(set = 1, binding = 1) uniform sampler2D world_probes;

layout(set = 2, binding = 0) uniform samplerCube shadow_map;
// The static cube: the distances of the static nodes, drawn once and kept (see the renderer). A point
// is in shadow if either cube says so: the lookup takes the nearer distance.
layout(set = 2, binding = 4) uniform samplerCube static_shadow_map;
layout(set = 2, binding = 1) uniform sampler2D dir_shadow_near;
layout(set = 2, binding = 2) uniform sampler2D dir_shadow_mid;
layout(set = 2, binding = 3) uniform sampler2D dir_shadow_far;
// The clouds' shadows on the world, in the far cascade's window (see cloud_shadow.comp): the share of the sun's light that gets
// through the clouds (white, 1, where there are none).
layout(set = 2, binding = 5) uniform sampler2D cloud_shadow_map;

// The same block as the forward path's push constants. Here `model` is the inverse of the camera's
// view-projection; `view_proj` is unused.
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
} pc;

const float PI = 3.14159265359;
// The clouds' shadow map covers this many times the far cascade's window, about its centre (sky_clouds.rs: CLOUD_SHADOW_SPAN).
const float CLOUD_SPAN = 12.0;

// Output is linear HDR light (no tone curve here): the post effects work on real light values, and the
// tone curve runs once, at the end of the post chain (post_output.frag), with the exposure.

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
// `radius`: the softness of the shadow's edge, as an angle seen from the light, turned into a disk
// radius at this distance. The disk is never narrower than FILTER_TEXELS shadow texels, so a coarse
// map is filtered across its own texels (no steps) but no wider than that: quality changes how
// smooth the edge is, not how much detail it loses. `texel`: one shadow texel's size at distance 1
// (2 / face resolution); the receiver is pushed off its surface by about one texel footprint (more
// at grazing angles) so it does not compare against its own, rasterised, depth.
//
// The sample pattern is turned by a different angle at each pixel (interleaved gradient noise), so
// with few samples the leftover error is fine grain rather than bands.
// How many shadow texels wide (in radius) the soft shadow filter is at least.
const float FILTER_TEXELS = 1.5;

// The bilinear weights of the four texels textureGather returns for direction `d` on a cube map of `res` texels a side (in the
// gather's order: (0, 1), (1, 1), (1, 0), (0, 0) of the 2x2 footprint). The face and its coordinates follow Vulkan's cube map
// selection; the weights are the tap's place between the texel centres, so the lit fraction slides smoothly as the tap moves
// (an equal-weight average jumps a quarter at a time as the tap crosses a texel, which made a long shadow's far edge step).
vec4 gather_weights(vec3 d, float res) {
    vec3 a = abs(d);
    vec2 st;
    float ma;
    if (a.x >= a.y && a.x >= a.z) {
        ma = a.x;
        st = d.x > 0.0 ? vec2(-d.z, -d.y) : vec2(d.z, -d.y);
    } else if (a.y >= a.z) {
        ma = a.y;
        st = d.y > 0.0 ? vec2(d.x, d.z) : vec2(d.x, -d.z);
    } else {
        ma = a.z;
        st = d.z > 0.0 ? vec2(d.x, -d.y) : vec2(-d.x, -d.y);
    }
    vec2 uv = 0.5 * (st / max(ma, 1e-6) + 1.0);
    vec2 f = fract(uv * res - 0.5);
    return vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
}

// One tap of the point light's filter: the lit share of the four texels around the tap, weighted by the tap's place between them.
float point_tap(int i, float n, float disk, float turn, vec3 receiver, vec3 t, vec3 b, vec3 light_pos, float range, float bias, float res) {
    float r = sqrt((float(i) + 0.5) / n) * disk;
    float a = float(i) * 2.39996323 + turn;
    vec3 p = receiver + (t * cos(a) + b * sin(a)) * r;
    vec3 d = p - light_pos;
    float depth = length(d) / max(range, 1e-4);
    vec4 stored = textureGather(shadow_map, d, 0);
    if (pc.cascade_mid.x > 0.5) {
        stored = min(stored, textureGather(static_shadow_map, d, 0));
    }
    return dot(step(vec4(depth - bias), stored), gather_weights(d, res));
}

// Blocker search (percentage-closer soft shadows): the mean distance of the occluders that the
// light's area reaches from the point, or -1 when none does. Sphere lights (cascade_mid.y: radius)
// widen their penumbra by the gap between the surface and the occluder.
float point_blocker(vec3 receiver, vec3 t, vec3 b, vec3 light_pos, float range, float depth, float bias, float search, float turn) {
    float sum = 0.0;
    float hits = 0.0;
    for (int i = 0; i < 16; i++) {
        float r = sqrt((float(i) + 0.5) / 16.0) * search;
        float a = float(i) * 2.39996323 + turn;
        vec3 d = (receiver + (t * cos(a) + b * sin(a)) * r) - light_pos;
        float stored = texture(shadow_map, d).r;
        if (pc.cascade_mid.x > 0.5) {
            stored = min(stored, texture(static_shadow_map, d).r);
        }
        if (stored < depth - bias) {
            sum += stored;
            hits += 1.0;
        }
    }
    return hits > 0.0 ? (sum / hits) * range : -1.0;
}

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

    // The filter's disk lies in the surface. Along the light's direction in the surface (t) a grazing surface is foreshortened
    // in the map by cos_t, so the disk is stretched by 1 / cos_t there: it covers as many shadow texels that way as across (b).
    // Without it a long shadow's far edge (which runs across t) was filtered over a fraction of a texel and stepped as the light
    // moved, while its side edges stayed smooth.
    vec3 along = to_light - n * dot(n, to_light);
    float along_len = length(along);
    vec3 t = along_len > 1e-4 ? along / along_len : normalize(abs(n.y) < 0.99 ? cross(n, vec3(0.0, 1.0, 0.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
    vec3 b = cross(n, t);
    t *= min(1.0 / cos_t, 4.0);
    float disk = max(radius * dist, FILTER_TEXELS * footprint);
    // A sphere light: the penumbra is the light's size seen through the gap to the occluder.
    float light_radius = pc.cascade_mid.y;
    if (light_radius > 0.0) {
        float blocker = point_blocker(receiver, t, b, light_pos, range, dist / max(range, 1e-4), bias, light_radius, 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))));
        if (blocker < 0.0) {
            return 1.0;
        }
        disk = max(disk, (dist - blocker) * light_radius / max(blocker, 1e-3));
    }
    float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    int count = int(samples);
    // Early out: four taps spread over the disk first. When they all agree (every texel lit, or every
    // texel shadowed) the point lies well inside a region, and the full filter would agree too. Only a
    // penumbra, where they disagree, runs the rest.
    if (count >= 8) {
        float lowest = 1.0;
        float highest = 0.0;
        for (int k = 0; k < 4; k++) {
            float v = point_tap((k * count) / 4, samples, disk, turn, receiver, t, b, light_pos, range, bias, 2.0 / max(texel, 1e-6));
            lowest = min(lowest, v);
            highest = max(highest, v);
        }
        if (lowest >= 0.999) return 1.0;
        if (highest <= 0.001) return 0.0;
    }
    float visible = 0.0;
    for (int i = 0; i < 64; i++) {
        if (i >= count) break;
        visible += point_tap(i, samples, disk, turn, receiver, t, b, light_pos, range, bias, 2.0 / max(texel, 1e-6));
    }
    return visible / max(samples, 1.0);
}

// Directional-light shadows: three cascades of raw light-space depth, near to far (see dirshadow.rs).
// A cascade is a window of the light's absolute texel grid: the texel at absolute (x, y) lives at
// storage texel (x, y) wrapped to the map's size. A point's texel is floor(light_xy / texel). The
// nearest cascade that holds the point decides, blending into the next out across a band at its edge.
// Push constants (light pass, directional):
//   near cascade:   camera.w, params.y: window origin (light-space x, y); params.w: window size;
//                   shadow.w: texel size (world units)
//   middle cascade: cascade_mid.xy: window origin; .z: window size; .w: texel size
//   far cascade:    cascade_far, likewise
//   shared:         shadow.x: PCF taps; shadow.y: depth at 0; shadow.z: 1 / depth range
// The lookup filters at read time (percentage-closer): taps in a disk around the point, each compared
// with the depth stored at its own texel. The disk stays inside the window, because the window's edge
// is taken `DIR_MARGIN` texels in (dirshadow.rs MARGIN_TEXELS), so a tap never reads another window
// position's texel.
const float DIR_MARGIN = 4.0;  // texels kept clear of each window's edge
const float DIR_RADIUS = 2.0;  // PCF disk radius, in texels
// The band at a cascade's edge where it blends into the next one out, and the band at the far
// cascade's edge where shadows fade out, as fractions of their windows.
const float CASCADE_BLEND = 0.08;
const float WINDOW_FADE = 0.04;

// Visibility from one cascade. `edge` is how far inside the usable window the point is, as a fraction
// of the window (0 at the margin, negative outside it, where the result is 1).
// One tap of the directional filter: the fraction of the four texels around the tap that are lit.
float dir_tap(sampler2D map, vec2 cell, float res, int i, float count, float turn, float depth, float bias) {
    float r = sqrt((float(i) + 0.5) / count) * DIR_RADIUS;
    float a = float(i) * 2.39996323 + turn;
    vec2 uv = (cell + vec2(cos(a), sin(a)) * r) / res;
    vec4 stored = textureGather(map, uv, 0);
    return dot(step(vec4(depth - bias), stored), vec4(0.25));
}

float cascade_visibility(sampler2D map, vec2 light_xy, float depth, float slope, vec2 origin, float size, float texel, out float edge) {
    edge = min(min((light_xy.x - origin.x) / size, (origin.x + size - light_xy.x) / size),
               min((light_xy.y - origin.y) / size, (origin.y + size - light_xy.y) / size)) - DIR_MARGIN * texel / size;
    if (edge < 0.0) {
        return 1.0;
    }
    int res = int(size / texel + 0.5);
    vec2 cell = light_xy / texel;
    // A texel's depth step, plus the surface's slope over the filter's footprint.
    float bias = texel * (pc.shadow.z + 2.0 * slope);
    // The disk is turned by a different angle at each pixel (interleaved gradient noise), so the
    // leftover error with few taps is fine grain rather than bands.
    float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    int count = max(int(pc.shadow.x + 0.5), 1);
    // Early out, as for the point lights: four spread taps first; a unanimous result is the answer.
    if (count >= 8) {
        float lowest = 1.0;
        float highest = 0.0;
        for (int k = 0; k < 4; k++) {
            float v = dir_tap(map, cell, float(res), (k * count) / 4, float(count), turn, depth, bias);
            lowest = min(lowest, v);
            highest = max(highest, v);
        }
        if (lowest >= 0.999) return 1.0;
        if (highest <= 0.001) return 0.0;
    }
    float visible = 0.0;
    for (int i = 0; i < 64; i++) {
        if (i >= count) break;
        visible += dir_tap(map, cell, float(res), i, float(count), turn, depth, bias);
    }
    return visible / float(count);
}

float dir_shadow_geometry(vec3 frag, vec3 normal, vec3 to_light) {
    // The light's basis: the same construction as the renderer's.
    vec3 forward = -to_light;
    vec3 hint = abs(forward.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 right = normalize(cross(forward, hint));
    vec3 up = cross(right, forward);

    vec2 light_xy = vec2(dot(frag, right), dot(frag, up));
    float depth = clamp((dot(frag, forward) - pc.shadow.y) * pc.shadow.z, 0.0, 1.0);
    // The surface's depth slope across the light, from its normal: a plane with normal n changes
    // depth by -(n . right) / (n . forward) per unit along right (likewise up). Exact per pixel.
    float n_forward = max(abs(dot(normal, forward)), 0.1);
    float tangent = length(vec2(dot(normal, right), dot(normal, up))) / n_forward; // tan of the light's angle
    float slope = tangent * pc.shadow.z;

    // The nearest cascade that holds this point decides, blending into the next one out across a
    // band at its edge (so no cascade's edge shows).
    float near_edge;
    float near = cascade_visibility(dir_shadow_near, light_xy, depth, slope, vec2(pc.camera.w, pc.params.y), pc.params.w, pc.shadow.w, near_edge);
    if (near_edge >= CASCADE_BLEND) {
        return near;
    }
    float mid_edge;
    float mid = cascade_visibility(dir_shadow_mid, light_xy, depth, slope, pc.cascade_mid.xy, pc.cascade_mid.z, pc.cascade_mid.w, mid_edge);
    if (mid_edge < CASCADE_BLEND) {
        float far_edge;
        float far = cascade_visibility(dir_shadow_far, light_xy, depth, slope, pc.cascade_far.xy, pc.cascade_far.z, pc.cascade_far.w, far_edge);
        // Fade out at the far cascade's edge, so the end of the shadow distance does not show.
        far = mix(1.0, far, smoothstep(0.0, WINDOW_FADE, far_edge));
        mid = mid_edge <= 0.0 ? far : mix(far, mid, smoothstep(0.0, CASCADE_BLEND, mid_edge));
    }
    return near_edge <= 0.0 ? mid : mix(mid, near, smoothstep(0.0, CASCADE_BLEND, near_edge));
}

// The sun's visibility: the cascaded shadow maps' (geometry), and the clouds' shadow (read in the far cascade's window, which the
// compute pass of the clouds fills in the same light-plane coordinates). Outside the window there is no cloud shadow.
float dir_shadow_visibility(vec3 frag, vec3 normal, vec3 to_light) {
    float geometry = dir_shadow_geometry(frag, normal, to_light);
    vec3 forward = -to_light;
    vec3 hint = abs(forward.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 right = normalize(cross(forward, hint));
    vec3 up = cross(right, forward);
    vec2 uv = (vec2(dot(frag, right), dot(frag, up)) - pc.cascade_far.xy) / max(pc.cascade_far.z, 1e-4);
    // The clouds' map covers CLOUD_SPAN times the far window, about its centre (see sky_clouds.rs: CLOUD_SHADOW_SPAN).
    vec2 cuv = (uv - 0.5) / CLOUD_SPAN + 0.5;
    float clouds = 1.0;
    if (all(greaterThanEqual(cuv, vec2(0.0))) && all(lessThanEqual(cuv, vec2(1.0)))) {
        clouds = texture(cloud_shadow_map, cuv).r;
    }
    return geometry * clouds;
}

float geometry_schlick(float ndot, float k) {
    return ndot / (ndot * (1.0 - k) + k);
}

vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    return f0 + (1.0 - f0) * pow(1.0 - cos_theta, 5.0);
}

// Skin (material.a 2 + thinness). Light goes into it and comes out nearby, red furthest: the diffuse light wraps past the
// terminator and shadow edges warm; the surface itself reflects weakly (water, not plastic: F0 0.028) in a broad lobe with a
// narrower one in it; and light from behind shows through thin parts (the ears, the nose).
const float SKIN_F0 = 0.028;
// Only a slight wrap: the spread of light under the skin is the scattering pass's (post_skin.frag), which also needs the
// reflection kept apart from it: a skin pixel's alpha holds the brightness of its specular light.
const vec3 SKIN_WRAP = vec3(0.16, 0.07, 0.04);
const vec3 LUMINANCE = vec3(0.2126, 0.7152, 0.0722);
const vec3 SKIN_THROUGH = vec3(0.85, 0.20, 0.09);

float skin_lobe(float ndotv, float ndotl, float ndoth, float roughness) {
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    return distribution_ggx(ndoth, roughness * roughness) * geometry_schlick(ndotv, k) * geometry_schlick(ndotl, k) / max(4.0 * ndotv * ndotl, 1e-4);
}

vec3 skin_light(vec3 albedo, float roughness, vec3 n, vec3 v, vec3 l, float attenuation, out float reflected) {
    float signed_ndotl = dot(n, l);
    float ndotl = max(signed_ndotl, 0.0);
    float ndotv = max(dot(n, v), 1e-4);
    vec3 h = normalize(v + l);
    float ndoth = max(dot(n, h), 0.0);
    float f = SKIN_F0 + (1.0 - SKIN_F0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    float specular = mix(skin_lobe(ndotv, ndotl, ndoth, roughness), skin_lobe(ndotv, ndotl, ndoth, max(roughness * 0.6, 0.1)), 0.15) * f;
    vec3 wrapped = clamp((vec3(signed_ndotl) + SKIN_WRAP) / ((1.0 + SKIN_WRAP) * (1.0 + SKIN_WRAP)), 0.0, 1.0);
    vec3 soft = pow(vec3(attenuation), vec3(0.7, 1.0, 1.15));
    reflected = specular * ndotl * attenuation;
    return (1.0 - f) * albedo / PI * wrapped * soft + vec3(reflected);
}

// Hair (material.a 4): a card or cap stands for many strands, so light is reflected by the strands' direction, not the
// surface's normal (Kajiya-Kay, with Scheuermann's two shifted highlights, after Marschner's model): a pale highlight off the
// strand's surface, and a broader one in the hair's colour from light that went through it, each stretched across the strands
// and moved a different way along them. The shift varies from strand to strand, which breaks the highlights up.
const float HAIR_F0 = 0.045;

float strand_lobe(vec3 strand, vec3 h, float exponent) {
    float along = dot(strand, h);
    float across = sqrt(max(1.0 - along * along, 0.0));
    return smoothstep(-1.0, 0.0, along) * pow(across, exponent) * (exponent + 2.0) / (8.0 * PI);
}

vec3 hair_light(vec3 albedo, float roughness, vec3 n, vec3 v, vec3 l, vec4 strands) {
    vec3 t = normalize(strands.xyz - n * dot(strands.xyz, n));
    float jitter = (strands.w - 0.5) * 0.8;
    float a = max(roughness * roughness, 0.05);
    float exponent = clamp(2.0 / (a * a) - 2.0, 8.0, 160.0);
    vec3 h = normalize(v + l);
    float signed_ndotl = dot(n, l);
    float first = strand_lobe(normalize(t + n * (-0.10 + jitter)), h, exponent * 2.0);
    float second = strand_lobe(normalize(t + n * (0.14 + jitter)), h, exponent * 0.5);
    vec3 tint = sqrt(clamp(albedo, 0.0, 1.0));
    // Strands differ in how much they catch the light, and a dark strand (a root, a gap) catches little.
    float catching = smoothstep(0.2, 0.9, strands.w) * 1.4 + 0.15;
    vec3 specular = (vec3(HAIR_F0 * 0.35 * first) + tint * (0.07 * second)) * catching * smoothstep(-0.15, 0.45, signed_ndotl);
    // Light wraps round the strands: the dark side of the head of hair is soft.
    float wrapped = clamp((signed_ndotl + 0.5) / 2.25, 0.0, 1.0);
    return albedo / PI * wrapped + specular;
}

// The sky as skin sees it: very soft. The environment's average towards each of the axes nearest `d`, weighted by the
// squares of its parts, which changes smoothly over a curved surface (the smallest mip alone shows its facets, and the
// sharper ones drew pale bands of sky across the face).
vec3 soft_environment(vec3 d, float lod) {
    vec3 w = d * d;
    return textureLod(env_map, vec3(d.x < 0.0 ? -1.0 : 1.0, 0.0, 0.0), lod).rgb * w.x
         + textureLod(env_map, vec3(0.0, d.y < 0.0 ? -1.0 : 1.0, 0.0), lod).rgb * w.y
         + textureLod(env_map, vec3(0.0, 0.0, d.z < 0.0 ? -1.0 : 1.0), lod).rgb * w.z;
}
// How much of the open sky skin reflects: little, as most of what is round a face is not sky.
const float SKIN_SKY_REFLECTION = 0.3;

void main() {
    vec2 uv = v_ndc * 0.5 + 0.5;
    float depth = texture(g_depth, uv).r;
    if (depth >= 1.0) {
        discard; // nothing here: the sky shows
    }
    vec3 albedo = texture(g_albedo, uv).rgb;
    vec3 n = normalize(texture(g_normal, uv).xyz);
    vec4 stored_material = texture(g_material, uv);
    vec3 material = stored_material.rgb;
    bool skin = stored_material.a > 1.5 && stored_material.a < 3.5;
    bool hair = stored_material.a > 3.5;
    float thinness = skin ? clamp(stored_material.a - 2.0, 0.0, 1.0) : 0.0;
    float metallic = material.x;
    float roughness = clamp(material.y, 0.045, 1.0);
    float occlusion = material.z;

    // The world position, from the pixel's place on screen and its depth.
    vec4 wp = pc.model * vec4(v_ndc, depth, 1.0);
    vec3 world = wp.xyz / wp.w;
    vec3 v = normalize(pc.camera.xyz - world);
    float ndotv = max(dot(n, v), 1e-4);

    if (pc.params.x > 1.5) {
        out_color = vec4(albedo, 1.0);
        gl_FragDepth = depth;
        return;
    }

    if (pc.params.x < 0.5) {
        // Ambient: the whole environment lights the surface (as mesh_pbr.frag's ambient pass).
        float max_lod = pc.params.z;
        vec3 f0 = mix(vec3(0.04), albedo, metallic);
        vec3 f = f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(1.0 - ndotv, 5.0);
        vec3 kd = (vec3(1.0) - f) * (1.0 - metallic);
        vec3 irradiance = skin ? soft_environment(n, max_lod) : textureLod(env_map, n, max_lod).rgb;
        irradiance += probe_irradiance(world_probes, world, n);
        if (skin) {
            f0 = vec3(SKIN_F0);
            f = f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(1.0 - ndotv, 5.0) * 0.5;
            kd = vec3(1.0) - f;
        }
        vec3 bent = n;
        vec4 strands = texture(g_emissive, uv); // (hair keeps its strands here)
        if (hair) {
            // The environment is reflected about the strand's side that faces the eye, and only weakly.
            vec3 t = normalize(strands.xyz - n * dot(strands.xyz, n));
            bent = normalize(n + normalize(v - t * dot(v, t) + n * 1e-3));
            kd = vec3(1.0);
        }
        vec3 diffuse_ibl = kd * albedo * irradiance;

        vec3 r = reflect(-v, bent);
        vec3 prefiltered = textureLod(env_map, r, roughness * max_lod).rgb;
        vec2 ab = env_brdf_approx(roughness, ndotv);
        vec3 specular_ibl = prefiltered * (f0 * ab.x + ab.y);
        if (skin) {
            specular_ibl = soft_environment(r, max_lod) * (f0 * ab.x + ab.y) * SKIN_SKY_REFLECTION;
        }
        if (hair) {
            // No bright grazing rim, which made hair read as a plastic shell.
            specular_ibl = prefiltered * (0.015 + 0.08 * sqrt(clamp(albedo, 0.0, 1.0)));
        }

        // Emitted light is not lit by the scene: it adds as it is.
        vec3 emitted = hair ? vec3(0.0) : strands.rgb;
        // Skin's creases stay warm (the light that reaches into them is what scattered through).
        vec3 occluded = skin ? pow(vec3(occlusion), vec3(0.65, 1.0, 1.15)) : vec3(occlusion);
        float alpha = skin ? dot(specular_ibl * occluded * pc.params.w, LUMINANCE) : 1.0;
        out_color = vec4(((diffuse_ibl + specular_ibl) * occluded * pc.params.w + emitted), alpha);
        gl_FragDepth = depth;
        return;
    }

    // One light (as mesh_pbr.frag's light pass).
    vec3 l;
    float attenuation = 1.0;
    if (pc.light.w < 0.5) {
        l = normalize(pc.light.xyz);
        if (pc.shadow.x > 0.5) {
            attenuation *= dir_shadow_visibility(world, n, l);
        }
    } else {
        vec3 d = pc.light.xyz - world;
        float dist2 = max(dot(d, d), 0.01);
        float dist = sqrt(dist2);
        l = d / dist;
        // Falloff set by the range alone: full strength at the light, smoothly zero at the range.
        // The intensity (in light_color.a) sets the brightness.
        float ratio = dist / max(pc.params.y, 1e-3);
        float window = clamp(1.0 - ratio * ratio, 0.0, 1.0);
        attenuation = window * window;
        // A spot light (cascade_mid.w 1): masked by its cone, full within the inner angle (cascade_mid.z its cosine),
        // none outside the outer angle (cascade_far.w), along the direction it shines (cascade_far.xyz).
        if (pc.cascade_mid.w > 0.5) {
            attenuation *= smoothstep(pc.cascade_far.w, pc.cascade_mid.z, dot(-l, pc.cascade_far.xyz));
        }
        if (pc.shadow.x > 0.5) {
            attenuation *= shadow_visibility(world, n, pc.light.xyz, pc.params.y, pc.shadow.y, pc.shadow.z, pc.shadow.w);
        }
    }

    if (hair) {
        out_color = vec4(hair_light(albedo, roughness, n, v, l, texture(g_emissive, uv)) * pc.light_color.rgb * pc.light_color.a * attenuation, 1.0);
        return;
    }

    if (skin) {
        vec3 radiance = pc.light_color.rgb * pc.light_color.a;
        float reflected;
        vec3 lit = skin_light(albedo, roughness, n, v, l, attenuation, reflected) * radiance;
        // Through thin skin from behind (the sun only): lit if nothing else stands between, looked up just past the flesh.
        float behind = clamp(-dot(n, l), 0.0, 1.0);
        if (pc.light.w < 0.5 && thinness > 0.02 && behind > 0.0) {
            float open = pc.shadow.x > 0.5 ? dir_shadow_visibility(world + l * 0.02, l, l) : 1.0;
            lit += albedo * SKIN_THROUGH * radiance * (thinness * behind * open * (0.5 / PI));
        }
        out_color = vec4(lit, reflected * dot(radiance, LUMINANCE));
        return;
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
    out_color = vec4(((diffuse + specular) * radiance * ndotl), 1.0);
}
