#version 450
// Subsurface scattering under skin, in screen space, with the normalized diffusion profile (Christensen and Burley 2015):
//   R(r) = (exp(-r/d) + exp(-r/(3d))) / (8 pi d r), d per colour (red light travels furthest).
// The light falling on the skin (the lit colour less its specular light, divided by the skin's colour, so that pores and
// freckles stay sharp) is gathered over a disk around each pixel, with the sample distances drawn from the red profile and
// each colour weighted by how its own profile differs. Samples count by their distance in space, not on screen, and only
// skin gives light, so nothing bleeds across a silhouette or from a nose onto a cheek far behind it.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;      // alpha: a skin pixel's specular light (see deferred.frag)
layout(set = 0, binding = 1) uniform sampler2D albedo;
layout(set = 0, binding = 2) uniform sampler2D material; // alpha above 1.5: skin
layout(set = 0, binding = 3) uniform sampler2D depth;
layout(location = 0) out vec4 out_color;

// params: x pixels per world unit at distance 1, y and z the projection's m22 and m32, w the frame (turns the samples).
// tint: rgb the profile's d per colour in world units; w how much of the scattering shows.
const int SAMPLES = 24;
const float GOLDEN_ANGLE = 2.39996323;

float distance_of(ivec2 p) {
    return pc.params.z / (texelFetch(depth, p, 0).r + pc.params.y);
}

bool is_skin(ivec2 p) {
    float kind = texelFetch(material, p, 0).a;
    return kind > 1.5 && kind < 3.5; // (4 is hair)
}

vec3 irradiance(ivec2 p) {
    vec4 lit = texelFetch(src, p, 0);
    return max(lit.rgb - vec3(lit.a), vec3(0.0)) / max(texelFetch(albedo, p, 0).rgb, vec3(0.02));
}

// The distance within which a share u of the light comes out, for d = 1 (the mixture of exp(-r) and exp(-r/3), 1 to 3).
float sample_radius(float u) {
    float r = -2.4 * log(1.0 - u);
    for (int i = 0; i < 3; i++) {
        float a = 0.25 * exp(-r), b = 0.75 * exp(-r / 3.0);
        r = max(r + (u - 1.0 + a + b) / (-(a + b / 3.0)), 0.0);
    }
    return r;
}

vec3 profile(float r, vec3 d) {
    return (exp(-vec3(r) / d) + exp(-vec3(r) / (3.0 * d))) / d;
}

void main() {
    ivec2 size = textureSize(src, 0);
    ivec2 here = ivec2(gl_FragCoord.xy);
    vec4 lit = texelFetch(src, here, 0);
    out_color = vec4(lit.rgb, 1.0);
    if (!is_skin(here)) {
        return;
    }
    float w = distance_of(here);
    vec3 d = max(pc.tint.rgb, vec3(1e-5));
    float pixels_per_unit = pc.params.x * float(size.y) / max(w, 1e-3);
    // Too small on screen to spread over a pixel: leave it as it is.
    if (d.r * 3.0 * pixels_per_unit < 0.7) {
        return;
    }
    float turn = fract(52.9829189 * fract(dot(gl_FragCoord.xy + pc.params.w * 5.588238, vec2(0.06711056, 0.00583715)))) * 6.2831853;
    vec3 sum = vec3(0.0), weights = vec3(0.0);
    for (int i = 0; i < SAMPLES; i++) {
        float u = (float(i) + 0.5) / float(SAMPLES);
        float r = min(sample_radius(u), 16.0) * d.r;
        float a = turn + float(i) * GOLDEN_ANGLE;
        ivec2 p = here + ivec2(round(vec2(cos(a), sin(a)) * r * pixels_per_unit));
        if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, size)) || !is_skin(p)) {
            continue;
        }
        float apart = length(vec2(r, distance_of(p) - w));
        // How the sample counts against how it was drawn (from the red profile, at its distance on screen).
        vec3 weight = profile(apart, d) / max(profile(r, d).r, 1e-9);
        sum += irradiance(p) * weight;
        weights += weight;
    }
    vec3 here_irradiance = irradiance(here);
    vec3 scattered = mix(here_irradiance, sum / max(weights, vec3(1e-6)), vec3(greaterThan(weights, vec3(1e-5))));
    vec3 diffuse = mix(here_irradiance, scattered, pc.tint.w) * max(texelFetch(albedo, here, 0).rgb, vec3(0.02));
    out_color = vec4(diffuse + vec3(lit.a), 1.0);
}
