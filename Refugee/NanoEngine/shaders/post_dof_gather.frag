#version 450
// Depth of field, second step, at half size: a scatter-as-gather on a golden-angle spiral, after
// Dennis Gustafsson, "Bokeh depth of field in a single pass" (2018). Each pixel walks a spiral out
// from itself; a sample counts if its own blur reaches this far, so each blurred pixel spreads
// over the shape of the aperture at its own size, as a lens would (bokeh). A sample behind this
// pixel may not spread more than twice this pixel's blur, so a blurred background does not bleed
// over a sharp foreground.
//
// Bokeh: bright samples weigh more (their light is concentrated, so an out-of-focus highlight
// becomes a bright disc instead of a dim smear), and the aperture can have blades (a polygon
// instead of a circle).
//
// alpha out: how much a blurred foreground covers this pixel (the composite lets it spread over
// sharp pixels behind it).
// params.xy = the full picture's size, params.z = aperture blades (0 or below 3: round).
// tint.xy = near and far planes, tint.z = highlight boost, tint.w = highlight threshold.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D half_picture;
layout(set = 0, binding = 1) uniform sampler2D depth;
layout(location = 0) out vec4 out_color;

const float GOLDEN_ANGLE = 2.39996323;
const float PI = 3.14159265;
// The spiral's step: each turn adds RADIUS_STEP / radius, so samples stay evenly spread.
const float RADIUS_STEP = 0.5;
// The largest blur radius, in half-size pixels (32 full-size pixels).
const float MAX_RADIUS = 16.0;
const int MAX_SAMPLES = 600;

float linear_depth(float d) {
    float near = pc.tint.x;
    float far = pc.tint.y;
    return near * far / (far - d * (far - near));
}

// The aperture's reach in the direction `angle`, as a fraction of its full radius: 1 for a round
// aperture, less between the corners of a polygon with `blades` sides.
float aperture_shape(float angle, float blades) {
    if (blades < 3.0) {
        return 1.0;
    }
    float sector = 2.0 * PI / blades;
    float a = mod(angle, sector) - 0.5 * sector;
    return cos(0.5 * sector) / cos(a);
}

// How much more a sample weighs for being bright (HDR: a highlight is well over 1).
float highlight_weight(vec3 c) {
    float luminance = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return 1.0 + pc.tint.z * max(luminance - pc.tint.w, 0.0);
}

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    ivec2 full = ivec2(pc.params.xy);
    float blades = pc.params.z;
    vec4 centre = texture(half_picture, uv);
    float centre_z = linear_depth(texelFetch(depth, min(ivec2(gl_FragCoord.xy) * 2, full - ivec2(1)), 0).r);
    // The blur radius in half-size pixels: half the diameter, halved again for the half size.
    float centre_size = abs(centre.a) * 0.25;

    float w0 = highlight_weight(centre.rgb);
    vec3 sum = centre.rgb * w0;
    float total = w0;
    float near_cover = 0.0;
    float radius = RADIUS_STEP;
    float angle = 0.0;
    for (int i = 0; i < MAX_SAMPLES && radius < MAX_RADIUS; i++) {
        vec2 tc = uv + vec2(cos(angle), sin(angle)) * pc.screen.xy * radius;
        vec4 s = texture(half_picture, tc);
        ivec2 sp = clamp(ivec2(tc * vec2(full)), ivec2(0), full - ivec2(1));
        float sample_z = linear_depth(texelFetch(depth, sp, 0).r);
        float sample_size = abs(s.a) * 0.25;
        if (sample_z > centre_z) {
            sample_size = clamp(sample_size, 0.0, centre_size * 2.0);
        }
        // Does the sample's aperture-shaped blur reach this pixel? A soft edge of half a pixel.
        float reach = sample_size * aperture_shape(angle + PI, blades);
        float m = smoothstep(radius - 0.5, radius + 0.5, reach);
        float w = m * highlight_weight(s.rgb);
        sum += s.rgb * w;
        total += w;
        // A blurred surface in front of the focus, nearer than this pixel, covering it.
        if (s.a < 0.0 && sample_z < centre_z) {
            near_cover = max(near_cover, m);
        }
        radius += RADIUS_STEP / radius;
        angle += GOLDEN_ANGLE;
    }
    out_color = vec4(sum / total, near_cover);
}
