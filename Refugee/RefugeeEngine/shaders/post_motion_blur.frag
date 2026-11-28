#version 450
// Motion blur, last step: a layered gather. Each pixel is smeared along the fastest motion near
// it (its neighbour tile's velocity). The taps are split by depth into three layers, each
// accumulated on its own, then composited back to front:
//  - behind: the surfaces behind this pixel. They count only if this pixel is moving (a still
//    pixel keeps its own colour, so a moving object does not smear the still surface).
//  - middle: this pixel's own surface. It counts only if this pixel is moving.
//  - front: the surfaces in front of this pixel, counted by how far their own motion reaches
//    this pixel. They are composited over the rest with an opacity from their coverage, so a
//    moving object covers still pixels in its path, but a still object never covers them.
// params.x = exposure scale (the fraction of a frame's motion the shutter sees), params.yz = full size.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1) uniform sampler2D velocity;
layout(set = 0, binding = 2) uniform sampler2D neighbours;
layout(set = 0, binding = 3) uniform sampler2D depth;
layout(location = 0) out vec4 out_color;

const int TILE = 16;
const int TAPS = 24;
// Taps per pixel: about one every two pixels of blur, between MIN_TAPS and TAPS.
const int MIN_TAPS = 4;
const float MAX_PX = 96.0;
// A moving surface spreads over half its length either side of where it is (the exposure is
// centred on the frame). Its coverage of a pixel at distance o is 1 - 2|o| / length, which averages
// to 1/2 over the taps it covers: so a front layer covering all of the kernel is half the taps' weight.
const float FRONT_FULL = 0.5;
// Pixels moving less than this (in pixels, after the exposure) count as still.
const float STILL_PX = 0.5;
// Depth differences smaller than this are the same surface.
const float SAME_SURFACE = 1e-6;

// Interleaved gradient noise: a per-pixel offset that turns banding into fine grain.
float noise(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
    ivec2 pix = ivec2(gl_FragCoord.xy);
    ivec2 full = ivec2(pc.params.yz);
    vec2 full_f = vec2(full);
    float exposure = pc.params.x;

    vec3 centre = texelFetch(src, pix, 0).rgb;
    vec2 tile_v = texelFetch(neighbours, pix / TILE, 0).rg;
    vec2 dir_px = tile_v * full_f * exposure;
    float len = length(dir_px);
    if (len < STILL_PX) {
        out_color = vec4(centre, 1.0);
        return;
    }
    vec2 dir = dir_px / len;
    len = min(len, MAX_PX);

    float d_c = texelFetch(depth, pix, 0).r;
    float len_c = length(texelFetch(velocity, pix, 0).rg * full_f * exposure);
    bool centre_moving = len_c >= STILL_PX;
    int taps = clamp(int(ceil(len * 0.5)), MIN_TAPS, TAPS);
    float jitter = noise(gl_FragCoord.xy) - 0.5;

    // The middle layer starts with the pixel itself; a still pixel's middle layer is only itself.
    vec3 middle_sum = centre;
    float middle_w = 1.0;
    vec3 behind_sum = vec3(0.0);
    float behind_w = 0.0;
    vec3 front_sum = vec3(0.0);
    float front_w = 0.0;

    for (int i = 0; i < taps; i++) {
        float t = (float(i) + 0.5 + jitter) / float(taps) - 0.5;
        float o = t * len;
        ivec2 sp = clamp(ivec2(floor(gl_FragCoord.xy + dir * o)), ivec2(0), full - ivec2(1));
        vec3 c = texelFetch(src, sp, 0).rgb;
        float len_s = length(texelFetch(velocity, sp, 0).rg * full_f * exposure);
        float d_s = texelFetch(depth, sp, 0).r;
        float cone_s = clamp(1.0 - 2.0 * abs(o) / max(len_s, 1e-3), 0.0, 1.0);
        float cone_c = clamp(1.0 - 2.0 * abs(o) / max(len_c, 1e-3), 0.0, 1.0);

        if (d_s < d_c - SAME_SURFACE) {
            // In front: its own motion decides how much of this pixel it covers.
            front_sum += c * cone_s;
            front_w += cone_s;
        } else if (!centre_moving) {
            // Behind or the same surface, and this pixel is still: nothing to add.
        } else if (d_s > d_c + SAME_SURFACE) {
            // Behind a moving pixel: what the pixel smears over, less where the pixel itself reaches.
            float w = 1.0 - cone_c;
            behind_sum += c * w;
            behind_w += w;
        } else {
            // The same surface as a moving pixel: it blurs along the motion.
            middle_sum += c;
            middle_w += 1.0;
        }
    }

    // Back to front: the behind and middle layers make the background, the front covers it.
    vec3 background = (middle_sum + behind_sum) / (middle_w + behind_w);
    float alpha = clamp(front_w / (FRONT_FULL * float(taps)), 0.0, 1.0);
    vec3 foreground = front_w > 0.0 ? front_sum / front_w : background;
    out_color = vec4(mix(background, foreground, alpha), 1.0);
}
