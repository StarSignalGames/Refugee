#version 450
// The horizontal pass of the directional shadow map's blur, reading the light-space depth from a
// multisampled depth image: each texel's samples are warped to EVSM moments (exp(c x), its square,
// with x = 2d - 1) and averaged before the Gaussian. A texel partly covered by an occluder's edge
// then holds that part of it, so edges are placed more precisely than one texel and do not show
// the texel grid as a staircase. The vertical pass (vsm_blur.frag) finishes the blur.
// The viewport covers the whole map, so gl_FragCoord is the texel; taps wrap around the map,
// matching its toroidal (scrolling) layout.

layout(location = 0) out vec2 out_moments;

layout(set = 0, binding = 0) uniform sampler2DMS depth_samples;

layout(push_constant) uniform Push {
    vec2 direction;   // (1, 0): this pass runs along x
    float radius;     // taps on each side of the centre
    float mode;       // unused here
    float exponent;   // EVSM warp exponent
    float resolution; // map edge length, in texels
} pc;

const int SAMPLES = 4; // must match the depth image's sample count

vec2 moments_at(ivec2 texel) {
    int res = int(pc.resolution);
    ivec2 wrapped = ((texel % res) + res) % res;
    vec2 sum = vec2(0.0);
    for (int s = 0; s < SAMPLES; s++) {
        float d = texelFetch(depth_samples, wrapped, s).r;
        float w = exp(pc.exponent * (2.0 * d - 1.0));
        sum += vec2(w, w * w);
    }
    return sum / float(SAMPLES);
}

void main() {
    int r = int(pc.radius);
    float sigma = max(pc.radius * 0.5, 0.5);
    ivec2 centre = ivec2(gl_FragCoord.xy);
    ivec2 step = ivec2(pc.direction);
    vec2 sum = vec2(0.0);
    float total = 0.0;
    for (int k = -16; k <= 16; k++) {
        if (abs(k) > r) continue;
        float weight = exp(-float(k * k) / (2.0 * sigma * sigma));
        sum += moments_at(centre + step * k) * weight;
        total += weight;
    }
    out_moments = sum / total;
}
