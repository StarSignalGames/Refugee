#version 450
// One direction of the separable Gaussian blur that turns the directional shadow map's depth into
// filtered EVSM moments. Horizontal pass (mode 0): reads light-space depth d and warps each tap to
// (exp(c (2d - 1)), its square) before averaging. Vertical pass (mode 1): reads those moments.
// The viewport covers the whole map, so gl_FragCoord is the texel; taps wrap around the map
// (repeat addressing), matching its toroidal (scrolling) layout.

layout(location = 0) out vec2 out_moments;

layout(set = 0, binding = 0) uniform sampler2D source;

layout(push_constant) uniform Push {
    vec2 direction;   // (1, 0) or (0, 1), in texels
    float radius;     // taps on each side of the centre
    float mode;       // 0: source is depth, 1: source holds moments
    float exponent;   // EVSM warp exponent
    float resolution; // map edge length, in texels
} pc;

vec2 moments_at(vec2 texel) {
    vec2 uv = texel / pc.resolution;
    if (pc.mode < 0.5) {
        float d = texture(source, uv).r;
        float w = exp(pc.exponent * (2.0 * d - 1.0));
        return vec2(w, w * w);
    }
    return texture(source, uv).rg;
}

void main() {
    int r = int(pc.radius);
    float sigma = max(pc.radius * 0.5, 0.5);
    vec2 sum = vec2(0.0);
    float total = 0.0;
    for (int k = -16; k <= 16; k++) {
        if (abs(k) > r) continue;
        float weight = exp(-float(k * k) / (2.0 * sigma * sigma));
        sum += moments_at(gl_FragCoord.xy + pc.direction * float(k)) * weight;
        total += weight;
    }
    out_moments = sum / total;
}
