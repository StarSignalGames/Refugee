#version 450
// Bright pass: keeps what is brighter than the threshold (soft knee), so the bloom only comes
// from light that is over 1.0 in the HDR scene. params.x = threshold, params.y = knee.
//
// With params.w (stability) above 0.5 the pass reads a 4x4 area of the picture in four taps instead of one, weights each tap by
// 1 / (1 + its brightness) (a very bright pixel counts for less: the Karis average) and limits every tap to params.z. A thin bright
// line then adds about the same light wherever it falls on the pixel grid, instead of flaring when it lands on a pixel and fading
// when it does not.

#include "post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D src;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy * pc.screen.xy;
    vec3 c;
    if (pc.params.w > 0.5) {
        // The target is half the size of the source: one source pixel is half a target step.
        vec2 o = pc.screen.xy * 0.5;
        float limit = max(pc.params.z, 1.0);
        vec3 sum = vec3(0.0);
        float total = 0.0;
        for (int i = 0; i < 4; i++) {
            vec2 d = vec2((i & 1) == 0 ? -1.0 : 1.0, (i & 2) == 0 ? -1.0 : 1.0);
            vec3 t = min(texture(src, uv + d * o).rgb, vec3(limit));
            float w = 1.0 / (1.0 + max(max(t.r, t.g), t.b));
            sum += t * w;
            total += w;
        }
        c = sum / total;
    } else {
        c = texture(src, uv).rgb;
    }
    float lum = max(max(c.r, c.g), c.b);
    float threshold = pc.params.x;
    float knee = max(pc.params.y, 1e-4);
    float soft = clamp(lum - threshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee);
    float contribution = max(lum - threshold, soft) / max(lum, 1e-4);
    out_color = vec4(c * contribution, 1.0);
}
