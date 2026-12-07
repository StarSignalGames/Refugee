#version 450
// Effects: the stream of a waterfall, mist, foam, droplets, splashes, glints of sun and lens flares. The output is
// premultiplied: rgb already holds the opacity, alpha is how much of what is behind is kept (blend ONE, ONE_MINUS_SRC_ALPHA),
// so a flare (alpha 1: all kept) is simply added.

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec2 v_uv;
layout(location = 2) in vec4 v_color;
layout(location = 3) in vec3 v_data;

layout(location = 0) out vec4 out_color;

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 camera;
    vec4 sun_dir;
    vec4 sun_color;
    vec4 zenith;
    vec4 horizon;
} pc;

float hash(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

float fbm(vec2 p) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 4; i++) {
        s += a * vnoise(p);
        p = p * 2.03 + 17.0;
        a *= 0.5;
    }
    return s;
}

void main() {
    float k = v_data.x;
    float time = pc.camera.w;
    vec3 view = normalize(pc.camera.xyz - v_world);
    // The light a cloud of water is in: the sky all around, and the sun scattered forwards through it.
    float forward = pow(max(dot(-view, pc.sun_dir.xyz), 0.0), 4.0);
    vec3 sky_light = mix(pc.horizon.rgb, pc.zenith.rgb, 0.45);
    vec3 lit = sky_light * 0.9 + pc.sun_color.rgb * (0.08 + 0.5 * forward);

    vec3 rgb = vec3(0.0);
    float a = 0.0;
    bool additive = false;

    if (k < 0.5) {
        // STREAM: uv.x across (0..1), uv.y metres down. Water runs in long threads that quicken as it falls and break up
        // into white towards the foot.
        float speed = v_data.y, foam = v_data.z;
        float x = v_uv.x;
        float fall = v_uv.y - time * speed * 0.55;
        float wob = fbm(vec2(x * 3.0, fall * 0.08)) - 0.5;
        float threads = fbm(vec2(x * 22.0 + wob * 6.0, fall * 0.22));
        float fine = fbm(vec2(x * 60.0 + 3.0, fall * 0.9 + threads * 2.0));
        float body = clamp(threads * 1.2 + fine * 0.4, 0.0, 1.0);
        float edge = smoothstep(0.0, 0.14 + 0.1 * fine, x) * smoothstep(1.0, 0.86 - 0.1 * fine, x);
        // Churning: bright sheets that rush down.
        float sheet = smoothstep(0.55, 0.95, fbm(vec2(x * 9.0, fall * 0.12 + 5.0)) + foam * 0.45);
        float white = clamp(foam * 0.8 + sheet * 0.7 + fine * 0.25, 0.0, 1.0);
        vec3 deep = vec3(0.25, 0.62, 0.82);
        vec3 water = mix(deep, vec3(1.0), white * (0.5 + 0.5 * body)) * (0.55 + 0.6 * lit);
        // The sun glints on the faces of the stream.
        water += pc.sun_color.rgb * 0.05 * pow(fine, 3.0);
        a = edge * (0.55 + 0.4 * body + 0.25 * white);
        a = clamp(a, 0.0, 0.96);
        rgb = water * a;
    } else if (k < 1.5 || (k > 3.5 && k < 4.5)) {
        // MIST (1) and SPLASH (4): a soft, ragged cloud.
        float seed = v_data.y;
        float r = length(v_uv);
        float n = fbm(v_uv * 2.2 + seed * 31.0 + time * 0.12);
        float body = smoothstep(1.0, 0.1, r) * (0.45 + 0.9 * n);
        a = clamp(body * v_color.a, 0.0, 1.0);
        vec3 col = mix(vec3(0.85, 0.93, 1.0), lit, 0.55);
        if (k > 3.5) col = mix(col, vec3(1.0), 0.5) * 1.15;
        rgb = col * a;
    } else if (k < 2.5) {
        // FOAM: churned water on the pool where a fall lands. uv in -1..1 on the water's surface.
        float r = length(v_uv);
        float t = v_data.y;
        float swirl = fbm(v_uv * 6.0 + vec2(t * 0.35, -t * 0.5));
        float rings = fbm(v_uv * 14.0 - vec2(0.0, t * 0.9));
        float body = smoothstep(1.0, 0.25, r) * smoothstep(0.1, 0.5, swirl + 0.35 * (1.0 - r));
        a = clamp(body * (0.55 + 0.5 * rings), 0.0, 0.92);
        rgb = mix(vec3(0.75, 0.9, 1.0), vec3(1.0), rings) * (0.6 + 0.5 * lit) * a;
    } else if (k < 3.5) {
        // DROPLET: a bright streak, soft across and fading at both ends.
        float across = 1.0 - v_uv.x * v_uv.x;
        float along = 1.0 - pow(abs(v_uv.y), 3.0);
        a = clamp(across * along * v_color.a, 0.0, 1.0);
        rgb = mix(vec3(0.8, 0.92, 1.0), pc.sun_color.rgb * 0.4, 0.15) * a * 1.3;
    } else if (k > 8.5) {
        // STREAK: a long horizontal bloom through the title: a hot thin line fading to its ends over a soft wide glow (added).
        float along = abs(v_uv.x), across = abs(v_uv.y);
        float line = exp(-across * 14.0) * (1.0 - smoothstep(0.55, 1.0, along)) * (0.35 + 0.65 * exp(-along * 3.0));
        float glow = exp(-across * across * 5.0) * exp(-along * along * 6.0) * 0.3;
        float flick = 0.92 + 0.08 * sin(time * 1.3 + along * 4.0);
        rgb = v_color.rgb * (line * 1.5 + glow) * v_color.a * flick;
        additive = true;
    } else if (k > 7.5) {
        // ATMOSPHERE: the air of a world seen from far off. r = 1 at the sprite's edge; the world's limb is at `share`.
        float share = v_data.z;
        float r = length(v_uv);
        float phase = v_data.y * 6.2831853;
        float ang = atan(v_uv.y, v_uv.x);
        float x = r / share;                                    // 1 at the limb
        // The limb: air seen edge-on is thickest, so the glow climbs towards it on the world and falls away outside it.
        float on_world = smoothstep(0.55, 1.0, x) * step(x, 1.0);
        float limb = pow(clamp(x, 0.0, 1.0), 9.0);
        float outside = exp(-(x - 1.0) * 11.0) * step(1.0, x) * (1.0 - smoothstep(1.0, 1.0 / share, x));
        // Slow weather in the air: bands that drift round the world and swell and fade on whole turns of the loop.
        float drift = 0.5 + 0.5 * sin(ang * 5.0 + phase) * sin(ang * 3.0 - 2.0 * phase + 1.3);
        float shimmer = 0.8 + 0.2 * drift;
        float lit = 0.5 + 0.5 * cos(ang - v_color.a);           // the sun's side is brighter (v_color.a is its angle)
        float glow = (on_world * (0.02 + 0.7 * limb) + outside * 0.9) * shimmer * (0.45 + 0.9 * lit);
        // The air is only bright on the side of the key light; elsewhere it fades with the world.
        int fade_mode = int(round((v_data.x - 8.0) * 10.0));
        vec3 key = fade_mode == 1 ? normalize(vec3(0.80, 0.42, 0.22)) : normalize(vec3(cos(v_color.a), sin(v_color.a), 0.25));
        if (fade_mode > 0) {
            glow *= mix(0.1, 1.0, smoothstep(-0.3, 0.8, dot(normalize(v_uv + 1e-5), normalize(key.xy))));
        }
        rgb = v_color.rgb * vec3(0.4, 0.65, 1.0) * glow;
        // The world's shadowed side melts into the sky: only a crescent on the side of the key light stays solid. The
        // sprite is laid over the world, so a cross-fade to the sky's own colour hides what is under it.
        float cover = 0.0;
        if (fade_mode > 0 && x < 1.05) {
            vec2 flat_xy = v_uv / share;
            vec3 n = vec3(flat_xy, sqrt(max(1.0 - min(dot(flat_xy, flat_xy), 1.0), 0.0)));
            float lit_side = dot(n, key);
            cover = (1.0 - smoothstep(0.50, 0.90, lit_side)) * (1.0 - smoothstep(1.0, 1.05, x));
            vec3 dir = normalize(v_world - pc.camera.xyz);
            vec3 sky = mix(pc.horizon.rgb, pc.zenith.rgb, smoothstep(0.0, 0.6, dir.y));
            rgb += sky * cover;
        }
        out_color = vec4(rgb, 1.0 - cover);
        return;
    } else if (k > 6.5) {
        // REFLECTION: a light's column on the water, shimmering sideways and fading away from the shore (added).
        float along = v_uv.y * 0.5 + 0.5;
        float ripple = vnoise(vec2(v_uv.y * 18.0 + time * 0.8, v_data.y * 50.0)) - 0.5;
        float x = v_uv.x + ripple * 0.7;
        float column = exp(-x * x * 7.0) * smoothstep(0.0, 0.12, along) * (1.0 - along);
        float broken = 0.55 + 0.9 * vnoise(vec2(v_uv.y * 40.0 - time * 1.4, v_data.y * 90.0));
        rgb = v_color.rgb * column * broken * v_color.a;
        additive = true;
    } else if (k < 5.5) {
        // GLINT: a four-pointed star of sun on water (added).
        float cross = exp(-abs(v_uv.x) * 16.0 - abs(v_uv.y) * 1.8) + exp(-abs(v_uv.y) * 16.0 - abs(v_uv.x) * 1.8);
        float core = exp(-length(v_uv) * 6.0);
        float tw = 0.65 + 0.35 * sin(time * 3.0 + v_data.y * 40.0);
        rgb = v_color.rgb * (cross * 0.8 + core) * v_color.a * tw;
        additive = true;
    } else {
        // FLARE: the sun's core, its halo, a ring and soft streaks, added over everything.
        float r = length(v_uv);
        float core = exp(-r * r * 40.0) * 2.0 + exp(-r * 6.0) * 0.5;
        float ring = exp(-pow((r - 0.55) * 7.0, 2.0)) * 0.18;
        float ang = atan(v_uv.y, v_uv.x);
        float rays = pow(abs(sin(ang * 6.0 + 0.4)), 24.0) * exp(-r * 2.4) * 0.55;
        float streak = (exp(-abs(v_uv.y) * 40.0) * exp(-abs(v_uv.x) * 2.2)) * 0.6;
        float f = (core + ring + rays + streak) * v_color.a;
        rgb = v_color.rgb * f * (1.0 - smoothstep(0.95, 1.0, r));
        additive = true;
    }
    out_color = vec4(rgb, additive ? 1.0 : 1.0 - a);
}
