// The sky-view table (Hillaire 2020's "sky-view LUT"): sky_base (the atmosphere, the ground and the night glow, without the
// suns, moons and stars) tabulated over every direction, layer 0 its radiance, layer 1 its transmittance. sky_view.comp fills
// it when the sky changes; the sky draw reads it instead of marching the air for every pixel.
// Across: the azimuth (all the way round). Up: the elevation, measured from the horizon (which dips below level as the
// observer rises), the rows packed near it, where the sky changes fastest: the lower half below the horizon, the upper above.
// Include after atmosphere.glsl.

const int SKY_VIEW_W = 384;
const int SKY_VIEW_H = 256;

// The horizon's elevation (radians, 0 or below) for an observer `height` metres up.
float sky_horizon(float height) {
    float h = max(height, 0.0);
    return -atan(sqrt(h * (2.0 * PLANET_R + h)) / PLANET_R);
}

// The table's coordinates of a (unit) direction, and whether it is above the horizon. Each half is clamped to its own rows, so
// the filtering never mixes the ground into the sky.
vec2 sky_view_uv(vec3 dir, float horizon, out bool above) {
    float e = asin(clamp(dir.y, -1.0, 1.0));
    float u = atan(dir.z, dir.x) / (2.0 * PI) + 0.5;
    float v;
    float half_texel = 0.5 / float(SKY_VIEW_H);
    above = e >= horizon;
    if (above) {
        float x = clamp((e - horizon) / (0.5 * PI - horizon), 0.0, 1.0);
        v = max(0.5 + 0.5 * sqrt(x), 0.5 + half_texel);
    } else {
        float x = clamp((horizon - e) / (horizon + 0.5 * PI), 0.0, 1.0);
        v = min(0.5 - 0.5 * sqrt(x), 0.5 - half_texel);
    }
    return vec2(u, v);
}

// The direction a texel of the table holds (its centre).
vec3 sky_view_direction(ivec2 texel, float horizon) {
    vec2 uv = (vec2(texel) + 0.5) / vec2(SKY_VIEW_W, SKY_VIEW_H);
    float e;
    if (uv.y >= 0.5) {
        float x = (uv.y - 0.5) * 2.0;
        e = horizon + x * x * (0.5 * PI - horizon);
    } else {
        float x = (0.5 - uv.y) * 2.0;
        e = horizon - x * x * (horizon + 0.5 * PI);
    }
    float a = (uv.x - 0.5) * 2.0 * PI;
    return vec3(cos(e) * cos(a), sin(e), cos(e) * sin(a));
}
