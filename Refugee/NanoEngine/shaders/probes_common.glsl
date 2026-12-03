// The world probes' light (layout and bake: src/render3d/probes.rs). Shared by the scene's ambient
// lighting and the indirect light post process. `probes` is the probe texture, read by texel.

// Real spherical harmonics, bands 0 to 2 (the same order as probes.rs's sh_basis).
void probe_sh_basis(vec3 d, out float b[9]) {
    b[0] = 0.282095;
    b[1] = 0.488603 * d.y;
    b[2] = 0.488603 * d.z;
    b[3] = 0.488603 * d.x;
    b[4] = 1.092548 * d.x * d.y;
    b[5] = 1.092548 * d.y * d.z;
    b[6] = 0.315392 * (3.0 * d.z * d.z - 1.0);
    b[7] = 1.092548 * d.x * d.z;
    b[8] = 0.546274 * (d.x * d.x - d.y * d.y);
}

// The probes' irradiance over pi at world point p with world normal n: trilinear over the eight
// probes around p, each weighted by whether its free distance along the direction to p reaches p.
// Zero when there are no probes (the texture then holds a zero spacing).
vec3 probe_irradiance(sampler2D probes, vec3 p, vec3 n) {
    vec4 head_origin = texelFetch(probes, ivec2(0, 0), 0);
    vec4 head_dims = texelFetch(probes, ivec2(1, 0), 0);
    vec3 origin = head_origin.xyz;
    float spacing = head_origin.w;
    ivec3 dims = ivec3(head_dims.xyz + 0.5);
    if (spacing <= 0.0 || dims.x <= 0 || dims.y <= 0 || dims.z <= 0) {
        return vec3(0.0);
    }
    vec3 g = (p - origin) / spacing;
    ivec3 base = ivec3(floor(g));
    vec3 f = g - vec3(base);

    float b[9];
    probe_sh_basis(n, b);
    // Cosine lobe band weights (pi, 2pi/3, pi/4) divided by pi.
    float wb[9] = float[9](1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25);

    vec3 accum = vec3(0.0);
    float total = 0.0;
    for (int c = 0; c < 8; c++) {
        ivec3 off = ivec3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
        ivec3 idx = clamp(base + off, ivec3(0), dims - 1);
        float w = (off.x == 1 ? f.x : 1.0 - f.x) * (off.y == 1 ? f.y : 1.0 - f.y) * (off.z == 1 ? f.z : 1.0 - f.z);
        if (w <= 0.0) {
            continue;
        }
        int i = idx.x + dims.x * (idx.y + dims.y * idx.z);
        int row = i + 1;
        vec4 t9 = texelFetch(probes, ivec2(9, row), 0);
        if (t9.x < 0.5) {
            continue;
        }
        vec4 t10 = texelFetch(probes, ivec2(10, row), 0);
        vec3 probe_pos = origin + vec3(idx) * spacing;
        vec3 to = p - probe_pos;
        float dist = length(to);
        float vis = 1.0;
        if (dist > 1e-4) {
            vec3 a = abs(to);
            float fp;
            if (a.x >= a.y && a.x >= a.z) {
                fp = to.x >= 0.0 ? t9.y : t9.z; // +x and -x
            } else if (a.y >= a.z) {
                fp = to.y >= 0.0 ? t9.w : t10.x; // +y and -y
            } else {
                fp = to.z >= 0.0 ? t10.y : t10.z; // +z and -z
            }
            vis = dist <= fp * 0.95 + 0.05 ? 1.0 : 0.05;
        }
        vec3 e = vec3(0.0);
        for (int k = 0; k < 9; k++) {
            e += texelFetch(probes, ivec2(k, row), 0).rgb * (wb[k] * b[k]);
        }
        accum += e * (w * vis);
        total += w;
    }
    vec3 result = total > 1e-4 ? accum / total : vec3(0.0);
    return any(isnan(result)) || any(isinf(result)) ? vec3(0.0) : max(result, vec3(0.0));
}
