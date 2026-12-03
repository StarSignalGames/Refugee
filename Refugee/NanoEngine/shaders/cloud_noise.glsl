// The tileable noises the cloud shapes are baked from (cloud_shape.comp, cloud_detail.comp): value noise and Worley noise
// whose lattice wraps with a period, so a texture of them repeats seamlessly.
#include "cloud_common.glsl"

float lattice_wrapped(ivec3 p, int period) {
    ivec3 w = ivec3(((p.x % period) + period) % period, ((p.y % period) + period) % period, ((p.z % period) + period) % period);
    return lattice(w);
}

// Value noise with `period` cells over the unit cube (p in 0..1).
float tileable_value(vec3 p, int period) {
    vec3 x = p * float(period);
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    ivec3 c = ivec3(i);
    return mix(mix(mix(lattice_wrapped(c, period), lattice_wrapped(c + ivec3(1, 0, 0), period), f.x), mix(lattice_wrapped(c + ivec3(0, 1, 0), period), lattice_wrapped(c + ivec3(1, 1, 0), period), f.x), f.y),
               mix(mix(lattice_wrapped(c + ivec3(0, 0, 1), period), lattice_wrapped(c + ivec3(1, 0, 1), period), f.x), mix(lattice_wrapped(c + ivec3(0, 1, 1), period), lattice_wrapped(c + ivec3(1, 1, 1), period), f.x), f.y), f.z);
}

// Worley noise with `period` cells over the unit cube, inverted: 1 at a feature point, falling to 0 a cell away.
float tileable_worley(vec3 p, int period) {
    vec3 x = p * float(period);
    vec3 i = floor(x);
    vec3 f = x - i;
    float nearest = 4.0;
    for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                ivec3 n = ivec3(dx, dy, dz);
                ivec3 c = ivec3(i) + n;
                ivec3 w = ivec3(((c.x % period) + period) % period, ((c.y % period) + period) % period, ((c.z % period) + period) % period);
                vec3 offset = vec3(lattice(w), lattice(w + ivec3(113, 57, 31)), lattice(w + ivec3(7, 911, 203)));
                vec3 r = vec3(n) + offset - f;
                nearest = min(nearest, dot(r, r));
            }
        }
    }
    return 1.0 - clamp(sqrt(nearest), 0.0, 1.0);
}
