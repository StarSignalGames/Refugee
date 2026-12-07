// Wind sway for plants (see Renderer3d::set_mesh_wind), for the instanced vertex stages.
//
// The displacement is a smooth function of where a vertex rests and of the time alone, so whatever touches stays touching:
// leaves stay on their twigs, flower heads on their stems. It grows with the height above (or the drop below) the plant's
// origin, so trunks and roots hold still and the crowns and hanging vines move most. Gusts roll across the scene.

vec3 wind_offset(vec3 rest, float origin_height, float strength, float time) {
    const vec2 along = vec2(0.83, 0.56);                     // the way the wind blows (x, z)
    float height = abs(rest.y - origin_height);
    float gust = 0.55 + 0.45 * sin(dot(rest.xz, vec2(0.11, 0.07)) - time * 0.9);
    float swing = 0.62 * sin(time * 1.7 + dot(rest.xz, vec2(0.35, 0.22))) + 0.38 * sin(time * 2.9 + dot(rest.xz, vec2(-0.50, 0.71)));
    float bend = 0.16 * height / (height + 2.5);             // metres: about 13 cm at the top of a tree
    vec2 push = along * (gust * 0.55 + swing * 0.60) * bend + vec2(-along.y, along.x) * swing * bend * 0.25;
    // the leaves' own flutter: short waves, so neighbouring leaves move differently
    vec3 flutter = vec3(sin(time * 7.3 + dot(rest, vec3(5.1, 3.7, 4.3))),
                        sin(time * 8.9 + dot(rest, vec3(-3.9, 6.1, 4.7))),
                        sin(time * 6.7 + dot(rest, vec3(4.4, -5.3, 3.3))));
    flutter *= 0.014 * clamp(height * 1.5, 0.0, 1.0) * (0.5 + 0.5 * gust);
    return strength * (vec3(push.x, 0.0, push.y) + flutter);
}
