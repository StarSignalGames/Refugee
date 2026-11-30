// Depth of field: the circle of confusion from a thin lens. Include after post_common.glsl.
// params: x = focal length (mm), y = f-number, z = focus distance (scene units, metres),
//         w = sensor height (mm).
// tint:   x = near plane, y = far plane, z = the full picture's height in pixels,
//         w = the largest blur diameter, in pixels.

// The depth buffer's value as a distance from the camera (a [0, 1] perspective depth).
float dof_linear_depth(float d) {
    float near = pc.tint.x;
    float far = pc.tint.y;
    return near * far / (far - d * (far - near));
}

// The circle of confusion of a surface at distance z: its blur diameter in pixels, negative in
// front of the focus distance and positive behind it. Thin lens: the aperture is f / N, and the
// blur on the sensor is A * f * (z - focus) / (z * (focus - f)).
float dof_coc_px(float z) {
    float f = pc.params.x * 0.001;
    float aperture = f / max(pc.params.y, 0.1);
    float focus = max(pc.params.z, f * 1.01);
    float coc_on_sensor = aperture * f * (z - focus) / (z * (focus - f));
    float px = coc_on_sensor / (pc.params.w * 0.001) * pc.tint.z;
    return clamp(px, -pc.tint.w, pc.tint.w);
}
