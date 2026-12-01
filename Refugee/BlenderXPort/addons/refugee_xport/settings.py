"""Scene and post-process settings, set in Blender, and written into scene.json for the engine.

- Scene properties > Refugee: the post-process effects (on or off, and each one's settings), volumetric lighting on or off, and the
  environment map (a folder with a cube map: it is copied into the export).
- Light properties > Refugee: whether the light scatters in the volumetric haze (its colour, range and shadows come from the light).

The property names written for each effect are the engine's own (PostProcess::properties), so the engine applies them without a
table of its own. Needs bpy (the panels and the properties); the export reads them through `scene_settings` and `light_volumetric`.
"""

import math

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Panel, PropertyGroup

from . import scenefmt as sf

# The effects the engine's post stack has, by the names the engine lists them under (PostStack::effects).
EFFECT_TAA = "Temporal anti-aliasing"
EFFECT_SSR = "Screen-space reflections"
EFFECT_DOF = "Depth of field"
EFFECT_MOTION = "Motion blur"
EFFECT_BLOOM = "Bloom"
EFFECT_GI = "Indirect light"
EFFECT_VOLUME = "Volumetric lighting"

JITTER_PATTERNS = [
    ("0", "Halton 8", "Eight points of the Halton sequence (the usual choice)"),
    ("1", "Halton 16", "Sixteen points: finer, converges more slowly"),
    ("2", "Rotated grid 4", "Four points: converges fastest, edges can show the grid"),
]


class RefugeePostSettings(PropertyGroup):
    """The scene's post-process settings. Each effect has its switch and its settings (the engine's names for them)."""

    environment: StringProperty(
        name="Environment map",
        description="A folder with a cube map (six faces, or prefiltered mip folders). It is copied into the export",
        subtype="DIR_PATH",
        default="",
    )
    volumetrics: BoolProperty(name="Volumetric lighting", description="The sun's light and the lights that scatter, in the air", default=True)

    taa_on: BoolProperty(name="Temporal anti-aliasing", default=False)
    taa_blend: FloatProperty(name="Blend", description="How much of each new frame goes into the result", default=0.1, min=0.02, max=1.0)
    taa_clip_width: FloatProperty(name="Clip width", default=1.25, min=0.25, max=4.0)
    taa_jitter_scale: FloatProperty(name="Jitter scale", default=1.0, min=0.0, max=2.0)
    taa_pattern: EnumProperty(name="Jitter pattern", items=JITTER_PATTERNS, default="0")
    taa_sharpen: FloatProperty(name="Sharpen", default=0.25, min=0.0, max=1.0)

    ssr_on: BoolProperty(name="Screen-space reflections", default=False)
    ssr_intensity: FloatProperty(name="Intensity", default=1.0, min=0.0, max=4.0)
    ssr_max_distance: FloatProperty(name="Max distance", default=40.0, min=1.0, max=200.0)
    ssr_thickness: FloatProperty(name="Thickness", default=0.4, min=0.01, max=5.0)
    ssr_steps: IntProperty(name="Steps", default=48, min=8, max=128)
    ssr_roughness_cutoff: FloatProperty(name="Roughness cutoff", default=0.5, min=0.05, max=1.0)

    bloom_on: BoolProperty(name="Bloom", default=False)
    bloom_threshold: FloatProperty(name="Threshold", default=1.0, min=0.0, max=8.0)
    bloom_knee: FloatProperty(name="Knee", default=0.5, min=0.0, max=2.0)
    bloom_intensity: FloatProperty(name="Intensity", default=1.4, min=0.0, max=6.0)
    bloom_tint: FloatVectorProperty(name="Tint", size=3, default=(0.3, 0.6, 1.0), min=0.0, max=2.0, subtype="COLOR")
    bloom_smoothing: FloatProperty(name="Smoothing", description="How much of the last frame's bloom is kept: it damps the flare of a thin line that appears or moves", default=0.0, min=0.0, max=0.95)
    bloom_stable: BoolProperty(name="Stable", description="A prefilter that makes a thin bright line bloom the same wherever it falls on the pixels, and limits a single very bright pixel", default=False)

    motion_on: BoolProperty(name="Motion blur", default=False)
    motion_shutter: FloatProperty(name="Shutter", description="The shutter's open fraction of a 24 fps frame (0.5 is 180 degrees)", default=0.5, min=0.0, max=2.0)

    dof_on: BoolProperty(name="Depth of field", default=False)
    dof_focus_distance: FloatProperty(name="Focus distance", default=10.0, min=0.1, max=200.0)
    dof_f_stop: FloatProperty(name="F-stop", default=2.8, min=0.7, max=32.0)
    dof_focal_length: FloatProperty(name="Focal length (mm)", default=50.0, min=10.0, max=300.0)
    dof_sensor_height: FloatProperty(name="Sensor height (mm)", default=24.0, min=5.0, max=60.0)
    dof_blades: IntProperty(name="Aperture blades", default=0, min=0, max=12)
    dof_highlight_boost: FloatProperty(name="Highlight boost", default=2.0, min=0.0, max=8.0)
    dof_highlight_threshold: FloatProperty(name="Highlight threshold", default=1.0, min=0.0, max=8.0)

    gi_on: BoolProperty(name="Indirect light", default=False)
    gi_intensity: FloatProperty(name="Intensity", default=1.0, min=0.0, max=8.0)
    gi_reach: FloatProperty(name="Reach", default=1.0, min=0.05, max=4.0)
    gi_albedo: FloatVectorProperty(name="Albedo", size=3, default=(0.8, 0.8, 0.8), min=0.0, max=1.0, subtype="COLOR")


class RefugeeLightSettings(PropertyGroup):
    """A light's settings for the engine (its colour, range and shadows are the light's own)."""

    volumetric: BoolProperty(
        name="Volumetric",
        description="The light scatters in the air (shafts of light, through haze and dust). Off: it still lights surfaces, with no shafts",
        default=True,
    )


def _effects(settings):
    """The effects and their settings, for scene.json: each one's engine name, its switch, and its properties under the engine's names."""
    def vec(values):
        return [float(v) for v in values]

    return [
        {
            "effect": EFFECT_VOLUME,
            "enabled": bool(settings.volumetrics),
            "properties": {},
        },
        {
            "effect": EFFECT_TAA,
            "enabled": bool(settings.taa_on),
            "properties": {
                "Blend": float(settings.taa_blend),
                "Clip width": float(settings.taa_clip_width),
                "Jitter scale": float(settings.taa_jitter_scale),
                "Jitter pattern": int(settings.taa_pattern),
                "Sharpen": float(settings.taa_sharpen),
            },
        },
        {
            "effect": EFFECT_SSR,
            "enabled": bool(settings.ssr_on),
            "properties": {
                "Intensity": float(settings.ssr_intensity),
                "Max distance": float(settings.ssr_max_distance),
                "Thickness": float(settings.ssr_thickness),
                "Steps": int(settings.ssr_steps),
                "Roughness cutoff": float(settings.ssr_roughness_cutoff),
            },
        },
        {
            "effect": EFFECT_BLOOM,
            "enabled": bool(settings.bloom_on),
            "properties": {
                "Threshold": float(settings.bloom_threshold),
                "Knee": float(settings.bloom_knee),
                "Intensity": float(settings.bloom_intensity),
                "Tint": vec(settings.bloom_tint),
                "Smoothing": float(settings.bloom_smoothing),
                "Stability": 1.0 if settings.bloom_stable else 0.0,
            },
        },
        {
            "effect": EFFECT_MOTION,
            "enabled": bool(settings.motion_on),
            "properties": {"Shutter": float(settings.motion_shutter)},
        },
        {
            "effect": EFFECT_DOF,
            "enabled": bool(settings.dof_on),
            "properties": {
                "Focus distance": float(settings.dof_focus_distance),
                "F-stop": float(settings.dof_f_stop),
                "Focal length (mm)": float(settings.dof_focal_length),
                "Sensor height (mm)": float(settings.dof_sensor_height),
                "Aperture blades": int(settings.dof_blades),
                "Highlight boost": float(settings.dof_highlight_boost),
                "Highlight threshold": float(settings.dof_highlight_threshold),
            },
        },
        {
            "effect": EFFECT_GI,
            "enabled": bool(settings.gi_on),
            "properties": {
                "Intensity": float(settings.gi_intensity),
                "Albedo": vec(settings.gi_albedo),
                "Reach": float(settings.gi_reach),
            },
        },
    ]


def scene_settings(scene):
    """The settings for scene.json: {"post": [...], "environment": folder name or None}, and the environment's source folder (absolute,
    or '' for none). Returns (block, source)."""
    s = scene.refugee
    source = bpy.path.abspath(s.environment) if s.environment else ""
    view = scene.view_settings
    film = float(getattr(getattr(scene, "cycles", None), "film_exposure", 1.0) or 1.0)
    block = {
        "post": _effects(s),
        "environment": None,  # set by the exporter, once the folder is copied into the export
        # How Blender shows the render: its view transform, and its exposure in stops (the film's exposure is a multiplier: log2 of it).
        "tonemap": {"transform": view.view_transform, "look": view.look, "exposure": float(view.exposure) + math.log2(max(film, 1e-6))},
    }
    return block, source


def light_volumetric(light_data):
    """Whether a light scatters in the volumetric haze (its Refugee setting; on for a light that has none)."""
    settings = getattr(light_data, "refugee", None)
    return bool(settings.volumetric) if settings is not None else True


# The values that can be animated: (effect, the engine's property name, the attribute on the scene's Refugee settings, the vector
# component or None). "@enabled" is the effect's on/off switch. They mirror _effects, so an animated value is one the engine has.
ANIMATED = (
    (EFFECT_VOLUME, "@enabled", "volumetrics", None),
    (EFFECT_TAA, "@enabled", "taa_on", None),
    (EFFECT_TAA, "Blend", "taa_blend", None),
    (EFFECT_TAA, "Clip width", "taa_clip_width", None),
    (EFFECT_TAA, "Jitter scale", "taa_jitter_scale", None),
    (EFFECT_TAA, "Jitter pattern", "taa_pattern", None),
    (EFFECT_TAA, "Sharpen", "taa_sharpen", None),
    (EFFECT_SSR, "@enabled", "ssr_on", None),
    (EFFECT_SSR, "Intensity", "ssr_intensity", None),
    (EFFECT_SSR, "Max distance", "ssr_max_distance", None),
    (EFFECT_SSR, "Thickness", "ssr_thickness", None),
    (EFFECT_SSR, "Steps", "ssr_steps", None),
    (EFFECT_SSR, "Roughness cutoff", "ssr_roughness_cutoff", None),
    (EFFECT_BLOOM, "@enabled", "bloom_on", None),
    (EFFECT_BLOOM, "Threshold", "bloom_threshold", None),
    (EFFECT_BLOOM, "Knee", "bloom_knee", None),
    (EFFECT_BLOOM, "Intensity", "bloom_intensity", None),
    (EFFECT_BLOOM, "Tint", "bloom_tint", 0),
    (EFFECT_BLOOM, "Tint", "bloom_tint", 1),
    (EFFECT_BLOOM, "Tint", "bloom_tint", 2),
    (EFFECT_BLOOM, "Smoothing", "bloom_smoothing", None),
    (EFFECT_BLOOM, "Stability", "bloom_stable", None),
    (EFFECT_MOTION, "@enabled", "motion_on", None),
    (EFFECT_MOTION, "Shutter", "motion_shutter", None),
    (EFFECT_DOF, "@enabled", "dof_on", None),
    (EFFECT_DOF, "Focus distance", "dof_focus_distance", None),
    (EFFECT_DOF, "F-stop", "dof_f_stop", None),
    (EFFECT_DOF, "Focal length (mm)", "dof_focal_length", None),
    (EFFECT_DOF, "Sensor height (mm)", "dof_sensor_height", None),
    (EFFECT_DOF, "Aperture blades", "dof_blades", None),
    (EFFECT_DOF, "Highlight boost", "dof_highlight_boost", None),
    (EFFECT_DOF, "Highlight threshold", "dof_highlight_threshold", None),
    (EFFECT_GI, "@enabled", "gi_on", None),
    (EFFECT_GI, "Intensity", "gi_intensity", None),
    (EFFECT_GI, "Albedo", "gi_albedo", 0),
    (EFFECT_GI, "Albedo", "gi_albedo", 1),
    (EFFECT_GI, "Albedo", "gi_albedo", 2),
    (EFFECT_GI, "Reach", "gi_reach", None),
)


def _channel_values(settings):
    """Every animated value now, in ANIMATED's order (a jitter pattern is its option's identifier, read as a number)."""
    values = []
    for _, _, attribute, component in ANIMATED:
        value = getattr(settings, attribute)
        if component is not None:
            value = value[component]
        values.append(float(value))
    return values


def animated_post(scene, frame_start, frame_end):
    """The post-process values that change over the frames, sampled at each frame as a PostAnimation (scenefmt). None when no
    value changes: then there is no post.rfpanim. The scene's frame is put back afterwards."""
    original = scene.frame_current
    rows = []
    for frame in range(frame_start, frame_end + 1):
        scene.frame_set(frame)
        rows.append(_channel_values(scene.refugee))
    scene.frame_set(original)
    if not rows:
        return None
    keep = [k for k in range(len(ANIMATED)) if any(row[k] != rows[0][k] for row in rows)]
    if not keep:
        return None
    channels = [sf.PostChannel(ANIMATED[k][0], ANIMATED[k][1], ANIMATED[k][3] or 0) for k in keep]
    values = [row[k] for row in rows for k in keep]
    fps = float(scene.render.fps) / float(scene.render.fps_base or 1.0)
    return sf.PostAnimation(fps, frame_start, len(rows), channels, values)


class REFUGEE_PT_scene(Panel):
    bl_label = "Refugee post processing"
    bl_idname = "REFUGEE_PT_scene"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "scene"

    def draw(self, context):
        s = context.scene.refugee
        layout = self.layout
        layout.prop(s, "environment")
        layout.prop(s, "volumetrics")
        for on_prop, label in (
            ("taa_on", "Temporal anti-aliasing"),
            ("ssr_on", "Screen-space reflections"),
            ("bloom_on", "Bloom"),
            ("motion_on", "Motion blur"),
            ("dof_on", "Depth of field"),
            ("gi_on", "Indirect light"),
        ):
            box = layout.box()
            box.prop(s, on_prop, text=label)
            if not getattr(s, on_prop):
                continue
            col = box.column(align=True)
            if on_prop == "taa_on":
                col.prop(s, "taa_blend")
                col.prop(s, "taa_clip_width")
                col.prop(s, "taa_jitter_scale")
                col.prop(s, "taa_pattern")
                col.prop(s, "taa_sharpen")
            elif on_prop == "ssr_on":
                col.prop(s, "ssr_intensity")
                col.prop(s, "ssr_max_distance")
                col.prop(s, "ssr_thickness")
                col.prop(s, "ssr_steps")
                col.prop(s, "ssr_roughness_cutoff")
            elif on_prop == "bloom_on":
                col.prop(s, "bloom_threshold")
                col.prop(s, "bloom_knee")
                col.prop(s, "bloom_intensity")
                col.prop(s, "bloom_tint")
                col.prop(s, "bloom_smoothing")
                col.prop(s, "bloom_stable")
            elif on_prop == "motion_on":
                col.prop(s, "motion_shutter")
            elif on_prop == "dof_on":
                col.prop(s, "dof_focus_distance")
                col.prop(s, "dof_f_stop")
                col.prop(s, "dof_focal_length")
                col.prop(s, "dof_sensor_height")
                col.prop(s, "dof_blades")
                col.prop(s, "dof_highlight_boost")
                col.prop(s, "dof_highlight_threshold")
            elif on_prop == "gi_on":
                col.prop(s, "gi_intensity")
                col.prop(s, "gi_reach")
                col.prop(s, "gi_albedo")


class REFUGEE_PT_light(Panel):
    bl_label = "Refugee"
    bl_idname = "REFUGEE_PT_light"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return context.light is not None

    def draw(self, context):
        self.layout.prop(context.light.refugee, "volumetric")


_classes = (RefugeePostSettings, RefugeeLightSettings, REFUGEE_PT_scene, REFUGEE_PT_light)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.refugee = PointerProperty(type=RefugeePostSettings)
    bpy.types.Light.refugee = PointerProperty(type=RefugeeLightSettings)


def unregister():
    for attr in ("refugee",):
        for owner in (bpy.types.Scene, bpy.types.Light):
            if hasattr(owner, attr):
                delattr(owner, attr)
    for cls in reversed(_classes):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
