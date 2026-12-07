//! Finds the other PBR maps of a material from its colour texture's file name.
//!
//! The file format stores one colour texture per submesh. The other maps are found by naming:
//! `Steel_Brushed_BaseColor.png` has the roughness map `Steel_Brushed_Roughness.png` if one sits
//! beside it. The colour token and the map token may use `_`, `-`, `.`, a space, or nothing as
//! the separator, and the match ignores case. Any common image format is accepted, so the
//! roughness map may be a `.jpg` next to a `.png` colour map.

use std::path::{Path, PathBuf};

/// Words that mark a file as the colour (base colour / albedo) map, longest first so that
/// `basecolor` wins over `color`.
const COLOR_TOKENS: &[&str] = &["basecolor", "base_color", "base color", "albedo", "diffuse", "color", "colour", "col", "diff", "bc"];

const NORMAL_TOKENS: &[&str] = &["normal", "normals", "normalgl", "normaldx", "nrml", "nrm", "nor", "norm"];
const ROUGHNESS_TOKENS: &[&str] = &["roughness", "rough", "rgh"];
const METALLIC_TOKENS: &[&str] = &["metallic", "metalness", "metal", "mtl", "met"];
const OCCLUSION_TOKENS: &[&str] = &["ambientocclusion", "ambient_occlusion", "ambient occlusion", "occlusion", "ao"];
const EMISSIVE_TOKENS: &[&str] = &["emissive", "emission", "emit", "glow"];
/// A skin thickness map: how thin the surface is (white: light shines through). Its presence makes the material skin.
const SUBSURFACE_TOKENS: &[&str] = &["subsurface", "sss", "thickness"];

/// A hair strand-direction map (red, green: the direction from root to tip in texture space, 0.5 is zero; blue: a per-strand
/// shift of the highlights). Its presence makes the material hair.
const FLOW_TOKENS: &[&str] = &["flow"];

const SEPARATORS: &[&str] = &["_", "-", ".", " ", ""];
const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "tga", "bmp"];

/// The maps that make a material complete. Ambient occlusion is found when present but is not
/// required.
pub const REQUIRED_MAPS: &[&str] = &["normal", "roughness", "metallic"];

/// The colour texture and every other map found beside it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PbrMaps {
    /// The colour texture the search started from.
    pub base_color: PathBuf,
    pub normal: Option<PathBuf>,
    pub roughness: Option<PathBuf>,
    pub metallic: Option<PathBuf>,
    pub ambient_occlusion: Option<PathBuf>,
    /// The emission map (colour, multiplied by the material's emissive factor).
    pub emissive: Option<PathBuf>,
    /// The thinness map of a skin material (see [`PbrMaterial::skin`]).
    pub subsurface: Option<PathBuf>,
    /// The strand-direction map of a hair material (see [`PbrMaterial::hair`]).
    pub flow: Option<PathBuf>,
}

impl PbrMaps {
    /// Names of the required maps that were not found, in the order of [`REQUIRED_MAPS`].
    pub fn missing_required(&self) -> Vec<&'static str> {
        REQUIRED_MAPS
            .iter()
            .copied()
            .filter(|name| match *name {
                "normal" => self.normal.is_none(),
                "roughness" => self.roughness.is_none(),
                "metallic" => self.metallic.is_none(),
                _ => false,
            })
            .collect()
    }

    /// Whether every required map was found.
    pub fn is_complete(&self) -> bool {
        self.missing_required().is_empty()
    }
}

/// Splits a colour texture's file stem into the part before its colour token. Returns `None`
/// when the name has no colour token, in which case the whole stem is used as the prefix.
fn colour_prefix(stem: &str) -> &str {
    let lower = stem.to_lowercase();
    for token in COLOR_TOKENS {
        if let Some(rest) = lower.strip_suffix(token) {
            // The token must start the word: the stem is exactly the token, or the token follows a
            // separator.
            if rest.is_empty() {
                return "";
            }
            if let Some(sep) = SEPARATORS.iter().find(|s| !s.is_empty() && rest.ends_with(**s)) {
                // Keep the original case: slice by the byte length of the lowercase prefix.
                let cut = rest.len() - sep.len();
                if stem.is_char_boundary(cut) {
                    return &stem[..cut];
                }
            }
        }
    }
    stem
}

/// Finds the map of one kind: a file beside the colour texture whose stem is the prefix, a
/// separator and one of the kind's tokens. Returns the first match in token order.
fn find_map(folder_files: &[(String, PathBuf)], prefix: &str, tokens: &[&str]) -> Option<PathBuf> {
    let prefix = prefix.to_lowercase();
    for token in tokens {
        for sep in SEPARATORS {
            let wanted = if prefix.is_empty() {
                if sep.is_empty() { token.to_string() } else { continue }
            } else {
                format!("{prefix}{sep}{token}")
            };
            if let Some((_, path)) = folder_files.iter().find(|(stem, _)| *stem == wanted) {
                return Some(path.clone());
            }
        }
    }
    None
}

/// Image files in `folder` as (lowercase stem, path).
fn image_files(folder: &Path) -> Vec<(String, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(folder) else { return Vec::new() };
    entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| IMAGE_EXTENSIONS.iter().any(|x| e.eq_ignore_ascii_case(x)))
        })
        .filter_map(|p| {
            let stem = p.file_stem()?.to_str()?.to_lowercase();
            Some((stem, p))
        })
        .collect()
}

/// Finds the other maps for a colour texture. `color_texture` is the path to the colour file;
/// the search looks in its folder. Maps that are not there are `None`.
pub fn find_maps(color_texture: &Path) -> PbrMaps {
    let mut maps = PbrMaps { base_color: color_texture.to_path_buf(), ..PbrMaps::default() };
    let Some(folder) = color_texture.parent() else { return maps };
    let Some(stem) = color_texture.file_stem().and_then(|s| s.to_str()) else { return maps };
    let prefix = colour_prefix(stem);
    let files = image_files(folder);
    maps.normal = find_map(&files, prefix, NORMAL_TOKENS);
    maps.roughness = find_map(&files, prefix, ROUGHNESS_TOKENS);
    maps.metallic = find_map(&files, prefix, METALLIC_TOKENS);
    maps.ambient_occlusion = find_map(&files, prefix, OCCLUSION_TOKENS);
    maps.emissive = find_map(&files, prefix, EMISSIVE_TOKENS);
    maps.subsurface = find_map(&files, prefix, SUBSURFACE_TOKENS);
    maps.flow = find_map(&files, prefix, FLOW_TOKENS);
    maps
}

/// A material input that has no texture assigned or found. Each one has a 1x1 default texture,
/// made by the engine from the texel values below, so every input is always a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DefaultMap {
    /// White: the colour is not darkened.
    BaseColor,
    /// Flat surface in tangent space.
    Normal,
    /// Roughness 0.25.
    Roughness,
    /// Metallic 0.25.
    Metallic,
    /// No occlusion.
    Occlusion,
    /// White: the emissive factor alone sets the emission (the map multiplies it).
    Emissive,
}

impl DefaultMap {
    pub const ALL: [DefaultMap; 6] = [
        DefaultMap::BaseColor,
        DefaultMap::Normal,
        DefaultMap::Roughness,
        DefaultMap::Metallic,
        DefaultMap::Occlusion,
        DefaultMap::Emissive,
    ];

    /// Name of the input, for reports.
    pub fn name(self) -> &'static str {
        match self {
            DefaultMap::BaseColor => "base color",
            DefaultMap::Normal => "normal",
            DefaultMap::Roughness => "roughness",
            DefaultMap::Metallic => "metallic",
            DefaultMap::Occlusion => "occlusion",
            DefaultMap::Emissive => "emissive",
        }
    }

    /// The single RGBA8 texel of this default. Roughness and metallic 0.25 are stored as 64 of 255.
    pub fn texel(self) -> [u8; 4] {
        match self {
            DefaultMap::BaseColor => [255, 255, 255, 255],
            DefaultMap::Normal => [128, 128, 255, 255],
            DefaultMap::Roughness => [64, 64, 64, 255],
            DefaultMap::Metallic => [64, 64, 64, 255],
            DefaultMap::Occlusion => [255, 255, 255, 255],
            DefaultMap::Emissive => [255, 255, 255, 255],
        }
    }
}

/// The default textures, created on the GPU once: one 1x1 texture per [`DefaultMap`].
pub struct DefaultTextures {
    base_color: crate::Tex2D,
    normal: crate::Tex2D,
    roughness: crate::Tex2D,
    metallic: crate::Tex2D,
    occlusion: crate::Tex2D,
    emissive: crate::Tex2D,
}

impl DefaultTextures {
    pub fn new(gfx: &crate::Graphics) -> Result<Self, String> {
        // Colour is sRGB; the data maps are linear, so their values are used as stored.
        let srgb = |kind: DefaultMap| crate::Tex2D::from_rgba8(gfx, 1, 1, &kind.texel()).map_err(|e| e.to_string());
        let linear = |kind: DefaultMap| crate::Tex2D::from_rgba8_linear(gfx, 1, 1, &kind.texel()).map_err(|e| e.to_string());
        Ok(Self {
            base_color: srgb(DefaultMap::BaseColor)?,
            normal: linear(DefaultMap::Normal)?,
            roughness: linear(DefaultMap::Roughness)?,
            metallic: linear(DefaultMap::Metallic)?,
            occlusion: linear(DefaultMap::Occlusion)?,
            emissive: srgb(DefaultMap::Emissive)?,
        })
    }

    pub fn get(&self, kind: DefaultMap) -> &crate::Tex2D {
        match kind {
            DefaultMap::BaseColor => &self.base_color,
            DefaultMap::Normal => &self.normal,
            DefaultMap::Roughness => &self.roughness,
            DefaultMap::Metallic => &self.metallic,
            DefaultMap::Occlusion => &self.occlusion,
            DefaultMap::Emissive => &self.emissive,
        }
    }
}

/// Where one material input comes from: a texture file that was found, or the default texture.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MapSource {
    File(PathBuf),
    Default(DefaultMap),
}

impl MapSource {
    pub fn is_default(&self) -> bool {
        matches!(self, MapSource::Default(_))
    }
}

/// Every input of a material, each a file or its default texture.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PbrMaterial {
    pub base_color: MapSource,
    pub normal: MapSource,
    pub roughness: MapSource,
    pub metallic: MapSource,
    pub ambient_occlusion: MapSource,
    /// The emission (colour) input.
    pub emissive: MapSource,
    /// Skin: lit with light scattering under the surface (deferred renderer). The emissive input then holds the thinness
    /// map instead (skin gives off no light).
    pub skin: bool,
    /// Hair: lit by its strands, with two highlights stretched across them (deferred renderer). The emissive input then holds
    /// the flow map instead (hair gives off no light).
    pub hair: bool,
    /// The alpha mask's cutoff in thousandths, when the surface is a cut-out (see
    /// [`Submesh::alpha_mask`](super::Submesh::alpha_mask)).
    pub alpha_mask: Option<u16>,
    /// The scalar factors that scale the maps (or stand in for them).
    pub factors: MaterialFactors,
}

impl PbrMaterial {
    /// Whether the material emits light (an emissive factor, or an emission map). Such a surface is a
    /// lamp or a light source: its own shadows are left out (see the point-light shadow pass).
    pub fn emits(&self) -> bool {
        (self.factors.emissive.iter().any(|&c| c > 0.0) && self.factors.emissive_strength > 0.0) || (!self.skin && !self.hair && !self.emissive.is_default())
    }
}

/// Scalar factors of a material. Each one multiplies its map; with no map it is the value itself.
/// Stored as bit patterns so a material can be a hash key.
#[derive(Debug, Clone, Copy)]
pub struct MaterialFactors {
    /// Base colour (linear RGB) and opacity (alpha).
    pub base_color: [f32; 4],
    /// Emitted light (linear RGB), before the strength.
    pub emissive: [f32; 3],
    /// Scales the emitted light (glTF's KHR_materials_emissive_strength; 1 by default).
    pub emissive_strength: f32,
    pub metallic: f32,
    pub roughness: f32,
    /// The share of light that passes through the surface (glass: 1; opaque: 0).
    pub transmission: f32,
}

impl MaterialFactors {
    /// The factors for a material whose maps are `maps`: a found roughness or metallic map is
    /// scaled by 1, and a missing one is the engine's default value (0.25).
    pub fn for_maps(maps: Option<&PbrMaps>) -> Self {
        let has = |m: fn(&PbrMaps) -> &Option<PathBuf>| maps.is_some_and(|maps| m(maps).is_some());
        Self {
            base_color: [1.0; 4],
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            metallic: if has(|m| &m.metallic) { 1.0 } else { 0.25 },
            roughness: if has(|m| &m.roughness) { 1.0 } else { 0.25 },
            transmission: 0.0,
        }
    }

    fn bits(&self) -> [u32; 13] {
        let mut out = [0u32; 13];
        let values = [
            self.base_color[0], self.base_color[1], self.base_color[2], self.base_color[3],
            self.emissive[0], self.emissive[1], self.emissive[2], self.emissive_strength,
            self.metallic, self.roughness, self.transmission,
        ];
        for (i, v) in values.iter().enumerate() {
            out[i] = v.to_bits();
        }
        out
    }
}

impl PartialEq for MaterialFactors {
    fn eq(&self, other: &Self) -> bool {
        self.bits()[..11] == other.bits()[..11]
    }
}

impl Eq for MaterialFactors {}

impl std::hash::Hash for MaterialFactors {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.bits()[..11].hash(state);
    }
}

impl PbrMaterial {
    /// A material with nothing assigned: every input is its default texture.
    pub fn defaults() -> Self {
        Self {
            base_color: MapSource::Default(DefaultMap::BaseColor),
            normal: MapSource::Default(DefaultMap::Normal),
            roughness: MapSource::Default(DefaultMap::Roughness),
            metallic: MapSource::Default(DefaultMap::Metallic),
            ambient_occlusion: MapSource::Default(DefaultMap::Occlusion),
            emissive: MapSource::Default(DefaultMap::Emissive),
            skin: false,
            hair: false,
            alpha_mask: None,
            factors: MaterialFactors::for_maps(None),
        }
    }

    /// The material for a submesh's maps. A map that was found is used, and any other input
    /// falls back to its default texture. `None` (no colour texture assigned) gives all defaults.
    /// A path that is no longer on disk also falls back.
    pub fn from_maps(maps: Option<&PbrMaps>) -> Self {
        let Some(maps) = maps else { return Self::defaults() };
        let present = |path: &Option<PathBuf>| path.clone().filter(|p| p.is_file()).map(MapSource::File);
        let mut m = Self::defaults();
        if maps.base_color.is_file() {
            m.base_color = MapSource::File(maps.base_color.clone());
        }
        if let Some(src) = present(&maps.normal) {
            m.normal = src;
        }
        if let Some(src) = present(&maps.roughness) {
            m.roughness = src;
        }
        if let Some(src) = present(&maps.metallic) {
            m.metallic = src;
        }
        if let Some(src) = present(&maps.ambient_occlusion) {
            m.ambient_occlusion = src;
        }
        if let Some(src) = present(&maps.emissive) {
            m.emissive = src;
        }
        m.factors = MaterialFactors::for_maps(Some(maps));
        if let Some(src) = present(&maps.subsurface) {
            m.emissive = src;
            m.skin = true;
        }
        if let Some(src) = present(&maps.flow) {
            m.emissive = src;
            m.hair = true;
        }
        m
    }

    /// Names of the inputs that use their default texture, in order.
    pub fn defaulted(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.base_color.is_default() {
            out.push("base color");
        }
        if self.normal.is_default() {
            out.push("normal");
        }
        if self.roughness.is_default() {
            out.push("roughness");
        }
        if self.metallic.is_default() {
            out.push("metallic");
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh folder under the system temp dir, with the given (empty) files.
    fn folder_with(name: &str, files: &[&str]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("refugee_textures_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in files {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        dir
    }

    #[test]
    fn a_flow_map_makes_the_material_hair() {
        let dir = folder_with("hair", &["Locks_BaseColor.png", "Locks_Flow.png"]);
        let material = PbrMaterial::from_maps(Some(&find_maps(&dir.join("Locks_BaseColor.png"))));
        assert!(material.hair && !material.skin);
        assert_eq!(material.emissive, MapSource::File(dir.join("Locks_Flow.png")));
        assert!(!material.emits(), "the flow map is not light");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_every_map_beside_the_colour_texture() {
        let dir = folder_with(
            "full",
            &["Steel_Brushed_BaseColor.png", "Steel_Brushed_Normal.png", "Steel_Brushed_Roughness.png", "Steel_Brushed_Metallic.png", "Steel_Brushed_AO.png"],
        );
        let maps = find_maps(&dir.join("Steel_Brushed_BaseColor.png"));
        assert!(maps.normal.as_ref().unwrap().ends_with("Steel_Brushed_Normal.png"));
        assert!(maps.roughness.as_ref().unwrap().ends_with("Steel_Brushed_Roughness.png"));
        assert!(maps.metallic.as_ref().unwrap().ends_with("Steel_Brushed_Metallic.png"));
        assert!(maps.ambient_occlusion.as_ref().unwrap().ends_with("Steel_Brushed_AO.png"));
        assert!(maps.is_complete());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_missing_required_map_is_reported() {
        let dir = folder_with("floor", &["Floor_Concrete_BaseColor.png", "Floor_Concrete_Roughness.png", "Floor_Concrete_Normal.png"]);
        let maps = find_maps(&dir.join("Floor_Concrete_BaseColor.png"));
        assert!(maps.roughness.is_some() && maps.normal.is_some());
        assert_eq!(maps.missing_required(), vec!["metallic"]);
        assert!(!maps.is_complete());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn separators_case_and_extensions_are_flexible() {
        let dir = folder_with("loose", &["Brick-albedo.PNG", "brick-NRM.jpg", "BRICK-ROUGH.tga", "brick-metalness.png"]);
        let maps = find_maps(&dir.join("Brick-albedo.PNG"));
        assert!(maps.normal.is_some(), "NRM with a jpg extension");
        assert!(maps.roughness.is_some(), "ROUGH, upper case");
        assert!(maps.metallic.is_some(), "metalness");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn other_materials_files_do_not_match() {
        // A different material's maps must not be picked up.
        let dir = folder_with("other", &["Wood_BaseColor.png", "Wood_Normal.png", "Stone_Roughness.png"]);
        let maps = find_maps(&dir.join("Wood_BaseColor.png"));
        assert!(maps.normal.is_some());
        assert!(maps.roughness.is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_name_without_a_colour_token_uses_the_whole_stem() {
        let dir = folder_with("bare", &["Rock.png", "Rock_Normal.png"]);
        let maps = find_maps(&dir.join("Rock.png"));
        assert!(maps.normal.is_some());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_colour_token_is_stripped_before_matching() {
        assert_eq!(colour_prefix("Steel_Brushed_BaseColor"), "Steel_Brushed");
        assert_eq!(colour_prefix("Floor-Diffuse"), "Floor");
        assert_eq!(colour_prefix("Rock"), "Rock");
        assert_eq!(colour_prefix("basecolor"), "");
    }

    #[test]
    fn the_earlytest_scene_reports_its_maps() {
        // The early test export: both materials have all of their maps.
        let folder = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../RefugeeLab/assets/earlytest"));
        if !folder.join("Steel_Brushed_BaseColor.png").is_file() {
            eprintln!("skipping: earlytest textures not present");
            return;
        }
        let steel = find_maps(&folder.join("Steel_Brushed_BaseColor.png"));
        assert!(steel.is_complete(), "steel missing {:?}", steel.missing_required());
        let floor = find_maps(&folder.join("Floor_Concrete_BaseColor.png"));
        assert!(floor.is_complete(), "floor missing {:?}", floor.missing_required());
    }

    #[test]
    fn default_texels_match_the_specified_values() {
        assert_eq!(DefaultMap::BaseColor.texel(), [255, 255, 255, 255]);
        assert_eq!(DefaultMap::Normal.texel(), [128, 128, 255, 255]);
        assert_eq!(DefaultMap::Roughness.texel(), [64, 64, 64, 255]);
        assert_eq!(DefaultMap::Metallic.texel(), [64, 64, 64, 255]);
        assert_eq!(DefaultMap::Occlusion.texel(), [255, 255, 255, 255]);
        assert_eq!(DefaultMap::Emissive.texel(), [255, 255, 255, 255]);
        assert_eq!(DefaultMap::ALL.len(), 6);
    }

    #[test]
    fn no_maps_means_every_input_is_its_default_texture() {
        let m = PbrMaterial::from_maps(None);
        assert_eq!(m, PbrMaterial::defaults());
        assert_eq!(m.defaulted(), vec!["base color", "normal", "roughness", "metallic"]);
        assert_eq!(m.base_color, MapSource::Default(DefaultMap::BaseColor));
        assert_eq!(m.normal, MapSource::Default(DefaultMap::Normal));
    }

    #[test]
    fn found_maps_are_used_and_only_missing_ones_fall_back() {
        let dir = folder_with("fallback", &["Wall_BaseColor.png", "Wall_Normal.png"]);
        let maps = find_maps(&dir.join("Wall_BaseColor.png"));
        let m = PbrMaterial::from_maps(Some(&maps));
        assert_eq!(m.base_color, MapSource::File(dir.join("Wall_BaseColor.png")));
        assert_eq!(m.normal, MapSource::File(dir.join("Wall_Normal.png")));
        assert_eq!(m.roughness, MapSource::Default(DefaultMap::Roughness));
        assert_eq!(m.metallic, MapSource::Default(DefaultMap::Metallic));
        assert_eq!(m.defaulted(), vec!["roughness", "metallic"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_colour_file_that_is_gone_falls_back_to_the_white_default() {
        let dir = folder_with("gone", &[]);
        let maps = PbrMaps { base_color: dir.join("Missing_BaseColor.png"), ..PbrMaps::default() };
        assert_eq!(PbrMaterial::from_maps(Some(&maps)).base_color, MapSource::Default(DefaultMap::BaseColor));
        let _ = std::fs::remove_dir_all(dir);
    }
}
