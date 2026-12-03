//! The 3D simple test: loads the early test scene exported from Blender, puts it in a scene
//! graph, runs one render pass, and reports what it found. Drawing the meshes comes with the 3D
//! renderer; until then the report proves the file, the scene graph and the render pass all see
//! the same data. The same report is printed to the console.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use nano_engine::glam::Vec3;
use nano_engine::scene::rfmesh::{self, RfMeshNode};
use nano_engine::scene::{DefaultMap, DefaultTextures, DrawList, PbrMaps, SceneGraph, Transform};
use nano_engine::{AppState, ControlId, FontRole, GameUI, Input, Rect, SmartDraw, StateContext, ThemeColor};

use crate::common::{DESIGN, back_button, new_ui, place_back};

/// The scene the Blender exporter wrote for the early test.
const SCENE_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/earlytest/test_scene.rfmesh");

pub struct StateSimple3d {
    ui: Option<GameUI>,
    back: Rc<Cell<bool>>,
    back_id: Option<ControlId>,
    report: Vec<String>,
    /// The loaded scene, kept for drawing once the 3D renderer exists.
    scene: Option<SceneGraph>,
}

impl StateSimple3d {
    pub fn new() -> Self {
        Self { ui: None, back: Rc::new(Cell::new(false)), back_id: None, report: Vec::new(), scene: None }
    }
}

/// Builds the report for a loaded scene and returns it with the scene graph.
fn load_report(path: &Path, nodes: Vec<RfMeshNode>) -> (Vec<String>, SceneGraph) {
    let mut lines = Vec::new();
    let mut scene = SceneGraph::new();

    // Scene details, straight from the file.
    let mesh_count = nodes.len();
    let triangles: usize = nodes.iter().map(|n| n.mesh.triangle_count()).sum();
    let vertices: usize = nodes.iter().map(|n| n.mesh.vertices.len()).sum();
    let indices: usize = nodes.iter().map(|n| n.mesh.indices.len()).sum();
    let submeshes: usize = nodes.iter().map(|n| n.mesh.submeshes.len()).sum();
    // Each colour texture once, with the other maps the importer found beside it.
    let mut textures: BTreeMap<String, Option<PbrMaps>> = BTreeMap::new();
    for node in &nodes {
        for sub in &node.mesh.submeshes {
            if !sub.texture.is_empty() {
                textures.entry(sub.texture.clone()).or_insert_with(|| sub.maps.clone());
            }
        }
    }

    lines.push(format!("Loaded: {}", path.display()));
    lines.push(format!("Meshes: {mesh_count}   Triangles: {triangles}   Vertices: {vertices}   Indices: {indices}"));
    lines.push(format!("Materials (submeshes): {submeshes}   Textures: {}", textures.len()));

    // Textures are stored relative to the scene file, so check them from its folder.
    let folder: PathBuf = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let yes_no = |present: bool| if present { "yes" } else { "NO" };
    let mut all_maps_found = !textures.is_empty();
    for (texture, maps) in &textures {
        let found = folder.join(texture).is_file();
        let (normal, roughness, metallic, complete) = match maps {
            Some(m) => (m.normal.is_some(), m.roughness.is_some(), m.metallic.is_some(), m.is_complete()),
            None => (false, false, false, false),
        };
        all_maps_found &= found && complete;
        lines.push(format!(
            "  {texture}  {}   normal {}  roughness {}  metallic {}",
            if found { "found" } else { "MISSING" },
            yes_no(normal),
            yes_no(roughness),
            yes_no(metallic)
        ));
    }
    lines.push(format!("Other Maps Found(H): {}", if all_maps_found { "Yes" } else { "No" }));
    let mut fallbacks: BTreeSet<&'static str> = BTreeSet::new();
    for node in &nodes {
        for sub in &node.mesh.submeshes {
            fallbacks.extend(sub.material().defaulted());
        }
    }
    let list = if fallbacks.is_empty() { "none".to_string() } else { fallbacks.into_iter().collect::<Vec<_>>().join(", ") };
    lines.push(format!("Defaults used: {list}"));

    // Build the scene graph: a camera looking at the origin, then the file's meshes.
    let eye = Vec3::new(8.0, 6.0, 8.0);
    let camera_world = nano_engine::glam::camera::rh::view::look_at_mat4(eye, Vec3::new(0.0, 1.0, 0.0), Vec3::Y).inverse();
    let camera = scene.add("Camera", None).expect("root");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_matrix(camera_world);
        node.add_component(nano_engine::scene::CameraComponent::new(50.0, 0.1, 200.0));
    }
    let ids = rfmesh::instantiate(&mut scene, nodes, None).unwrap_or_default();
    scene.update(0.0);

    // One render pass: count what the scene reports.
    let mut list = DrawList::default();
    let rendered = scene.render(&mut list, DESIGN.0 / DESIGN.1);
    lines.push(format!(
        "Scene graph: {} nodes ({} from the file)   Render pass: {}   Draws: {}",
        scene.len(),
        ids.len(),
        if rendered { "camera found" } else { "no camera" },
        list.items.len()
    ));
    (lines, scene)
}

impl AppState for StateSimple3d {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        self.ui = Some(ui);

        let path = Path::new(SCENE_PATH);
        match rfmesh::load(path) {
            Ok(nodes) => {
                let (lines, scene) = load_report(path, nodes);
                self.report = lines;
                self.scene = Some(scene);
            }
            Err(error) => self.report = vec![format!("Could not load {}: {error}", path.display())],
        }
        match DefaultTextures::new(ctx.graphics()) {
            Ok(_) => self.report.push(format!("Default maps: {} x 1x1 textures created", DefaultMap::ALL.len())),
            Err(error) => self.report.push(format!("Default maps could not be created: {error}")),
        }

        for line in &self.report {
            println!("[3d simple test] {line}");
        }
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
        }
        if self.back.get() {
            ctx.pop();
        }
    }

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "3D Simple Test", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let mut y = 90.0;
            for line in &self.report {
                let flagged = line.contains("MISSING") || line.contains(" NO") || line.ends_with(": No") || line.starts_with("Could not");
                let color = if flagged {
                    ThemeColor::AccentHover
                } else {
                    ThemeColor::Text
                };
                sd.draw_text(font, line, 40.0, y, theme.color(color));
                y += 26.0;
            }
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
