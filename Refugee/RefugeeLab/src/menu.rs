//! The lab's front window: one button per test, in a scrolling window.

use std::cell::Cell;
use std::rc::Rc;

use nano_engine::{AppState, FontRole, GameUI, IButton, IControl, IVBox, IWindow, Input, Rect, SmartDraw, StateContext, ThemeColor};

use crate::common::{DESIGN, new_ui};
use crate::drawing_test::StateDrawingTest;
use crate::gui_test::StateGuiTest;
use crate::render_test::{Mode, StateRender3d};
use crate::simple3d_test::StateSimple3d;
use crate::skeletal_test::StateSkeletal;

#[derive(Clone, Copy)]
enum Choice {
    Gui,
    Drawing,
    Simple3d,
    Render3dSimple,
    Render3dPbr,
    Environment,
    Mirror,
    Shadows,
    SunShadows,
    Skybox,
    Benchmark,
    Profile,
    Raytracing,
    RaytracingSkeletal,
    RaytracingChecks,
    RaytracingScale,
    RaytracedRealworld,
    VolumetricLighting,
    VolumetricHoles,
    SkySystem,
    AdvancedShadows,
    PostProcessing,
    PostProcessing2,
    Reflections,
    MotionBlurTest,
    DofTest,
    FullSceneTest,
    GiTest,
    Skeletal,
    RubyScripts,
    RubyIntegration,
    RubyPong,
    Quit,
}

/// The tests, in the order they are listed. To add a test: write its state, add a `Choice`,
/// and add a line here.
const TESTS: [(&str, Choice); 33] = [
    ("GUI test", Choice::Gui),
    ("SmartDraw test", Choice::Drawing),
    ("3D Simple Test", Choice::Simple3d),
    ("3D Render Test(Simple)", Choice::Render3dSimple),
    ("3D Render Test(PBR)", Choice::Render3dPbr),
    ("Environment Mapping", Choice::Environment),
    ("Mirror Environment Test", Choice::Mirror),
    ("Point Light Shadows", Choice::Shadows),
    ("Directional Light Shadows (VSM)", Choice::SunShadows),
    ("Skybox", Choice::Skybox),
    ("Lighting Benchmark", Choice::Benchmark),
    ("Deferred Profile", Choice::Profile),
    ("Raytracing Test", Choice::Raytracing),
    ("Raytracing Skeletal Test", Choice::RaytracingSkeletal),
    ("Raytracing Checks", Choice::RaytracingChecks),
    ("Raytracing Scale", Choice::RaytracingScale),
    ("Raytraced Realworld test", Choice::RaytracedRealworld),
    ("Volumetric Lighting Test", Choice::VolumetricLighting),
    ("Volumetric Lighting Test 2 (holes)", Choice::VolumetricHoles),
    ("Sky System Test", Choice::SkySystem),
    ("Advanced Point Shadows", Choice::AdvancedShadows),
    ("Post Processing", Choice::PostProcessing),
    ("Post Processing Test 2 (properties editor)", Choice::PostProcessing2),
    ("Screen Space Reflections Test", Choice::Reflections),
    ("Motion Blur Test", Choice::MotionBlurTest),
    ("Depth Of Field Test", Choice::DofTest),
    ("Full Scene Test", Choice::FullSceneTest),
    ("Global Illumination Test", Choice::GiTest),
    ("Skeletal Animation", Choice::Skeletal),
    ("Ruby Scripts", Choice::RubyScripts),
    ("Ruby Integration", Choice::RubyIntegration),
    ("Ruby Pong", Choice::RubyPong),
    ("Quit", Choice::Quit),
];

/// Size of the window that holds the test buttons. Shorter than the list, so it scrolls.
const LIST_SIZE: (f32, f32) = (380.0, 300.0);

pub struct StateLabMenu {
    ui: Option<GameUI>,
    chosen: Rc<Cell<Option<Choice>>>,
}

impl StateLabMenu {
    pub fn new() -> Self {
        Self { ui: None, chosen: Rc::new(Cell::new(None)) }
    }
}

impl AppState for StateLabMenu {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return; // back from a test: the buttons are still there
        }
        let m = ctx.theme().metrics();
        let mut ui = new_ui(ctx);

        // All the tests in one window. The buttons stack in a vertical box, and the window
        // scrolls when they do not all fit.
        let mut list = IWindow::new()
            .at(DESIGN.0 * 0.5 - LIST_SIZE.0 * 0.5, 170.0)
            .sized(LIST_SIZE.0, LIST_SIZE.1)
            .with_title("Tests");
        let mut stack = IVBox::new()
            .at(0.0, 0.0)
            .sized(LIST_SIZE.0 - 2.0 * m.border_width, 0.0)
            .padding(m.padding)
            .spacing(12.0)
            .stretch()
            .shrink_to_fit();
        for (label, choice) in TESTS {
            let chosen = self.chosen.clone();
            stack.add_child(Box::new(
                IButton::new(label).sized(100.0, m.button_height).on_click(move || chosen.set(Some(choice))),
            ));
        }
        list.add_child(Box::new(stack));
        ui.add(list);
        self.ui = Some(ui);
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let Some(ui) = &mut self.ui {
            ui.update(input);
        }
        match self.chosen.take() {
            Some(Choice::Gui) => ctx.push(StateGuiTest::new()),
            Some(Choice::Drawing) => ctx.push(StateDrawingTest::new()),
            Some(Choice::Simple3d) => ctx.push(StateSimple3d::new()),
            Some(Choice::Render3dSimple) => ctx.push(StateRender3d::new(Mode::Simple)),
            Some(Choice::Render3dPbr) => ctx.push(StateRender3d::new(Mode::Pbr)),
            Some(Choice::Environment) => ctx.push(StateRender3d::new(Mode::Environment)),
            Some(Choice::Mirror) => ctx.push(StateRender3d::new(Mode::Mirror)),
            Some(Choice::Shadows) => ctx.push(StateRender3d::new(Mode::Shadows)),
            Some(Choice::SunShadows) => ctx.push(StateRender3d::new(Mode::Sun)),
            Some(Choice::Skybox) => ctx.push(StateRender3d::new(Mode::Skybox)),
            Some(Choice::Benchmark) => ctx.push(crate::bench_test::StateBench::new()),
            Some(Choice::Profile) => ctx.push(crate::profile_test::StateProfile::new()),
            Some(Choice::Raytracing) => ctx.push(crate::raytrace_test::StateRaytrace::new()),
            Some(Choice::RaytracingSkeletal) => ctx.push(crate::raytrace_test::StateRaytrace::with_character()),
            Some(Choice::RaytracingChecks) => ctx.push(crate::raytrace_test::StateRaytrace::with_checks()),
            Some(Choice::RaytracingScale) => ctx.push(crate::raytrace_test::StateRaytrace::with_scale()),
            Some(Choice::RaytracedRealworld) => ctx.push(crate::raytrace_test::StateRaytrace::with_realworld()),
            Some(Choice::VolumetricLighting) => ctx.push(crate::volume_test::StateVolume::new()),
            Some(Choice::VolumetricHoles) => ctx.push(crate::volume_test::StateVolume::holes()),
            Some(Choice::SkySystem) => ctx.push(crate::sky_test::StateSky::new()),
            Some(Choice::AdvancedShadows) => ctx.push(crate::advanced_shadow_test::StateAdvancedShadows::new()),
            Some(Choice::PostProcessing) => ctx.push(crate::post_test::StatePostProcess::new()),
            Some(Choice::PostProcessing2) => ctx.push(crate::post_test2::StatePostProcess2::new()),
            Some(Choice::Reflections) => ctx.push(crate::ssr_test::StateSsrTest::new()),
            Some(Choice::MotionBlurTest) => ctx.push(crate::motion_blur_test::StateMotionBlurTest::new()),
            Some(Choice::DofTest) => ctx.push(crate::dof_test::StateDofTest::new()),
            Some(Choice::FullSceneTest) => ctx.push(crate::dof_test::StateDofTest::new_full()),
            Some(Choice::GiTest) => ctx.push(crate::dof_test::StateDofTest::new_gi()),
            Some(Choice::Skeletal) => ctx.push(StateSkeletal::new()),
            Some(Choice::RubyScripts) => ctx.push(crate::ruby_test::StateRubyTest::new()),
            Some(Choice::RubyIntegration) => ctx.push(crate::ruby_integration_test::StateRubyIntegration::new()),
            Some(Choice::RubyPong) => ctx.push(crate::ruby_pong_test::StateRubyPong::new()),
            Some(Choice::Quit) => ctx.quit(),
            None => {}
        }
    }

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text_centered(font, "Refugee Lab", Rect::new(0.0, 80.0, DESIGN.0, 60.0), theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            sd.draw_text_centered(font, "Pick a test", Rect::new(0.0, 130.0, DESIGN.0, 30.0), theme.color(ThemeColor::TextDim));
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
