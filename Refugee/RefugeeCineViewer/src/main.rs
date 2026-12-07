//! Refugee - Cine Viewer: a list of the game's cinematics; click one to watch it with viewing controls (Space pauses,
//! hold A to go back, hold D to go forward, Z zooms in 4x where the mouse is and out again, Escape returns to the
//! list). The cinematics are the game's own states, so what plays here is what the game plays.
//!
//! Run:  cargo run --release -p refugee_cine_viewer
//!
//! A new cinematic is added to [`CINEMATICS`].

use std::cell::Cell;
use std::rc::Rc;

use nano_engine::{
    App, AppConfig, AppState, AppTheme, ControlId, GameAudio, GameUI, Graphics, IButton, IControl, IImage, ImageFit,
    IWindow, Input, PostStack, PreFrame, Screenshot, SmartDraw, StateContext, StateStack, Tex2D, WindowMode,
};
use refugee_game::ASSETS;
use refugee_game::states::{StateIntroCine, StateLogo};
use refugee_game::theme::ThemeRefugee;

/// What the list offers.
#[derive(Debug, Clone, Copy)]
enum Cinematic {
    Opening,
    /// One of the logo scenes, by its place in the game's order.
    Logo(usize),
}

/// The cinematics made so far, top to bottom.
const CINEMATICS: [(&str, Cinematic); 3] = [
    ("Opening Cinematic", Cinematic::Opening),
    ("Company Logo", Cinematic::Logo(0)),
    ("NanoEngine Logo", Cinematic::Logo(1)),
];

// UI units: the UI is designed for 1920x1080 and scaled to the real screen.
const WINDOW_WIDTH: f32 = 560.0;
const BUTTON_GAP: f32 = 18.0;

/// The list. A button records its choice; `on_update` acts on it, where states can change.
#[derive(Default)]
struct StateList {
    ui: Option<GameUI>,
    window: Option<ControlId>,
    /// An index into [`CINEMATICS`], or its length for Exit.
    chosen: Rc<Cell<Option<usize>>>,
}

impl AppState for StateList {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return; // back from a cinematic
        }
        let theme = ctx.theme();
        let m = theme.metrics();
        let mut ui = GameUI::with_theme(theme);
        match Tex2D::load(ctx.graphics(), format!("{ASSETS}/Images/Menu/MainMenu.png")) {
            Ok(tex) => {
                let mut background = IImage::new(tex).with_fit(ImageFit::Cover);
                background.base_mut().fill_parent = true;
                background.set_mouse_enabled(false);
                ui.add(background);
            }
            Err(e) => eprintln!("[viewer] {e}"),
        }
        let labels: Vec<&str> = CINEMATICS.iter().map(|c| c.0).chain(["Exit"]).collect();
        let button_width = WINDOW_WIDTH - 2.0 * m.border_width - 2.0 * m.padding;
        let buttons_height = labels.len() as f32 * m.button_height + (labels.len() - 1) as f32 * BUTTON_GAP;
        let height = m.title_bar_height + m.border_width + 2.0 * m.padding + buttons_height;
        let mut window = IWindow::new().sized(WINDOW_WIDTH, height).with_title("CINEMATICS");
        for (i, label) in labels.into_iter().enumerate() {
            let chosen = self.chosen.clone();
            let y = m.padding + i as f32 * (m.button_height + BUTTON_GAP);
            window.add_child(Box::new(
                IButton::new(label).at(m.padding, y).sized(button_width, m.button_height).on_click(move || chosen.set(Some(i))),
            ));
        }
        self.window = Some(ui.add(window));
        self.ui = Some(ui);
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let (Some(ui), Some(window)) = (&mut self.ui, self.window) {
            ui.update(input);
            let screen = ui.bounds();
            ui.with_control(window, |w| {
                let (width, height) = w.size();
                w.set_position(screen.x + (screen.w - width) * 0.5, screen.y + (screen.h - height) * 0.5);
            });
        }
        let Some(choice) = self.chosen.take() else { return };
        match CINEMATICS.get(choice) {
            None => ctx.quit(),
            Some(&(title, cinematic)) => {
                println!("[viewer] {title}");
                match cinematic {
                    Cinematic::Opening => ctx.push(StateIntroCine::preview()),
                    Cinematic::Logo(index) => ctx.push(StateLogo::preview(index, title)),
                }
            }
        }
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}

#[derive(Default)]
struct CineViewer {
    states: Option<StateStack>,
}

impl App for CineViewer {
    fn config(&self) -> AppConfig {
        AppConfig {
            title: "Refugee - Cine Viewer".into(),
            width: 1440,
            height: 960,
            window_mode: WindowMode::Windowed,
            vsync: false,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        }
    }

    fn create_theme(&mut self, gfx: &Graphics) -> Rc<dyn AppTheme> {
        Rc::new(ThemeRefugee::new(gfx))
    }

    fn start(&mut self, gfx: &Graphics, audio: &GameAudio, theme: &Rc<dyn AppTheme>) {
        let mut states = StateStack::new(gfx, audio, theme);
        states.push(StateList::default());
        self.states = Some(states);
    }

    fn update(&mut self, input: &Input) {
        if let Some(states) = &mut self.states {
            states.update(input);
        }
    }

    fn wants_screenshot(&mut self) -> bool {
        self.states.as_mut().is_some_and(StateStack::take_screenshot_request)
    }

    fn on_screenshot(&mut self, shot: &Screenshot) {
        if let Some(states) = &mut self.states {
            states.deliver_screenshot(shot);
        }
    }

    fn wants_exit(&self) -> bool {
        self.states.as_ref().is_some_and(StateStack::is_empty)
    }

    fn post_process(&mut self, post: &mut PostStack) {
        if let Some(states) = &mut self.states {
            states.post_process(post);
        }
    }

    fn pre_draw(&mut self, frame: &PreFrame) {
        if let Some(states) = &mut self.states {
            states.pre_render(frame);
        }
    }

    fn draw(&mut self, sd: &mut SmartDraw) {
        sd.begin();
        if let Some(states) = &mut self.states {
            states.render(sd);
        }
        sd.flush();
    }

    fn draw_overlay(&mut self, sd: &mut SmartDraw) {
        sd.begin();
        if let Some(states) = &mut self.states {
            states.render_overlay(sd);
        }
        sd.flush();
    }

    fn shutdown(&mut self) {
        // States hold GPU resources: end them before the engine tears down Vulkan.
        if let Some(mut states) = self.states.take() {
            states.shutdown();
        }
    }
}

fn main() {
    nano_engine::run(CineViewer::default());
}
