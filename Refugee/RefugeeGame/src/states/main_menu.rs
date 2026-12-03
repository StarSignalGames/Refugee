//! The main menu: the MainMenu image as the background, and a window, pitched 20 degrees,
//! holding the New Game / Load Game / Config / Exit buttons.

use std::cell::Cell;
use std::rc::Rc;

use nano_engine::{
    AppState, ControlId, GameUI, IButton, IControl, IImage, ImageFit, IWindow, Input, SmartDraw,
    StateContext, TDRotation, Tex2D,
};

use super::StateIntroCine;
use crate::ASSETS;

/// What the player chose. Buttons only record the choice; the state acts on it in `on_update`,
/// where it can change states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MenuAction {
    NewGame,
    LoadGame,
    Config,
    Exit,
}

/// The buttons, top to bottom.
const BUTTONS: [(&str, MenuAction); 4] = [
    ("New Game", MenuAction::NewGame),
    ("Load Game", MenuAction::LoadGame),
    ("Config", MenuAction::Config),
    ("Exit", MenuAction::Exit),
];

/// The theme music, relative to the assets folder. It starts with the menu (the intro video
/// has its own sound).
const THEME: &str = "Music/Menu/ThemeSong.mp3";

// All sizes are in UI units: the UI is designed for 1920x1080 and scaled to the real screen.
const WINDOW_WIDTH: f32 = 460.0;
/// Space between buttons.
const BUTTON_GAP: f32 = 18.0;
/// Space between the window and the bottom edge of the screen.
const BOTTOM_MARGIN: f32 = 70.0;

pub struct StateMainMenu {
    ui: Option<GameUI>,
    /// The menu window, which is kept at the bottom center of the screen.
    window: Option<ControlId>,
    chosen: Rc<Cell<Option<MenuAction>>>,
}

impl StateMainMenu {
    pub fn new() -> Self {
        Self { ui: None, window: None, chosen: Rc::new(Cell::new(None)) }
    }

    fn build_ui(&self, ctx: &mut StateContext) -> (GameUI, ControlId) {
        let theme = ctx.theme();
        let m = theme.metrics();
        let mut ui = GameUI::with_theme(theme);

        // Background: fills the window, keeping its aspect ratio, following resizes.
        match Tex2D::load(ctx.graphics(), format!("{ASSETS}/Images/Menu/MainMenu.png")) {
            Ok(tex) => {
                let mut background = IImage::new(tex).with_fit(ImageFit::Cover);
                background.base_mut().name = "main-menu".into();
                background.base_mut().fill_parent = true;
                background.set_mouse_enabled(false);
                ui.add(background);
            }
            Err(e) => eprintln!("[main menu] {e}"),
        }

        // The window is sized so that all buttons fit (so no scrollbar): the buttons plus
        // padding all round inside the frame and below the title bar.
        let button_width = WINDOW_WIDTH - 2.0 * m.border_width - 2.0 * m.padding;
        let buttons_height =
            BUTTONS.len() as f32 * m.button_height + (BUTTONS.len() - 1) as f32 * BUTTON_GAP;
        let window_height = m.title_bar_height + m.border_width + 2.0 * m.padding + buttons_height;

        // Positioned at the bottom center by `on_update`.
        let mut window = IWindow::new()
            .sized(WINDOW_WIDTH, window_height)
            .with_title("MAIN MENU");
        window.base_mut().name = "main-menu-window".into();
        // Tipped back 20 degrees: the top edge leans away from the viewer. Everything in it,
        // buttons included, follows, and the mouse hits each button where it is drawn.
        window.set_rotation(TDRotation::from_degrees(20.0, 0.0, 0.0));

        for (i, (label, action)) in BUTTONS.into_iter().enumerate() {
            let chosen = self.chosen.clone();
            let y = m.padding + i as f32 * (m.button_height + BUTTON_GAP);
            window.add_child(Box::new(
                IButton::new(label)
                    .at(m.padding, y)
                    .sized(button_width, m.button_height)
                    .on_click(move || chosen.set(Some(action))),
            ));
        }
        let window_id = ui.add(window);
        (ui, window_id)
    }
}

impl AppState for StateMainMenu {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        // Does nothing if the theme is already playing (e.g. we are entered again).
        ctx.start_music(format!("{ASSETS}/{THEME}"));
        // Entered again after a state above it was popped: the GUI is already built.
        if self.ui.is_some() {
            return;
        }
        println!("[main menu] enter");
        let (ui, window) = self.build_ui(ctx);
        self.ui = Some(ui);
        self.window = Some(window);
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let (Some(ui), Some(window)) = (&mut self.ui, self.window) {
            ui.update(input);
            // Bottom center of the screen, whatever its size or aspect ratio: `bounds()` is
            // the whole visible screen in UI units.
            let screen = ui.bounds();
            ui.with_control(window, |w| {
                let (width, height) = w.size();
                w.set_position(
                    screen.x + (screen.w - width) * 0.5,
                    screen.bottom() - height - BOTTOM_MARGIN,
                );
            });
        }
        match self.chosen.take() {
            None => {}
            Some(MenuAction::Exit) => {
                println!("[main menu] Exit");
                ctx.quit();
            }
            // The game opens with its cinematic; there is nothing to play after it yet, so it comes back here.
            Some(MenuAction::NewGame) => {
                println!("[main menu] New Game");
                ctx.push(StateIntroCine::new());
            }
            // These screens do not exist yet.
            Some(action) => println!("[main menu] {action:?} (not implemented yet)"),
        }
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
