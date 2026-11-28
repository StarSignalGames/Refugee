//! Application states (logos, menu, gameplay, ...) and the stack that runs them.
//!
//! The [`StateStack`] runs only its **top** state: it gets `on_update` and `on_render` every
//! frame. Pushing a state makes it the active one; popping removes the top state and makes
//! the one below active again.
//!
//! `on_enter` / `on_leave` follow activation:
//! * `on_enter` runs when a state becomes the active (top) state: when it is pushed, and again
//!   when a state above it is popped and it is back on top.
//! * `on_leave` runs when it stops being the active state: when another state is pushed over
//!   it, and when it is popped.
//!
//! A state can ask for a push or pop from inside any of its own callbacks through its
//! [`StateContext`]. The request is carried out right after the callback returns.

use std::path::Path;
use std::rc::Rc;

use crate::{AppTheme, DefaultTheme, GameAudio, Graphics, Input, Screenshot, SmartDraw};

/// One screen or mode of the game. All methods have empty defaults.
pub trait AppState {
    /// This state became the active one (pushed, or uncovered by a pop). Load resources and
    /// reset timers here.
    fn on_enter(&mut self, _ctx: &mut StateContext) {}

    /// This state stopped being the active one (another state was pushed over it, or it was
    /// popped).
    fn on_leave(&mut self, _ctx: &mut StateContext) {}

    /// Every frame while active.
    fn on_update(&mut self, _ctx: &mut StateContext, _input: &Input) {}

    /// Every frame while active, between `SmartDraw::begin` and `flush`.
    fn on_render(&mut self, _ctx: &mut StateContext, _sd: &mut SmartDraw) {}

    /// Every frame while active, on top of the scene and its post processes (see
    /// [`App::draw_overlay`](crate::App::draw_overlay)): the UI goes here.
    fn on_overlay(&mut self, _ctx: &mut StateContext, _sd: &mut SmartDraw) {}

    /// Every frame while active, before the frame: switch the post processes on or off.
    fn on_post(&mut self, _post: &mut crate::post::PostStack) {}

    /// Before the frame's render pass, with the command buffer open: render to other targets
    /// (such as shadow maps). Runs before `on_render` in the same frame.
    fn on_pre_render(&mut self, _ctx: &mut StateContext, _frame: &crate::PreFrame) {}

    /// A screenshot asked for with [`StateContext::request_screenshot`]: a copy of the frame
    /// that was drawn right after the request.
    fn on_screenshot(&mut self, _ctx: &mut StateContext, _shot: &Screenshot) {}
}

enum Request {
    Push(Box<dyn AppState>),
    Pop,
    /// End every state (which closes the game).
    Quit,
    /// Capture the next frame.
    Screenshot,
}

/// Handed to every [`AppState`] callback: access to the GPU for loading resources, and the
/// means to change states.
pub struct StateContext<'a> {
    gfx: Option<&'a Graphics>,
    audio: &'a GameAudio,
    theme: &'a Rc<dyn AppTheme>,
    requests: &'a mut Vec<Request>,
}

impl StateContext<'_> {
    /// For creating GPU resources such as [`Tex2D`](crate::Tex2D).
    pub fn graphics(&self) -> &Graphics {
        self.gfx.expect("StateStack has no GPU access (headless test stack)")
    }

    /// For loading sounds and streaming music.
    pub fn audio(&self) -> &GameAudio {
        self.audio
    }

    /// The app's UI theme; pass it to [`GameUI::with_theme`](crate::GameUI::with_theme).
    pub fn theme(&self) -> Rc<dyn AppTheme> {
        self.theme.clone()
    }

    /// Ends every state, which closes the game, once the current callback returns.
    pub fn quit(&mut self) {
        self.requests.push(Request::Quit);
    }

    /// Asks for a screenshot of the next frame drawn. It arrives at
    /// [`AppState::on_screenshot`] of the active state, so it shows exactly what was drawn,
    /// which lets a test check real pixels.
    pub fn request_screenshot(&mut self) {
        self.requests.push(Request::Screenshot);
    }

    /// Starts `path` (wav or mp3) as the looping background music, replacing the current
    /// track. Asking for the track that is already playing changes nothing. Failures are
    /// logged; the game carries on silently.
    pub fn start_music(&mut self, path: impl AsRef<Path>) {
        if let Err(e) = self.audio.start_music(path.as_ref()) {
            eprintln!("[audio] cannot play '{}': {e}", path.as_ref().display());
        }
    }

    /// Stops the background music.
    pub fn stop_music(&mut self) {
        self.audio.stop_music();
    }

    /// Makes `state` the active state once the current callback returns. The current state
    /// stays on the stack underneath.
    pub fn push(&mut self, state: impl AppState + 'static) {
        self.requests.push(Request::Push(Box::new(state)));
    }

    /// Removes the active state once the current callback returns, and returns to the
    /// previous one.
    pub fn pop(&mut self) {
        self.requests.push(Request::Pop);
    }
}

/// A stack of [`AppState`]s. Only the top one runs.
pub struct StateStack {
    gfx: Option<Graphics>,
    audio: GameAudio,
    theme: Rc<dyn AppTheme>,
    states: Vec<Box<dyn AppState>>,
    requests: Vec<Request>,
    screenshot_requested: bool,
}

impl StateStack {
    /// Whether a state asked for a screenshot since the last call. The app returns this from
    /// `App::wants_screenshot`.
    pub fn take_screenshot_request(&mut self) -> bool {
        std::mem::take(&mut self.screenshot_requested)
    }

    /// Hands a screenshot to the active state. The app calls this from `App::on_screenshot`.
    pub fn deliver_screenshot(&mut self, shot: &Screenshot) {
        let mut ctx = StateContext {
            gfx: self.gfx.as_ref(),
            audio: &self.audio,
            theme: &self.theme,
            requests: &mut self.requests,
        };
        if let Some(top) = self.states.last_mut() {
            top.on_screenshot(&mut ctx, shot);
        }
        self.apply_requests();
    }

    pub fn new(gfx: &Graphics, audio: &GameAudio, theme: &Rc<dyn AppTheme>) -> Self {
        Self {
            gfx: Some(gfx.clone()),
            audio: audio.clone(),
            theme: theme.clone(),
            states: Vec::new(),
            requests: Vec::new(),
            screenshot_requested: false,
        }
    }

    #[cfg(test)]
    fn headless() -> Self {
        Self {
            gfx: None,
            audio: GameAudio::disabled(),
            theme: Rc::new(DefaultTheme),
            states: Vec::new(),
            requests: Vec::new(),
            screenshot_requested: false,
        }
    }

    /// Makes `state` the active state; the previous one stays underneath.
    pub fn push(&mut self, state: impl AppState + 'static) {
        self.push_boxed(Box::new(state));
        self.apply_requests();
    }

    /// Removes the active state and returns to the previous one (does nothing if empty).
    pub fn pop(&mut self) {
        self.pop_top();
        self.apply_requests();
    }

    pub fn len(&self) -> usize {
        self.states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Updates the active state.
    pub fn update(&mut self, input: &Input) {
        let mut ctx = StateContext { gfx: self.gfx.as_ref(), audio: &self.audio, theme: &self.theme, requests: &mut self.requests };
        if let Some(top) = self.states.last_mut() {
            top.on_update(&mut ctx, input);
        }
        self.apply_requests();
    }

    /// Renders the active state. Call between `sd.begin()` and `sd.flush()`.
    /// Runs the top state's pre-render step (see [`AppState::on_pre_render`]).
    pub fn pre_render(&mut self, frame: &crate::PreFrame) {
        let mut ctx = StateContext { gfx: self.gfx.as_ref(), audio: &self.audio, theme: &self.theme, requests: &mut self.requests };
        if let Some(top) = self.states.last_mut() {
            top.on_pre_render(&mut ctx, frame);
        }
        self.apply_requests();
    }

    pub fn render(&mut self, sd: &mut SmartDraw) {
        let mut ctx = StateContext { gfx: self.gfx.as_ref(), audio: &self.audio, theme: &self.theme, requests: &mut self.requests };
        if let Some(top) = self.states.last_mut() {
            top.on_render(&mut ctx, sd);
        }
        self.apply_requests();
    }

    /// Draws the active state's overlay (see [`AppState::on_overlay`]).
    pub fn render_overlay(&mut self, sd: &mut SmartDraw) {
        let mut ctx = StateContext { gfx: self.gfx.as_ref(), audio: &self.audio, theme: &self.theme, requests: &mut self.requests };
        if let Some(top) = self.states.last_mut() {
            top.on_overlay(&mut ctx, sd);
        }
        self.apply_requests();
    }

    /// Lets the active state set up the post processes (see [`AppState::on_post`]).
    pub fn post_process(&mut self, post: &mut crate::post::PostStack) {
        if let Some(top) = self.states.last_mut() {
            top.on_post(post);
        }
    }

    /// Ends every state, top first (each gets `on_leave`, none is re-entered) and drops
    /// them. Call before the engine shuts down so states release their GPU resources.
    pub fn shutdown(&mut self) {
        self.requests.clear();
        self.end_all();
        self.gfx = None;
        self.theme = Rc::new(DefaultTheme); // let go of the real theme (it owns GPU fonts)
    }

    /// `on_leave` + drop for every state, top first, never re-entering the one below.
    fn end_all(&mut self) {
        while let Some(mut top) = self.states.pop() {
            let mut ctx = StateContext { gfx: self.gfx.as_ref(), audio: &self.audio, theme: &self.theme, requests: &mut self.requests };
            top.on_leave(&mut ctx);
            self.requests.clear(); // no state changes while ending
        }
    }

    fn push_boxed(&mut self, mut state: Box<dyn AppState>) {
        let mut ctx = StateContext { gfx: self.gfx.as_ref(), audio: &self.audio, theme: &self.theme, requests: &mut self.requests };
        if let Some(top) = self.states.last_mut() {
            top.on_leave(&mut ctx);
        }
        state.on_enter(&mut ctx);
        self.states.push(state);
    }

    fn pop_top(&mut self) {
        let Some(mut top) = self.states.pop() else { return };
        let mut ctx = StateContext { gfx: self.gfx.as_ref(), audio: &self.audio, theme: &self.theme, requests: &mut self.requests };
        top.on_leave(&mut ctx);
        if let Some(previous) = self.states.last_mut() {
            previous.on_enter(&mut ctx);
        }
        // `top` is dropped here, after its on_leave.
    }

    /// Carries out the push/pop requests states made during callbacks (which may themselves
    /// make more requests).
    fn apply_requests(&mut self) {
        while !self.requests.is_empty() {
            for request in std::mem::take(&mut self.requests) {
                match request {
                    Request::Push(state) => self.push_boxed(state),
                    Request::Pop => self.pop_top(),
                    Request::Quit => self.end_all(),
                    Request::Screenshot => self.screenshot_requested = true,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;

    type Log = Rc<RefCell<Vec<String>>>;

    /// Logs its callbacks; `on_update` can push/pop to drive transitions.
    struct Probe {
        name: &'static str,
        log: Log,
        /// Run on the first update.
        on_first_update: Option<Box<dyn FnOnce(&mut StateContext)>>,
        /// Run in on_enter (to test requests made while entering).
        on_enter_action: Option<Box<dyn FnOnce(&mut StateContext)>>,
    }

    impl Probe {
        fn new(name: &'static str, log: &Log) -> Self {
            Self { name, log: log.clone(), on_first_update: None, on_enter_action: None }
        }
        fn note(&self, what: &str) {
            self.log.borrow_mut().push(format!("{}:{what}", self.name));
        }
    }

    impl AppState for Probe {
        fn on_enter(&mut self, ctx: &mut StateContext) {
            self.note("enter");
            if let Some(f) = self.on_enter_action.take() {
                f(ctx);
            }
        }
        fn on_leave(&mut self, _ctx: &mut StateContext) {
            self.note("leave");
        }
        fn on_update(&mut self, ctx: &mut StateContext, _input: &Input) {
            self.note("update");
            if let Some(f) = self.on_first_update.take() {
                f(ctx);
            }
        }
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            self.note("drop");
        }
    }

    fn take(log: &Log) -> Vec<String> {
        std::mem::take(&mut *log.borrow_mut())
    }

    #[test]
    fn push_activates_and_deactivates_the_previous_state() {
        let log = Log::default();
        let mut stack = StateStack::headless();
        stack.push(Probe::new("a", &log));
        assert_eq!(take(&log), ["a:enter"]);
        stack.push(Probe::new("b", &log));
        assert_eq!(take(&log), ["a:leave", "b:enter"]);
        assert_eq!(stack.len(), 2);
    }

    #[test]
    fn only_the_top_state_updates() {
        let log = Log::default();
        let mut stack = StateStack::headless();
        stack.push(Probe::new("a", &log));
        stack.push(Probe::new("b", &log));
        take(&log);
        stack.update(&Input::default());
        assert_eq!(take(&log), ["b:update"]);
    }

    #[test]
    fn pop_leaves_the_top_and_returns_to_the_previous() {
        let log = Log::default();
        let mut stack = StateStack::headless();
        stack.push(Probe::new("a", &log));
        stack.push(Probe::new("b", &log));
        take(&log);
        stack.pop();
        // b is left and dropped; a is active again.
        assert_eq!(take(&log), ["b:leave", "a:enter", "b:drop"]);
        stack.update(&Input::default());
        assert_eq!(take(&log), ["a:update"]);
        assert_eq!(stack.len(), 1);
    }

    #[test]
    fn popping_an_empty_stack_is_harmless() {
        let mut stack = StateStack::headless();
        stack.pop();
        assert!(stack.is_empty());
    }

    #[test]
    fn a_state_can_push_another_from_update_and_it_applies_after_the_callback() {
        let log = Log::default();
        let mut stack = StateStack::headless();
        let log2 = log.clone();
        let mut a = Probe::new("a", &log);
        a.on_first_update = Some(Box::new(move |ctx| ctx.push(Probe::new("b", &log2))));
        stack.push(a);
        take(&log);

        stack.update(&Input::default());
        assert_eq!(take(&log), ["a:update", "a:leave", "b:enter"]);
        stack.update(&Input::default());
        assert_eq!(take(&log), ["b:update"]);
    }

    #[test]
    fn a_state_can_pop_itself() {
        let log = Log::default();
        let mut stack = StateStack::headless();
        stack.push(Probe::new("a", &log));
        let mut b = Probe::new("b", &log);
        b.on_first_update = Some(Box::new(|ctx| ctx.pop()));
        stack.push(b);
        take(&log);

        stack.update(&Input::default());
        assert_eq!(take(&log), ["b:update", "b:leave", "a:enter", "b:drop"]);
    }

    #[test]
    fn requests_made_while_entering_are_applied() {
        let log = Log::default();
        let mut stack = StateStack::headless();
        let log2 = log.clone();
        let mut a = Probe::new("a", &log);
        a.on_enter_action = Some(Box::new(move |ctx| ctx.push(Probe::new("b", &log2))));
        stack.push(a);
        assert_eq!(take(&log), ["a:enter", "a:leave", "b:enter"]);
        assert_eq!(stack.len(), 2);
    }

    #[test]
    fn quit_ends_every_state_so_the_stack_is_empty() {
        let log = Log::default();
        let mut stack = StateStack::headless();
        stack.push(Probe::new("a", &log));
        let mut b = Probe::new("b", &log);
        b.on_first_update = Some(Box::new(|ctx| ctx.quit()));
        stack.push(b);
        take(&log);

        stack.update(&Input::default());
        // Top first, and "a" is not re-entered on the way out.
        assert_eq!(take(&log), ["b:update", "b:leave", "b:drop", "a:leave", "a:drop"]);
        assert!(stack.is_empty());
    }

    #[test]
    fn shutdown_leaves_each_state_top_first_without_reentering() {
        let log = Log::default();
        let mut stack = StateStack::headless();
        stack.push(Probe::new("a", &log));
        stack.push(Probe::new("b", &log));
        take(&log);
        stack.shutdown();
        assert_eq!(take(&log), ["b:leave", "b:drop", "a:leave", "a:drop"]);
        assert!(stack.is_empty());
    }
}
