//! The GUI test: the engine's widgets to try. Click the buttons, wheel over the list, drag its
//! scrollbar, close the turned window, and check that the buttons on it respond where drawn.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use refugee_engine::{
    AppState, ControlId, FontRole, GameUI, IButton, IControl, IHBox, IVBox, IWindow, Input, Rect,
    SmartDraw, StateContext, TDRotation, ThemeColor,
};

use crate::common::{DESIGN, back_button, new_ui, place_back};

pub struct StateGuiTest {
    ui: Option<GameUI>,
    back: Rc<Cell<bool>>,
    back_id: Option<ControlId>,
    clicks: Rc<Cell<u32>>,
    last: Rc<RefCell<String>>,
    closed: Rc<Cell<u32>>,
}

impl StateGuiTest {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: Rc::new(Cell::new(false)),
            back_id: None,
            clicks: Rc::new(Cell::new(0)),
            last: Rc::new(RefCell::new("(nothing yet)".into())),
            closed: Rc::new(Cell::new(0)),
        }
    }
}

impl AppState for StateGuiTest {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let theme = ctx.theme();
        let m = theme.metrics();
        let mut ui = new_ui(ctx);

        // A scrolling window: ten buttons in a vertical box, more than fit. The box stacks
        // them and shrinks to their total height, so the window scrolls that far.
        let mut list = IWindow::new().at(40.0, 110.0).sized(330.0, 420.0).with_title("Scrolling list");
        // The box is as wide as the window's content area (the window's width less its frame).
        // The window widens for its scrollbar, which leaves that content width unchanged.
        let mut stack = IVBox::new()
            .at(0.0, 0.0)
            .sized(330.0 - 2.0 * m.border_width, 0.0)
            .padding(m.padding)
            .spacing(10.0)
            .stretch()
            .shrink_to_fit();
        for i in 0..10 {
            let (clicks, last) = (self.clicks.clone(), self.last.clone());
            stack.add_child(Box::new(
                IButton::new(format!("Button {}", i + 1))
                    .sized(300.0, m.button_height)
                    .on_click(move || {
                        clicks.set(clicks.get() + 1);
                        *last.borrow_mut() = format!("Button {}", i + 1);
                    }),
            ));
        }
        list.add_child(Box::new(stack));
        ui.add(list);

        // A window turned 20 degrees back, with a close button and two buttons.
        let closed = self.closed.clone();
        let mut turned = IWindow::new()
            .at(640.0, 110.0)
            .sized(260.0 + 2.0 * m.padding, 220.0) // the 260px buttons, with padding either side
            .with_title("Turned 20 degrees")
            .with_close_button()
            .on_close(move || closed.set(closed.get() + 1));
        turned.set_rotation(TDRotation::from_degrees(20.0, 0.0, 0.0));
        for (i, label) in ["Click me", "And me"].into_iter().enumerate() {
            let (clicks, last) = (self.clicks.clone(), self.last.clone());
            turned.add_child(Box::new(
                IButton::new(label)
                    .at(m.padding, m.padding + i as f32 * (m.button_height + 12.0))
                    .sized(260.0, m.button_height)
                    .on_click(move || {
                        clicks.set(clicks.get() + 1);
                        *last.borrow_mut() = label.to_string();
                    }),
            ));
        }
        ui.add(turned);

        // Automatic layouts: the boxes place their buttons, so none of them has a position.
        // A column, stretched and padded:
        let mut column = IVBox::new().at(640.0, 380.0).sized(260.0, 190.0).padding(10.0).spacing(10.0).stretch();
        for label in ["Column 1", "Column 2", "Column 3"] {
            let (clicks, last) = (self.clicks.clone(), self.last.clone());
            column.add_child(Box::new(
                IButton::new(label).sized(100.0, m.button_height).on_click(move || {
                    clicks.set(clicks.get() + 1);
                    *last.borrow_mut() = label.to_string();
                }),
            ));
        }
        ui.add(column);

        // A row, stretched to the height of the row and padded:
        let mut row = IHBox::new().at(940.0, 380.0).sized(300.0, 64.0).padding(10.0).spacing(10.0).stretch();
        for label in ["Row 1", "Row 2", "Row 3"] {
            let (clicks, last) = (self.clicks.clone(), self.last.clone());
            row.add_child(Box::new(
                IButton::new(label).sized(90.0, 20.0).on_click(move || {
                    clicks.set(clicks.get() + 1);
                    *last.borrow_mut() = label.to_string();
                }),
            ));
        }
        ui.add(row);

        self.back_id = Some(back_button(&mut ui, &*theme, &self.back));
        self.ui = Some(ui);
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
            sd.draw_text(font, "GUI test", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let status = format!(
                "Clicks: {}    Last: {}    Windows closed: {}",
                self.clicks.get(),
                self.last.borrow(),
                self.closed.get()
            );
            sd.draw_text(font, &status, 40.0, 78.0, theme.color(ThemeColor::TextDim));
            sd.draw_text(font, "Wheel over the list to scroll, or drag its scrollbar.", 40.0, 600.0, theme.color(ThemeColor::TextDim));
            sd.draw_text(font, "The turned window's buttons should respond exactly where they are drawn.", 40.0, 628.0, theme.color(ThemeColor::TextDim));
            sd.draw_text(font, "Column box (IVBox): stacks top to bottom.", 640.0, 356.0, theme.color(ThemeColor::TextDim));
            sd.draw_text(font, "Row box (IHBox): stacks left to right.", 940.0, 356.0, theme.color(ThemeColor::TextDim));
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
