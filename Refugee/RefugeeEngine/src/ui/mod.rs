//! Game UI: a tree of controls owned by a [`GameUI`].
//!
//! A control is any type implementing [`IControl`]. It embeds a [`ControlBase`] (position,
//! size, children, hover/press state) and overrides the event methods it cares about. How
//! controls look comes from the UI's [`AppTheme`].

mod boxes;
mod button;
mod control;
mod game_ui;
mod image;
mod panel;
mod rotation;
mod theme;
mod window;

pub use boxes::{IHBox, IVBox};
pub use button::IButton;
pub use control::{ControlBase, ControlId, IControl, MouseEvent};
pub use game_ui::GameUI;
pub use image::{IImage, ImageFit};
pub use panel::IPanel;
pub use rotation::TDRotation;
pub use theme::{
    AppTheme, DefaultTheme, FontRole, ThemeColor, ThemeMetrics, WidgetState, draw_outline,
};
pub use window::IWindow;
