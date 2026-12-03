//! Game UI: a tree of controls owned by a [`GameUI`].
//!
//! A control is any type implementing [`IControl`]. It embeds a [`ControlBase`] (position,
//! size, children, hover/press state) and overrides the event methods it cares about. How
//! controls look comes from the UI's [`AppTheme`].

mod boxes;
mod button;
mod choice;
mod control;
mod dropdown;
mod field;
mod game_ui;
mod image;
mod menu;
mod menubar;
mod panel;
mod property_editor;
mod rotation;
mod slider;
mod stepper;
mod theme;
mod window;

pub use boxes::{IHBox, IVBox};
pub use choice::{IChoice, IToggle};
pub use dropdown::IDropdown;
pub use button::IButton;
pub use control::{ControlBase, ControlId, IControl, MouseEvent};
pub use game_ui::GameUI;
pub use image::{IImage, ImageFit};
pub use menu::IVerticalMenu;
pub use menubar::{IMenuBar, MENU_BAR_HEIGHT, MENU_CATEGORY_WIDTH, MenuBarState};
pub use panel::IPanel;
pub use property_editor::{PropertyChanged, property_editor};
pub use rotation::TDRotation;
pub use slider::ISlider;
pub use stepper::IStepper;
pub use theme::{
    AppTheme, DefaultTheme, FontRole, ThemeColor, ThemeMetrics, WidgetState, draw_outline,
};
pub use window::IWindow;
