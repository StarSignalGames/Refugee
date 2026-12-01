//! [`property_editor`]: the form for a list of [`Property`]s. One row per property, in the form widgets: a toggle for a bool, a
//! stepper with arrows for an int or a float, a dropdown for an enum, and one stepper per component for a vector (rows named
//! "Tint x", "Tint y", ...). Every change calls back with the property's name and its new value; the editor knows nothing of what the
//! properties belong to.
//!
//! ```ignore
//! let rows = property_editor(&effect.properties(), 340.0, 12.0, Rc::new(move |name, value| queue.borrow_mut().push((name, value))));
//! window.add_child(Box::new(rows));
//! ```

use std::cell::Cell;
use std::rc::Rc;

use crate::properties::{Property, PropertyKind, PropertyValue};

use super::boxes::IVBox;
use super::choice::IToggle;
use super::control::IControl;
use super::dropdown::IDropdown;
use super::stepper::IStepper;

/// What a row calls back with when it changes: the property's name and its new value.
pub type PropertyChanged = Rc<dyn Fn(&'static str, PropertyValue)>;

/// The decimals that show a step of `step` (0.05 needs two).
fn decimals_for(step: f32) -> usize {
    let mut decimals = 0;
    let mut scaled = step.abs();
    while decimals < 4 && (scaled - scaled.round()).abs() > 1e-4 {
        scaled *= 10.0;
        decimals += 1;
    }
    decimals
}

/// A column of rows, one per property, `width` wide with `padding` around it. The values the rows show are the properties' own at the
/// time of the call; `changed` hears each edit.
pub fn property_editor(properties: &[Property], width: f32, padding: f32, changed: PropertyChanged) -> IVBox {
    let mut column = IVBox::new().sized(width, 0.0).padding(padding).spacing(6.0).stretch().shrink_to_fit();
    for property in properties {
        let name = property.desc.name;
        match (&property.desc.kind, property.value) {
            (PropertyKind::Bool, PropertyValue::Bool(value)) => {
                let (cell, changed) = (Rc::new(Cell::new(value)), changed.clone());
                column.add_child(Box::new(IToggle::new(name, value).bound(cell).on_change(move |on| changed(name, PropertyValue::Bool(on)))));
            }
            (PropertyKind::Int { min, max, step }, PropertyValue::Int(value)) => {
                let (cell, changed) = (Rc::new(Cell::new(value as f32)), changed.clone());
                column.add_child(Box::new(
                    IStepper::new(name, *min as f32, *max as f32, value as f32)
                        .step((*step).max(1) as f32)
                        .integer()
                        .bound(cell)
                        .on_change(move |v| changed(name, PropertyValue::Int(v.round() as i32))),
                ));
            }
            (PropertyKind::Float { min, max, step }, PropertyValue::Float(value)) => {
                let (cell, changed) = (Rc::new(Cell::new(value)), changed.clone());
                column.add_child(Box::new(
                    IStepper::new(name, *min, *max, value)
                        .step(*step)
                        .decimals(decimals_for(*step))
                        .bound(cell)
                        .on_change(move |v| changed(name, PropertyValue::Float(v))),
                ));
            }
            (PropertyKind::Enum { options }, PropertyValue::Enum(value)) => {
                let (cell, changed) = (Rc::new(Cell::new(value)), changed.clone());
                column.add_child(Box::new(IDropdown::new(name, options).bound(cell).on_change(move |i| changed(name, PropertyValue::Enum(i)))));
            }
            (PropertyKind::Vector { components, min, max, step }, value) => {
                // The vector's current value, shared by its components' rows: each edit changes one component of it.
                let current = Rc::new(Cell::new(value));
                for (index, axis) in ["x", "y", "z", "w"].iter().enumerate().take(*components) {
                    // The row's label is leaked once into a 'static str: the editor is built a few times, and the labels are tiny.
                    let label: &'static str = Box::leak(format!("{name} {axis}").into_boxed_str());
                    let start = value.components().get(index).copied().unwrap_or(0.0);
                    let (cell, current, changed) = (Rc::new(Cell::new(start)), current.clone(), changed.clone());
                    column.add_child(Box::new(
                        IStepper::new(label, *min, *max, start)
                            .step(*step)
                            .decimals(decimals_for(*step))
                            .bound(cell)
                            .on_change(move |v| {
                                let next = current.get().with_component(index, v);
                                current.set(next);
                                changed(name, next);
                            }),
                    ));
                }
            }
            // A value of the wrong kind for its description: no row (the effect would not apply it).
            _ => {}
        }
    }
    column
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_decimals_show_the_step() {
        assert_eq!(decimals_for(1.0), 0);
        assert_eq!(decimals_for(0.5), 1);
        assert_eq!(decimals_for(0.05), 2);
        assert_eq!(decimals_for(0.001), 3);
    }

    #[test]
    fn every_kind_makes_rows() {
        let properties = vec![
            Property::boolean("On", true),
            Property::int("Count", 0, 10, 3),
            Property::float("Amount", 0.0, 1.0, 0.1, 0.5),
            Property::enumeration("Mode", &["a", "b"], 1),
            Property::vec2("Two", 0.0, 1.0, 0.1, [0.0, 1.0]),
            Property::vec3("Three", 0.0, 1.0, 0.1, [0.0, 0.5, 1.0]),
            Property::vec4("Four", 0.0, 1.0, 0.1, [0.0, 0.25, 0.5, 1.0]),
        ];
        let column = property_editor(&properties, 300.0, 4.0, Rc::new(|_, _| {}));
        // 1 + 1 + 1 + 1 + 2 + 3 + 4 rows.
        assert_eq!(column.base().children.len(), 13);
    }
}
