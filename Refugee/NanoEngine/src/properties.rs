//! Exposed properties: a list of named, typed settings an object offers to an editor, and a way to read and write them by name.
//! It is reflection by hand: an object lists its own properties and applies a value written to one (the post processes do:
//! `PostProcess::properties` and `PostProcess::set_property`, `PostStack::properties_of` and `PostStack::set_property_of`). The
//! editor knows nothing of the object's type: it gets a [`Property`] list (a [`PropertyDesc`], which says what the setting is and its
//! range, and its current [`PropertyValue`]), and sends back a name and a value.
//!
//! ```ignore
//! // in `impl PostProcess for MyEffect`:
//! fn properties(&self) -> Vec<Property> {
//!     vec![
//!         Property::float("Intensity", 0.0, 4.0, 0.05, self.intensity),
//!         Property::vec3("Tint", 0.0, 1.0, 0.01, self.tint),
//!         Property::enumeration("Mode", &["Soft", "Hard"], self.mode as usize),
//!     ]
//! }
//! fn set_property(&mut self, name: &str, value: PropertyValue) -> bool {
//!     match (name, value) {
//!         ("Intensity", PropertyValue::Float(v)) => self.intensity = v,
//!         ("Tint", PropertyValue::Vec3(v)) => self.tint = v,
//!         ("Mode", PropertyValue::Enum(i)) => self.mode = i.into(),
//!         _ => return false,
//!     }
//!     true
//! }
//! ```

/// The value of a property.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PropertyValue {
    Bool(bool),
    Int(i32),
    Float(f32),
    /// The index of the chosen option.
    Enum(usize),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
}

impl PropertyValue {
    /// The components of a vector value (empty for the others), as a vector.
    pub fn components(&self) -> Vec<f32> {
        match *self {
            PropertyValue::Vec2(v) => v.to_vec(),
            PropertyValue::Vec3(v) => v.to_vec(),
            PropertyValue::Vec4(v) => v.to_vec(),
            _ => Vec::new(),
        }
    }

    /// This value with component `index` of a vector value set to `value` (the others unchanged; a non-vector value is returned as it is).
    pub fn with_component(self, index: usize, value: f32) -> PropertyValue {
        match self {
            PropertyValue::Vec2(mut v) if index < 2 => {
                v[index] = value;
                PropertyValue::Vec2(v)
            }
            PropertyValue::Vec3(mut v) if index < 3 => {
                v[index] = value;
                PropertyValue::Vec3(v)
            }
            PropertyValue::Vec4(mut v) if index < 4 => {
                v[index] = value;
                PropertyValue::Vec4(v)
            }
            other => other,
        }
    }
}

/// What kind of setting a property is, and the range an editor keeps it in.
#[derive(Debug, Clone, PartialEq)]
pub enum PropertyKind {
    Bool,
    Int { min: i32, max: i32, step: i32 },
    Float { min: f32, max: f32, step: f32 },
    /// A choice from a list of names.
    Enum { options: Vec<&'static str> },
    /// A vector of 2, 3 or 4 floats (its length is `components`), each kept in `min..max`.
    Vector { components: usize, min: f32, max: f32, step: f32 },
}

/// A property: its name (the key it is read and written by), and what it is.
#[derive(Debug, Clone, PartialEq)]
pub struct PropertyDesc {
    pub name: &'static str,
    pub kind: PropertyKind,
}

/// A property and its current value.
#[derive(Debug, Clone, PartialEq)]
pub struct Property {
    pub desc: PropertyDesc,
    pub value: PropertyValue,
}

impl Property {
    pub fn boolean(name: &'static str, value: bool) -> Self {
        Self { desc: PropertyDesc { name, kind: PropertyKind::Bool }, value: PropertyValue::Bool(value) }
    }

    pub fn int(name: &'static str, min: i32, max: i32, value: i32) -> Self {
        Self { desc: PropertyDesc { name, kind: PropertyKind::Int { min, max, step: 1 } }, value: PropertyValue::Int(value) }
    }

    pub fn float(name: &'static str, min: f32, max: f32, step: f32, value: f32) -> Self {
        Self { desc: PropertyDesc { name, kind: PropertyKind::Float { min, max, step } }, value: PropertyValue::Float(value) }
    }

    pub fn enumeration(name: &'static str, options: &[&'static str], value: usize) -> Self {
        Self { desc: PropertyDesc { name, kind: PropertyKind::Enum { options: options.to_vec() } }, value: PropertyValue::Enum(value.min(options.len().saturating_sub(1))) }
    }

    pub fn vec2(name: &'static str, min: f32, max: f32, step: f32, value: [f32; 2]) -> Self {
        Self { desc: PropertyDesc { name, kind: PropertyKind::Vector { components: 2, min, max, step } }, value: PropertyValue::Vec2(value) }
    }

    pub fn vec3(name: &'static str, min: f32, max: f32, step: f32, value: [f32; 3]) -> Self {
        Self { desc: PropertyDesc { name, kind: PropertyKind::Vector { components: 3, min, max, step } }, value: PropertyValue::Vec3(value) }
    }

    pub fn vec4(name: &'static str, min: f32, max: f32, step: f32, value: [f32; 4]) -> Self {
        Self { desc: PropertyDesc { name, kind: PropertyKind::Vector { components: 4, min, max, step } }, value: PropertyValue::Vec4(value) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_components_are_read_and_written() {
        let v = PropertyValue::Vec3([1.0, 2.0, 3.0]);
        assert_eq!(v.components(), vec![1.0, 2.0, 3.0]);
        assert_eq!(v.with_component(1, 9.0), PropertyValue::Vec3([1.0, 9.0, 3.0]));
        assert_eq!(v.with_component(5, 9.0), v, "out of range: unchanged");
        assert_eq!(PropertyValue::Float(2.0).with_component(0, 1.0), PropertyValue::Float(2.0));
    }

    #[test]
    fn an_enum_value_stays_in_its_list() {
        let p = Property::enumeration("Mode", &["a", "b"], 7);
        assert_eq!(p.value, PropertyValue::Enum(1));
    }
}
