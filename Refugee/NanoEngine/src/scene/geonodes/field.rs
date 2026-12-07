//! Fields: the per-element expressions of a node graph (an index, a position, a named attribute, scene time, and maths on them),
//! evaluated over the elements of a geometry's domain when a node needs them.

use std::rc::Rc;

use glam::Vec3;

use super::geometry::Attrs;

/// A value: a float, or a vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Val {
    F(f32),
    V(Vec3),
}

impl Val {
    /// As a float (a vector is the mean of its components).
    pub fn f(self) -> f32 {
        match self {
            Val::F(x) => x,
            Val::V(v) => (v.x + v.y + v.z) / 3.0,
        }
    }

    /// As a vector (a float fills all three).
    pub fn v(self) -> Vec3 {
        match self {
            Val::F(x) => Vec3::splat(x),
            Val::V(v) => v,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Point,
    Edge,
    Face,
    Curve,
    Instance,
}

/// What a field is evaluated against: the domain's size, and what its elements carry.
pub struct Ctx<'a> {
    pub frame: f32,
    pub fps: f32,
    pub domain: Domain,
    pub count: usize,
    /// The position of each point (for the Position input on the point domain).
    pub positions: Option<&'a [Vec3]>,
    pub point_attrs: Option<&'a Attrs>,
    pub curve_attrs: Option<&'a Attrs>,
    pub curve_starts: Option<&'a [usize]>,
    pub instance_attrs: Option<&'a Attrs>,
}

impl<'a> Ctx<'a> {
    /// A context for a single value (no geometry).
    pub fn single(frame: f32, fps: f32) -> Ctx<'a> {
        Ctx { frame, fps, domain: Domain::Point, count: 1, positions: None, point_attrs: None, curve_attrs: None, curve_starts: None, instance_attrs: None }
    }

    fn attribute(&self, name: &str, i: usize) -> f32 {
        let pick = |attrs: Option<&Attrs>| attrs.and_then(|a| a.get(name)).and_then(|v| v.get(i)).copied();
        match self.domain {
            Domain::Point => pick(self.point_attrs).unwrap_or(0.0),
            Domain::Instance => pick(self.instance_attrs).unwrap_or(0.0),
            Domain::Curve => {
                if let Some(v) = pick(self.curve_attrs) {
                    return v;
                }
                // A point attribute seen from a curve is its mean over the curve's points.
                if let (Some(values), Some(starts)) = (self.point_attrs.and_then(|a| a.get(name)), self.curve_starts) {
                    if i + 1 < starts.len() && starts[i + 1] > starts[i] {
                        let slice = &values[starts[i]..starts[i + 1].min(values.len())];
                        if !slice.is_empty() {
                            return slice.iter().sum::<f32>() / slice.len() as f32;
                        }
                    }
                }
                0.0
            }
            _ => 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    MultiplyAdd,
    Power,
    Exponent,
    Sqrt,
    Absolute,
    Minimum,
    Maximum,
    LessThan,
    GreaterThan,
    Sign,
    Round,
    Floor,
    Ceil,
    Trunc,
    Fract,
    Modulo,
    Snap,
    Sine,
    Cosine,
    Tangent,
    Arctan2,
    Logarithm,
}

impl MathOp {
    pub fn parse(name: &str) -> Option<MathOp> {
        Some(match name {
            "ADD" => MathOp::Add,
            "SUBTRACT" => MathOp::Subtract,
            "MULTIPLY" => MathOp::Multiply,
            "DIVIDE" => MathOp::Divide,
            "MULTIPLY_ADD" => MathOp::MultiplyAdd,
            "POWER" => MathOp::Power,
            "EXPONENT" => MathOp::Exponent,
            "SQRT" => MathOp::Sqrt,
            "ABSOLUTE" => MathOp::Absolute,
            "MINIMUM" => MathOp::Minimum,
            "MAXIMUM" => MathOp::Maximum,
            "LESS_THAN" => MathOp::LessThan,
            "GREATER_THAN" => MathOp::GreaterThan,
            "SIGN" => MathOp::Sign,
            "ROUND" => MathOp::Round,
            "FLOOR" => MathOp::Floor,
            "CEIL" => MathOp::Ceil,
            "TRUNC" => MathOp::Trunc,
            "FRACT" => MathOp::Fract,
            "MODULO" => MathOp::Modulo,
            "SNAP" => MathOp::Snap,
            "SINE" => MathOp::Sine,
            "COSINE" => MathOp::Cosine,
            "TANGENT" => MathOp::Tangent,
            "ARCTAN2" => MathOp::Arctan2,
            "LOGARITHM" => MathOp::Logarithm,
            _ => return None,
        })
    }

    pub fn apply(self, a: f32, b: f32, c: f32) -> f32 {
        match self {
            MathOp::Add => a + b,
            MathOp::Subtract => a - b,
            MathOp::Multiply => a * b,
            MathOp::Divide => if b == 0.0 { 0.0 } else { a / b },
            MathOp::MultiplyAdd => a * b + c,
            MathOp::Power => if a < 0.0 && b.fract() != 0.0 { 0.0 } else { a.powf(b) },
            MathOp::Exponent => a.exp(),
            MathOp::Sqrt => if a > 0.0 { a.sqrt() } else { 0.0 },
            MathOp::Absolute => a.abs(),
            MathOp::Minimum => a.min(b),
            MathOp::Maximum => a.max(b),
            MathOp::LessThan => if a < b { 1.0 } else { 0.0 },
            MathOp::GreaterThan => if a > b { 1.0 } else { 0.0 },
            MathOp::Sign => if a > 0.0 { 1.0 } else if a < 0.0 { -1.0 } else { 0.0 },
            MathOp::Round => (a + 0.5).floor(),
            MathOp::Floor => a.floor(),
            MathOp::Ceil => a.ceil(),
            MathOp::Trunc => a.trunc(),
            MathOp::Fract => a - a.floor(),
            MathOp::Modulo => if b == 0.0 { 0.0 } else { a % b },
            MathOp::Snap => if b == 0.0 { 0.0 } else { (a / b).floor() * b },
            MathOp::Sine => a.sin(),
            MathOp::Cosine => a.cos(),
            MathOp::Tangent => a.tan(),
            MathOp::Arctan2 => a.atan2(b),
            MathOp::Logarithm => if a > 0.0 && b > 0.0 && b != 1.0 { a.ln() / b.ln() } else { 0.0 },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Scale,
    Normalize,
    Length,
    Cross,
    Dot,
}

impl VecOp {
    pub fn parse(name: &str) -> Option<VecOp> {
        Some(match name {
            "ADD" => VecOp::Add,
            "SUBTRACT" => VecOp::Subtract,
            "MULTIPLY" => VecOp::Multiply,
            "DIVIDE" => VecOp::Divide,
            "SCALE" => VecOp::Scale,
            "NORMALIZE" => VecOp::Normalize,
            "LENGTH" => VecOp::Length,
            "CROSS_PRODUCT" => VecOp::Cross,
            "DOT_PRODUCT" => VecOp::Dot,
            _ => return None,
        })
    }
}

#[derive(Debug)]
pub enum F {
    Const(Val),
    Index,
    Position,
    Frame,
    Seconds,
    Attr(String),
    Math { op: MathOp, a: Rc<F>, b: Rc<F>, c: Rc<F>, clamp: bool },
    Vec { op: VecOp, a: Rc<F>, b: Rc<F>, scale: Rc<F> },
    Combine(Rc<F>, Rc<F>, Rc<F>),
    Separate(Rc<F>, usize),
    Random { vector: bool, min: Rc<F>, max: Rc<F>, id: Option<Rc<F>>, seed: Rc<F> },
    Mix { vector: bool, factor: Rc<F>, a: Rc<F>, b: Rc<F>, clamp: bool },
}

// --- Blender's integer hash (Jenkins lookup3), so a seed gives the sequence it gives in Blender ---

fn rot(x: u32, k: u32) -> u32 {
    x.rotate_left(k)
}

fn mix_final(mut a: u32, mut b: u32, mut c: u32) -> u32 {
    c ^= b;
    c = c.wrapping_sub(rot(b, 14));
    a ^= c;
    a = a.wrapping_sub(rot(c, 11));
    b ^= a;
    b = b.wrapping_sub(rot(a, 25));
    c ^= b;
    c = c.wrapping_sub(rot(b, 16));
    a ^= c;
    a = a.wrapping_sub(rot(c, 4));
    b ^= a;
    b = b.wrapping_sub(rot(a, 14));
    c ^= b;
    c = c.wrapping_sub(rot(b, 24));
    c
}

pub fn hash2(kx: u32, ky: u32) -> u32 {
    let start = 0xdeadbeefu32.wrapping_add(2 << 2).wrapping_add(13);
    mix_final(start.wrapping_add(kx), start.wrapping_add(ky), start)
}

pub fn hash3(kx: u32, ky: u32, kz: u32) -> u32 {
    let start = 0xdeadbeefu32.wrapping_add(3 << 2).wrapping_add(13);
    mix_final(start.wrapping_add(kx), start.wrapping_add(ky), start.wrapping_add(kz))
}

fn unit_float(h: u32) -> f32 {
    h as f32 / u32::MAX as f32
}

thread_local! {
    /// Set when a field reads the scene's time (see [`take_time_read`]).
    static TIME_READ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether any field read the scene's time on this thread since the last call.
pub fn take_time_read() -> bool {
    TIME_READ.replace(false)
}

/// The value of `f` for element `i` of the context's domain.
pub fn eval(f: &F, ctx: &Ctx, i: usize) -> Val {
    match f {
        F::Const(v) => *v,
        F::Index => Val::F(i as f32),
        F::Position => Val::V(ctx.positions.and_then(|p| p.get(i)).copied().unwrap_or(Vec3::ZERO)),
        F::Frame => {
            TIME_READ.set(true);
            Val::F(ctx.frame)
        }
        F::Seconds => {
            TIME_READ.set(true);
            Val::F(if ctx.fps > 0.0 { ctx.frame / ctx.fps } else { 0.0 })
        }
        F::Attr(name) => Val::F(ctx.attribute(name, i)),
        F::Math { op, a, b, c, clamp } => {
            let mut r = op.apply(eval(a, ctx, i).f(), eval(b, ctx, i).f(), eval(c, ctx, i).f());
            if *clamp {
                r = r.clamp(0.0, 1.0);
            }
            Val::F(r)
        }
        F::Vec { op, a, b, scale } => {
            let (x, y) = (eval(a, ctx, i).v(), eval(b, ctx, i).v());
            match op {
                VecOp::Add => Val::V(x + y),
                VecOp::Subtract => Val::V(x - y),
                VecOp::Multiply => Val::V(x * y),
                VecOp::Divide => Val::V(Vec3::new(if y.x == 0.0 { 0.0 } else { x.x / y.x }, if y.y == 0.0 { 0.0 } else { x.y / y.y }, if y.z == 0.0 { 0.0 } else { x.z / y.z })),
                VecOp::Scale => Val::V(x * eval(scale, ctx, i).f()),
                VecOp::Normalize => Val::V(x.normalize_or_zero()),
                VecOp::Length => Val::F(x.length()),
                VecOp::Cross => Val::V(x.cross(y)),
                VecOp::Dot => Val::F(x.dot(y)),
            }
        }
        F::Combine(x, y, z) => Val::V(Vec3::new(eval(x, ctx, i).f(), eval(y, ctx, i).f(), eval(z, ctx, i).f())),
        F::Separate(v, k) => Val::F(eval(v, ctx, i).v()[*k]),
        F::Random { vector, min, max, id, seed } => {
            let id = match id {
                Some(f) => eval(f, ctx, i).f() as i32 as u32,
                None => i as u32,
            };
            let seed = eval(seed, ctx, i).f() as i32 as u32;
            if *vector {
                let (lo, hi) = (eval(min, ctx, i).v(), eval(max, ctx, i).v());
                let r = Vec3::new(unit_float(hash3(id, seed, 0)), unit_float(hash3(id, seed, 1)), unit_float(hash3(id, seed, 2)));
                Val::V(lo + (hi - lo) * r)
            } else {
                let (lo, hi) = (eval(min, ctx, i).f(), eval(max, ctx, i).f());
                Val::F(lo + (hi - lo) * unit_float(hash2(id, seed)))
            }
        }
        F::Mix { vector, factor, a, b, clamp } => {
            let mut t = eval(factor, ctx, i).f();
            if *clamp {
                t = t.clamp(0.0, 1.0);
            }
            if *vector {
                let (x, y) = (eval(a, ctx, i).v(), eval(b, ctx, i).v());
                Val::V(x + (y - x) * t)
            } else {
                let (x, y) = (eval(a, ctx, i).f(), eval(b, ctx, i).f());
                Val::F(x + (y - x) * t)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_follows_blenders_edge_cases() {
        assert_eq!(MathOp::Divide.apply(1.0, 0.0, 0.0), 0.0);
        assert_eq!(MathOp::Modulo.apply(5.0, 2.0, 0.0), 1.0);
        assert_eq!(MathOp::Power.apply(-8.0, 0.5, 0.0), 0.0);
        assert_eq!(MathOp::GreaterThan.apply(2.0, 1.0, 0.0), 1.0);
        assert_eq!(MathOp::Floor.apply(2.7, 0.0, 0.0), 2.0);
    }

    #[test]
    fn the_hash_is_stable_and_spreads() {
        assert_eq!(hash2(1, 2), hash2(1, 2));
        assert_ne!(hash2(1, 2), hash2(2, 1));
        let v: Vec<f32> = (0..100).map(|i| unit_float(hash2(i, 7))).collect();
        assert!(v.iter().all(|x| (0.0..=1.0).contains(x)));
        let mean = v.iter().sum::<f32>() / 100.0;
        assert!((0.35..0.65).contains(&mean), "{mean}");
    }

    #[test]
    fn a_field_reads_its_domain() {
        let mut attrs = Attrs::new();
        attrs.insert("char".into(), vec![10.0, 20.0, 30.0]);
        let ctx = Ctx { domain: Domain::Point, count: 3, point_attrs: Some(&attrs), ..Ctx::single(5.0, 24.0) };
        let f = F::Math { op: MathOp::Add, a: Rc::new(F::Attr("char".into())), b: Rc::new(F::Index), c: Rc::new(F::Const(Val::F(0.0))), clamp: false };
        assert_eq!(eval(&f, &ctx, 2).f(), 32.0);
        assert_eq!(eval(&F::Frame, &ctx, 0).f(), 5.0);
    }
}
