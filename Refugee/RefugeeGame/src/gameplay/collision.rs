//! Collision of the player's box with the level's solids, and the ledges he can grab.

use nano_engine::glam::Vec2;

use super::level::{Rect2, Solid};

/// Half the player's width (his capsule's radius).
pub const HALF_WIDTH: f32 = 0.35;
pub const STAND_HEIGHT: f32 = 1.8;
pub const CRAWL_HEIGHT: f32 = 0.8;
/// Steps up to this high are walked over (and walked down).
pub const STEP_HEIGHT: f32 = 0.5;
const SKIN: f32 = 1e-3;

/// The box of a player whose feet are at `feet`.
pub fn body(feet: Vec2, height: f32) -> Rect2 {
    Rect2::new(feet.x - HALF_WIDTH, feet.y, feet.x + HALF_WIDTH, feet.y + height)
}

/// A ledge: a grabbable top corner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ledge {
    pub corner: Vec2,
}

/// Whether a body at `feet` is clear of every solid (one-way platforms do not count).
pub fn is_free(solids: &[Solid], feet: Vec2, height: f32) -> bool {
    let body = body(feet, height);
    !solids.iter().any(|s| !s.one_way && s.rect.overlaps(&body))
}

/// The outcome of a horizontal move.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slide {
    pub feet: Vec2,
    pub blocked: bool,
}

/// Moves `dx` sideways, stopping at walls. A grounded body walks up steps no higher than [`STEP_HEIGHT`] that it fits on.
pub fn move_x(solids: &[Solid], feet: Vec2, dx: f32, height: f32, grounded: bool) -> Slide {
    let mut to = Vec2::new(feet.x + dx, feet.y);
    let mut blocked = false;
    if dx == 0.0 {
        return Slide { feet: to, blocked };
    }
    for _ in 0..4 {
        let body = body(to, height);
        let Some(hit) = solids.iter().find(|s| !s.one_way && s.rect.overlaps(&body)) else { break };
        let rise = hit.rect.max.y - to.y;
        let stepped = Vec2::new(to.x, hit.rect.max.y);
        if grounded && rise > 0.0 && rise <= STEP_HEIGHT + SKIN && is_free(solids, stepped, height) {
            to = stepped;
            continue;
        }
        let limit = if dx > 0.0 { hit.rect.min.x - HALF_WIDTH } else { hit.rect.max.x + HALF_WIDTH };
        // Never pushed back past where it came from.
        to.x = if dx > 0.0 { limit.max(feet.x) } else { limit.min(feet.x) };
        blocked = true;
    }
    Slide { feet: to, blocked }
}

/// The highest surface under a body at `feet` that is between `lowest` and `feet.y`.
pub fn ground_below(solids: &[Solid], feet: Vec2, lowest: f32) -> Option<f32> {
    solids
        .iter()
        .filter(|s| s.rect.min.x < feet.x + HALF_WIDTH - SKIN && s.rect.max.x > feet.x - HALF_WIDTH + SKIN)
        .map(|s| s.rect.max.y)
        .filter(|&top| top <= feet.y + SKIN && top >= lowest - SKIN)
        .reduce(f32::max)
}

/// The lowest underside a body of `height` rising from `from_y` to `feet.y` would hit with its head.
pub fn ceiling_hit(solids: &[Solid], feet: Vec2, from_y: f32, height: f32) -> Option<f32> {
    solids
        .iter()
        .filter(|s| !s.one_way)
        .filter(|s| s.rect.min.x < feet.x + HALF_WIDTH - SKIN && s.rect.max.x > feet.x - HALF_WIDTH + SKIN)
        .map(|s| s.rect.min.y)
        .filter(|&under| under >= from_y + height - SKIN && under < feet.y + height)
        .reduce(f32::min)
}

/// The grabbable corners facing a player who looks along `dir` (1 right, -1 left): left corners when he faces right.
pub fn ledges(solids: &[Solid], dir: f32) -> impl Iterator<Item = Ledge> + '_ {
    solids.iter().filter_map(move |s| {
        if dir > 0.0 {
            s.ledge_left.then(|| Ledge { corner: Vec2::new(s.rect.min.x, s.rect.max.y) })
        } else {
            s.ledge_right.then(|| Ledge { corner: Vec2::new(s.rect.max.x, s.rect.max.y) })
        }
    })
}

/// The nearest ledge in front of the player: its corner between `near` and `far` metres ahead of his front, and its top
/// between `low` and `high` above his feet.
pub fn find_ledge(solids: &[Solid], feet: Vec2, dir: f32, near: f32, far: f32, low: f32, high: f32) -> Option<Ledge> {
    let front = feet.x + dir * HALF_WIDTH;
    ledges(solids, dir)
        .filter(|l| {
            let ahead = (l.corner.x - front) * dir;
            let above = l.corner.y - feet.y;
            ahead >= near - SKIN && ahead <= far + SKIN && above >= low - SKIN && above <= high + SKIN
        })
        .min_by(|a, b| ((a.corner.x - front) * dir).total_cmp(&((b.corner.x - front) * dir)))
}
