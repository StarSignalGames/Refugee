//! Polygon triangulation by ear clipping, with holes bridged into the outline. A port of the algorithm of mapbox/earcut (without
//! its z-order acceleration: the glyph outlines this is used for are small).
//!
//! `triangulate(outer, holes)` returns triangles as indices into the points in order: the outer ring, then each hole's points.

use glam::Vec2;

const NIL: usize = usize::MAX;

#[derive(Clone)]
struct Node {
    /// Index of the point in the caller's list.
    i: usize,
    x: f64,
    y: f64,
    prev: usize,
    next: usize,
    steiner: bool,
}

struct Arena {
    n: Vec<Node>,
}

fn signed_area(points: &[Vec2]) -> f64 {
    let mut sum = 0.0f64;
    let mut j = points.len() - 1;
    for i in 0..points.len() {
        sum += (points[j].x as f64 - points[i].x as f64) * (points[i].y as f64 + points[j].y as f64);
        j = i;
    }
    sum
}

impl Arena {
    fn insert(&mut self, i: usize, x: f64, y: f64, last: usize) -> usize {
        let idx = self.n.len();
        self.n.push(Node { i, x, y, prev: NIL, next: NIL, steiner: false });
        if last == NIL {
            self.n[idx].prev = idx;
            self.n[idx].next = idx;
        } else {
            let next = self.n[last].next;
            self.n[idx].next = next;
            self.n[idx].prev = last;
            self.n[next].prev = idx;
            self.n[last].next = idx;
        }
        idx
    }

    fn remove(&mut self, p: usize) {
        let (prev, next) = (self.n[p].prev, self.n[p].next);
        self.n[next].prev = prev;
        self.n[prev].next = next;
    }

    /// A circular list of the points, wound clockwise (in earcut's sense) or not.
    fn linked_list(&mut self, points: &[Vec2], base: usize, clockwise: bool) -> usize {
        let mut last = NIL;
        if clockwise == (signed_area(points) > 0.0) {
            for (k, p) in points.iter().enumerate() {
                last = self.insert(base + k, p.x as f64, p.y as f64, last);
            }
        } else {
            for k in (0..points.len()).rev() {
                last = self.insert(base + k, points[k].x as f64, points[k].y as f64, last);
            }
        }
        if last != NIL && self.equals(last, self.n[last].next) {
            let next = self.n[last].next;
            self.remove(last);
            last = next;
        }
        last
    }

    fn equals(&self, a: usize, b: usize) -> bool {
        self.n[a].x == self.n[b].x && self.n[a].y == self.n[b].y
    }

    fn area(&self, p: usize, q: usize, r: usize) -> f64 {
        let (p, q, r) = (&self.n[p], &self.n[q], &self.n[r]);
        (q.y - p.y) * (r.x - q.x) - (q.x - p.x) * (r.y - q.y)
    }

    fn filter_points(&mut self, start: usize, end: usize) -> usize {
        if start == NIL {
            return start;
        }
        let mut end = if end == NIL { start } else { end };
        let mut p = start;
        loop {
            let mut again = false;
            let next = self.n[p].next;
            let prev = self.n[p].prev;
            if !self.n[p].steiner && (self.equals(p, next) || self.area(prev, p, next) == 0.0) {
                self.remove(p);
                p = prev;
                end = prev;
                if p == self.n[p].next {
                    break;
                }
                again = true;
            } else {
                p = next;
            }
            if !(again || p != end) {
                break;
            }
        }
        end
    }

    fn point_in_triangle(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64, px: f64, py: f64) -> bool {
        (cx - px) * (ay - py) >= (ax - px) * (cy - py) && (ax - px) * (by - py) >= (bx - px) * (ay - py) && (bx - px) * (cy - py) >= (cx - px) * (by - py)
    }

    fn is_ear(&self, ear: usize) -> bool {
        let a = self.n[ear].prev;
        let c = self.n[ear].next;
        if self.area(a, ear, c) >= 0.0 {
            return false;
        }
        let (ax, ay, bx, by, cx, cy) = (self.n[a].x, self.n[a].y, self.n[ear].x, self.n[ear].y, self.n[c].x, self.n[c].y);
        let mut p = self.n[c].next;
        while p != a {
            let q = &self.n[p];
            if Self::point_in_triangle(ax, ay, bx, by, cx, cy, q.x, q.y) && self.area(q.prev, p, q.next) >= 0.0 {
                return false;
            }
            p = q.next;
        }
        true
    }

    fn earcut_linked(&mut self, ear: usize, tris: &mut Vec<[usize; 3]>, pass: u8) {
        if ear == NIL {
            return;
        }
        let mut ear = ear;
        let mut stop = ear;
        while self.n[ear].prev != self.n[ear].next {
            let prev = self.n[ear].prev;
            let next = self.n[ear].next;
            if self.is_ear(ear) {
                tris.push([self.n[prev].i, self.n[ear].i, self.n[next].i]);
                self.remove(ear);
                ear = self.n[next].next;
                stop = ear;
                continue;
            }
            ear = next;
            if ear == stop {
                match pass {
                    0 => {
                        let filtered = self.filter_points(ear, NIL);
                        self.earcut_linked(filtered, tris, 1);
                    }
                    1 => {
                        let filtered = self.filter_points(ear, NIL);
                        let cured = self.cure_local_intersections(filtered, tris);
                        self.earcut_linked(cured, tris, 2);
                    }
                    _ => self.split_earcut(ear, tris),
                }
                break;
            }
        }
    }

    fn on_segment(&self, p: usize, q: usize, r: usize) -> bool {
        let (p, q, r) = (&self.n[p], &self.n[q], &self.n[r]);
        q.x <= p.x.max(r.x) && q.x >= p.x.min(r.x) && q.y <= p.y.max(r.y) && q.y >= p.y.min(r.y)
    }

    fn sign(v: f64) -> i32 {
        if v > 0.0 { 1 } else if v < 0.0 { -1 } else { 0 }
    }

    fn intersects(&self, p1: usize, q1: usize, p2: usize, q2: usize) -> bool {
        let o1 = Self::sign(self.area(p1, q1, p2));
        let o2 = Self::sign(self.area(p1, q1, q2));
        let o3 = Self::sign(self.area(p2, q2, p1));
        let o4 = Self::sign(self.area(p2, q2, q1));
        if o1 != o2 && o3 != o4 {
            return true;
        }
        (o1 == 0 && self.on_segment(p1, p2, q1)) || (o2 == 0 && self.on_segment(p1, q2, q1)) || (o3 == 0 && self.on_segment(p2, p1, q2)) || (o4 == 0 && self.on_segment(p2, q1, q2))
    }

    fn cure_local_intersections(&mut self, start: usize, tris: &mut Vec<[usize; 3]>) -> usize {
        let mut start = start;
        let mut p = start;
        loop {
            let a = self.n[p].prev;
            let pn = self.n[p].next;
            let b = self.n[pn].next;
            if !self.equals(a, b) && self.intersects(a, p, pn, b) && self.locally_inside(a, b) && self.locally_inside(b, a) {
                tris.push([self.n[a].i, self.n[p].i, self.n[b].i]);
                self.remove(p);
                self.remove(pn);
                start = b;
                p = b;
            }
            p = self.n[p].next;
            if p == start {
                break;
            }
        }
        self.filter_points(p, NIL)
    }

    fn split_earcut(&mut self, start: usize, tris: &mut Vec<[usize; 3]>) {
        let mut a = start;
        loop {
            let mut b = self.n[self.n[a].next].next;
            while b != self.n[a].prev {
                if self.n[a].i != self.n[b].i && self.is_valid_diagonal(a, b) {
                    let c = self.split_polygon(a, b);
                    let a_next = self.n[a].next;
                    let a2 = self.filter_points(a, a_next);
                    let c_next = self.n[c].next;
                    let c2 = self.filter_points(c, c_next);
                    self.earcut_linked(a2, tris, 0);
                    self.earcut_linked(c2, tris, 0);
                    return;
                }
                b = self.n[b].next;
            }
            a = self.n[a].next;
            if a == start {
                break;
            }
        }
    }

    fn is_valid_diagonal(&self, a: usize, b: usize) -> bool {
        let (an, ap, bn, bp) = (self.n[a].next, self.n[a].prev, self.n[b].next, self.n[b].prev);
        self.n[an].i != self.n[b].i
            && self.n[ap].i != self.n[b].i
            && !self.intersects_polygon(a, b)
            && ((self.locally_inside(a, b) && self.locally_inside(b, a) && self.middle_inside(a, b) && (self.area(ap, a, bp) != 0.0 || self.area(a, bp, b) != 0.0))
                || (self.equals(a, b) && self.area(ap, a, an) > 0.0 && self.area(bp, b, bn) > 0.0))
    }

    fn intersects_polygon(&self, a: usize, b: usize) -> bool {
        let mut p = a;
        loop {
            let pn = self.n[p].next;
            if self.n[p].i != self.n[a].i && self.n[pn].i != self.n[a].i && self.n[p].i != self.n[b].i && self.n[pn].i != self.n[b].i && self.intersects(p, pn, a, b) {
                return true;
            }
            p = pn;
            if p == a {
                return false;
            }
        }
    }

    fn locally_inside(&self, a: usize, b: usize) -> bool {
        let (ap, an) = (self.n[a].prev, self.n[a].next);
        if self.area(ap, a, an) < 0.0 {
            self.area(a, b, an) >= 0.0 && self.area(a, ap, b) >= 0.0
        } else {
            self.area(a, b, ap) < 0.0 || self.area(a, an, b) < 0.0
        }
    }

    fn middle_inside(&self, a: usize, b: usize) -> bool {
        let mut p = a;
        let mut inside = false;
        let px = (self.n[a].x + self.n[b].x) / 2.0;
        let py = (self.n[a].y + self.n[b].y) / 2.0;
        loop {
            let q = &self.n[p];
            let nx = &self.n[q.next];
            if ((q.y > py) != (nx.y > py)) && nx.y != q.y && (px < (nx.x - q.x) * (py - q.y) / (nx.y - q.y) + q.x) {
                inside = !inside;
            }
            p = q.next;
            if p == a {
                break;
            }
        }
        inside
    }

    fn split_polygon(&mut self, a: usize, b: usize) -> usize {
        let a2 = self.n.len();
        let b2 = a2 + 1;
        let (ai, ax, ay) = (self.n[a].i, self.n[a].x, self.n[a].y);
        let (bi, bx, by) = (self.n[b].i, self.n[b].x, self.n[b].y);
        self.n.push(Node { i: ai, x: ax, y: ay, prev: NIL, next: NIL, steiner: false });
        self.n.push(Node { i: bi, x: bx, y: by, prev: NIL, next: NIL, steiner: false });
        let an = self.n[a].next;
        let bp = self.n[b].prev;
        self.n[a].next = b;
        self.n[b].prev = a;
        self.n[a2].next = an;
        self.n[an].prev = a2;
        self.n[b2].next = a2;
        self.n[a2].prev = b2;
        self.n[bp].next = b2;
        self.n[b2].prev = bp;
        b2
    }

    fn leftmost(&self, start: usize) -> usize {
        let mut p = start;
        let mut leftmost = start;
        loop {
            let (q, l) = (&self.n[p], &self.n[leftmost]);
            if q.x < l.x || (q.x == l.x && q.y < l.y) {
                leftmost = p;
            }
            p = q.next;
            if p == start {
                return leftmost;
            }
        }
    }

    fn sector_contains_sector(&self, m: usize, p: usize) -> bool {
        self.area(self.n[m].prev, m, self.n[p].prev) < 0.0 && self.area(self.n[p].next, m, self.n[m].next) < 0.0
    }

    fn find_hole_bridge(&self, hole: usize, outer: usize) -> usize {
        let mut p = outer;
        let (hx, hy) = (self.n[hole].x, self.n[hole].y);
        let mut qx = f64::NEG_INFINITY;
        let mut m = NIL;
        if self.equals(hole, p) {
            return p;
        }
        loop {
            let pn = self.n[p].next;
            if self.equals(hole, pn) {
                return pn;
            } else if hy <= self.n[p].y && hy >= self.n[pn].y && self.n[pn].y != self.n[p].y {
                let x = self.n[p].x + (hy - self.n[p].y) * (self.n[pn].x - self.n[p].x) / (self.n[pn].y - self.n[p].y);
                if x <= hx && x > qx {
                    qx = x;
                    m = if self.n[p].x < self.n[pn].x { p } else { pn };
                    if x == hx {
                        return m;
                    }
                }
            }
            p = pn;
            if p == outer {
                break;
            }
        }
        if m == NIL {
            return NIL;
        }
        let stop = m;
        let (mx, my) = (self.n[m].x, self.n[m].y);
        let mut tan_min = f64::INFINITY;
        p = m;
        loop {
            let q = &self.n[p];
            let (ax, bx) = if hy < my { (hx, qx) } else { (qx, hx) };
            if hx >= q.x && q.x >= mx && hx != q.x && Self::point_in_triangle(ax, hy, mx, my, bx, hy, q.x, q.y) {
                let tan = (hy - q.y).abs() / (hx - q.x);
                if self.locally_inside(p, hole) && (tan < tan_min || (tan == tan_min && (q.x > self.n[m].x || (q.x == self.n[m].x && self.sector_contains_sector(m, p))))) {
                    m = p;
                    tan_min = tan;
                }
            }
            p = q.next;
            if p == stop {
                break;
            }
        }
        m
    }

    fn eliminate_holes(&mut self, holes: &[Vec<Vec2>], bases: &[usize], outer: usize) -> usize {
        let mut queue: Vec<usize> = Vec::new();
        for (hole, &base) in holes.iter().zip(bases) {
            if hole.len() < 3 {
                continue;
            }
            let list = self.linked_list(hole, base, false);
            if list == NIL {
                continue;
            }
            if list == self.n[list].next {
                self.n[list].steiner = true;
            }
            queue.push(self.leftmost(list));
        }
        queue.sort_by(|&a, &b| {
            let (a, b) = (&self.n[a], &self.n[b]);
            a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal).then(a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
        });
        let mut outer = outer;
        for hole in queue {
            let bridge = self.find_hole_bridge(hole, outer);
            if bridge == NIL {
                continue;
            }
            let reverse = self.split_polygon(bridge, hole);
            let reverse_next = self.n[reverse].next;
            self.filter_points(reverse, reverse_next);
            let bridge_next = self.n[bridge].next;
            outer = self.filter_points(bridge, bridge_next);
        }
        outer
    }
}

/// Triangulates `outer` with `holes` cut out of it. Triangles index the points as `outer`, then each hole's, in order. Each triangle is
/// wound counter-clockwise (positive area in x, y).
pub fn triangulate(outer: &[Vec2], holes: &[Vec<Vec2>]) -> Vec<[usize; 3]> {
    let mut tris = Vec::new();
    if outer.len() < 3 {
        return tris;
    }
    let mut arena = Arena { n: Vec::with_capacity(outer.len() * 2) };
    let mut bases = Vec::with_capacity(holes.len());
    let mut at = outer.len();
    for hole in holes {
        bases.push(at);
        at += hole.len();
    }
    let outer_node = arena.linked_list(outer, 0, true);
    if outer_node == NIL || arena.n[outer_node].next == arena.n[outer_node].prev {
        return tris;
    }
    let outer_node = if holes.is_empty() { outer_node } else { arena.eliminate_holes(holes, &bases, outer_node) };
    arena.earcut_linked(outer_node, &mut tris, 0);
    // Make every triangle counter-clockwise.
    let all: Vec<Vec2> = outer.iter().copied().chain(holes.iter().flatten().copied()).collect();
    for t in tris.iter_mut() {
        let (a, b, c) = (all[t[0]], all[t[1]], all[t[2]]);
        if (b - a).perp_dot(c - a) < 0.0 {
            t.swap(1, 2);
        }
    }
    tris
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area_of(tris: &[[usize; 3]], pts: &[Vec2]) -> f32 {
        tris.iter().map(|t| 0.5 * (pts[t[1]] - pts[t[0]]).perp_dot(pts[t[2]] - pts[t[0]])).sum()
    }

    #[test]
    fn a_square_is_two_triangles() {
        let sq = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)];
        let t = triangulate(&sq, &[]);
        assert_eq!(t.len(), 2);
        assert!((area_of(&t, &sq) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_hole_is_cut_out() {
        let outer = vec![Vec2::new(0.0, 0.0), Vec2::new(4.0, 0.0), Vec2::new(4.0, 4.0), Vec2::new(0.0, 4.0)];
        let hole = vec![Vec2::new(1.0, 1.0), Vec2::new(1.0, 3.0), Vec2::new(3.0, 3.0), Vec2::new(3.0, 1.0)];
        let t = triangulate(&outer, &[hole.clone()]);
        let all: Vec<Vec2> = outer.iter().chain(hole.iter()).copied().collect();
        assert!((area_of(&t, &all) - 12.0).abs() < 1e-3, "{}", area_of(&t, &all));
        assert!(t.iter().all(|t| (all[t[1]] - all[t[0]]).perp_dot(all[t[2]] - all[t[0]]) > 0.0));
    }

    #[test]
    fn a_concave_outline_keeps_its_area() {
        // An L shape: area 3.
        let l = [Vec2::new(0.0, 0.0), Vec2::new(2.0, 0.0), Vec2::new(2.0, 1.0), Vec2::new(1.0, 1.0), Vec2::new(1.0, 2.0), Vec2::new(0.0, 2.0)];
        let t = triangulate(&l, &[]);
        assert_eq!(t.len(), 4);
        assert!((area_of(&t, &l) - 3.0).abs() < 1e-5);
    }
}
