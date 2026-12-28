//! The screen as a grid of squares, one per model token: which of them differ from what the other side already has
//! (`Diff`), and how the other side brings its copy up to date from that (`apply`).

use crate::vision::Image;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::ops::Range;

/// Pixels per model token, on each side.
pub const UNIT: usize = 32;

/// Normalized screen bounding box `[x0, y0, x1, y1]` in `0..=1000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rect {
    pub box_1000: [u16; 4],
    /// True when produced by an on-demand `Action::Zoom` call (magnified local inspection region).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub zoomed: bool,
}

impl Rect {
    pub const FULL: Self = Self { box_1000: [0, 0, 1000, 1000], zoomed: false };

    /// Maps crop-local `0..=1000` coordinates to full-screen `0..=1000` coordinates.
    pub fn map(self, (rx, ry): (u16, u16)) -> (u16, u16) {
        let [x0, y0, x1, y1] = self.box_1000;
        let x = x0 as u32 + (rx as u32 * (x1 - x0) as u32 + 500) / 1000;
        let y = y0 as u32 + (ry as u32 * (y1 - y0) as u32 + 500) / 1000;
        (x.min(1000) as u16, y.min(1000) as u16)
    }

    pub fn contains(self, (x, y): (u16, u16)) -> bool {
        let [x0, y0, x1, y1] = self.box_1000;
        x >= x0 && x <= x1 && y >= y0 && y <= y1
    }

    /// Maps full-screen `0..=1000` coordinates into crop-local `0..=1000` coordinates if inside this rect.
    pub fn unmap(self, (x, y): (u16, u16)) -> Option<(u16, u16)> {
        let [x0, y0, x1, y1] = self.box_1000;
        if !self.contains((x, y)) || x1 <= x0 || y1 <= y0 {
            return None;
        }
        let rx = ((x - x0) as u32 * 1000 + (x1 - x0) as u32 / 2) / (x1 - x0) as u32;
        let ry = ((y - y0) as u32 * 1000 + (y1 - y0) as u32 / 2) / (y1 - y0) as u32;
        Some((rx.min(1000) as u16, ry.min(1000) as u16))
    }
}

/// One rectangular changed region on the square grid, with its normalized screen bounding box.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub cols: Range<usize>,
    pub rows: Range<usize>,
    pub rect: Rect,
}

impl Region {
    pub fn squares(&self) -> usize {
        self.cols.len() * self.rows.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegionConfig {
    /// Maximum empty squares bridged between two changed squares in the same component.
    pub gap: usize,
    /// Padding squares added on each side of a component (clamped to screen bounds) to keep nearby labels visible.
    pub pad: usize,
    /// Maximum number of rectangular crops emitted per frame update.
    pub max_regions: usize,
    /// Fall back to a full-frame update when total cropped area reaches this fraction of the screen.
    pub fallback_ratio: f32,
}

impl Default for RegionConfig {
    fn default() -> Self {
        Self { gap: 2, pad: 1, max_regions: 3, fallback_ratio: 0.50 }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionPlan {
    None,
    Full,
    Crops(Vec<Region>),
}

/// Groups changed square indices into 1..=`max_regions` tight, padded rectangular crops, or falls back to `Full`
/// when total cropped area covers at least `fallback_ratio` of the screen.
pub fn cluster_regions(changed: &[usize], cols: usize, rows: usize, cfg: RegionConfig) -> RegionPlan {
    if changed.is_empty() || cols == 0 || rows == 0 {
        return RegionPlan::None;
    }
    let total = cols * rows;
    if changed.len() as f32 >= cfg.fallback_ratio * total as f32 {
        return RegionPlan::Full;
    }
    let mut grid = vec![false; total];
    let mut seeds = Vec::with_capacity(changed.len());
    for &s in changed {
        if s < total && !grid[s] {
            grid[s] = true;
            seeds.push(s);
        }
    }
    if seeds.is_empty() {
        return RegionPlan::None;
    }
    let reach = cfg.gap + 1;
    let mut boxes: Vec<[usize; 4]> = vec![];
    let mut stack = vec![];
    for start in seeds {
        if !grid[start] {
            continue;
        }
        grid[start] = false;
        stack.push(start);
        let (mut c0, mut c1, mut r0, mut r1) = (start % cols, start % cols, start / cols, start / cols);
        while let Some(idx) = stack.pop() {
            let (cx, cy) = (idx % cols, idx / cols);
            (c0, c1, r0, r1) = (c0.min(cx), c1.max(cx), r0.min(cy), r1.max(cy));
            for ny in cy.saturating_sub(reach)..=(cy + reach).min(rows - 1) {
                for nx in cx.saturating_sub(reach)..=(cx + reach).min(cols - 1) {
                    let nb = ny * cols + nx;
                    if grid[nb] {
                        grid[nb] = false;
                        stack.push(nb);
                    }
                }
            }
        }
        boxes.push([
            c0.saturating_sub(cfg.pad),
            (c1 + 1 + cfg.pad).min(cols),
            r0.saturating_sub(cfg.pad),
            (r1 + 1 + cfg.pad).min(rows),
        ]);
    }

    let area = |b: [usize; 4]| (b[1] - b[0]) * (b[3] - b[2]);
    let unite = |a: [usize; 4], b: [usize; 4]| [a[0].min(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].max(b[3])];
    let overlaps = |a: [usize; 4], b: [usize; 4]| a[0] < b[1] && b[0] < a[1] && a[2] < b[3] && b[2] < a[3];

    let merge_overlaps = |boxes: &mut Vec<[usize; 4]>, cheap_ratio: bool| loop {
        let mut merged = None;
        'outer: for i in 0..boxes.len() {
            for j in i + 1..boxes.len() {
                let u = unite(boxes[i], boxes[j]);
                if overlaps(boxes[i], boxes[j]) || (cheap_ratio && area(u) * 4 <= 5 * (area(boxes[i]) + area(boxes[j]))) {
                    merged = Some((i, j, u));
                    break 'outer;
                }
            }
        }
        let Some((i, j, u)) = merged else { break };
        boxes[i] = u;
        boxes.swap_remove(j);
    };

    // Merge any overlapping boxes or pairs whose union wastes <= 25% extra area.
    merge_overlaps(&mut boxes, true);

    // Cap at `max_regions` by greedily merging the pair with smallest added area, then re-merging any new overlaps.
    let cap = cfg.max_regions.max(1);
    while boxes.len() > cap {
        let mut best: Option<(usize, usize, usize, [usize; 4])> = None;
        for i in 0..boxes.len() {
            for j in i + 1..boxes.len() {
                let u = unite(boxes[i], boxes[j]);
                let added = area(u).saturating_sub(area(boxes[i]) + area(boxes[j]));
                if best.is_none_or(|b| added < b.0) {
                    best = Some((added, i, j, u));
                }
            }
        }
        let (_, i, j, u) = best.unwrap();
        boxes[i] = u;
        boxes.swap_remove(j);
        merge_overlaps(&mut boxes, false);
    }

    let crop_total: usize = boxes.iter().copied().map(area).sum();
    if crop_total as f32 >= cfg.fallback_ratio * total as f32 {
        return RegionPlan::Full;
    }
    boxes.sort_unstable_by_key(|b| (b[2], b[0]));
    let norm = |v: usize, max: usize| ((v * 1000 + max / 2) / max).min(1000) as u16;
    let regions = boxes
        .into_iter()
        .map(|[c0, c1, r0, r1]| Region {
            cols: c0..c1,
            rows: r0..r1,
            rect: Rect { box_1000: [norm(c0, cols), norm(r0, rows), norm(c1, cols), norm(r1, rows)], zoomed: false },
        })
        .collect();
    RegionPlan::Crops(regions)
}

/// For each square of `unit` x `unit` pixels, row by row: how far it is from the same square of the other picture, as
/// the root-mean-square difference of its values, 0 to 255. A typed letter comes to about 30, a faint flicker of every
/// pixel to its own size, and no change to exactly 0.
pub fn distance(a: &Image, b: &Image, unit: usize) -> Vec<f32> {
    assert!((a.width, a.height) == (b.width, b.height), "the pictures differ in size");
    assert!(a.width.is_multiple_of(unit) && a.height.is_multiple_of(unit), "the picture is not a whole number of squares");
    let cols = a.width / unit;
    let mut sums = vec![0u32; cols * (a.height / unit)];
    let row_bytes = a.width * 3;
    for y in 0..a.height {
        let (ra, rb) = (&a.rgb[y * row_bytes..][..row_bytes], &b.rgb[y * row_bytes..][..row_bytes]);
        if ra == rb {
            continue;
        }
        for (col, (sa, sb)) in ra.chunks_exact(unit * 3).zip(rb.chunks_exact(unit * 3)).enumerate() {
            sums[y / unit * cols + col] += sa.iter().zip(sb).map(|(x, y)| (x.abs_diff(*y) as u32).pow(2)).sum::<u32>();
        }
    }
    let values = (unit * unit * 3) as f32;
    sums.iter().map(|s| (*s as f32 / values).sqrt()).collect()
}

/// A part of the screen that moved without changing: each pixel in this area now shows what was `dx` pixels to its
/// right and `dy` pixels below it (to its left or above it if negative). Scrolling a page down gives a positive `dy`,
/// and dragging a window to the right a negative `dx`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Move {
    pub x: Range<usize>,
    pub y: Range<usize>,
    pub dx: isize,
    pub dy: isize,
}

/// What saying "this moved" costs, counted in squares. A move has to save more than this to be worth saying.
const MOVE_COST: i32 = 8;

/// The positions in `0..size` that have another one `by` further on.
fn reach(size: usize, by: isize) -> Range<usize> {
    let size = size as isize;
    (-by).clamp(0, size) as usize..(size - by).clamp(0, size) as usize
}

/// The picture as it would be if all of it had moved: each pixel holds what was `dx` to its right and `dy` below it,
/// and keeps what it had where the picture does not reach that far.
fn displaced(a: &Image, (dx, dy): (isize, isize)) -> Image {
    let mut out = a.clone();
    let (xs, row_bytes) = (reach(a.width, dx), a.width * 3);
    for y in reach(a.height, dy) {
        let from = (y as isize + dy) as usize * row_bytes + (xs.start as isize + dx) as usize * 3;
        out.rgb[y * row_bytes + xs.start * 3..y * row_bytes + xs.end * 3].copy_from_slice(&a.rgb[from..from + xs.len() * 3]);
    }
    out
}

/// The move that saves the most squares, if any saves more than it costs, and the model's copy as displaced by it.
///
/// Scrolling a page or dragging a window changes every square under it although nothing in it is new. The offset is
/// proposed by `likely_offset`. Whether it is any good is then measured and not assumed: the area is the rectangle of
/// squares in which the displaced copy saves the most, where every square that no longer needs sending counts for it,
/// and every square the move would spoil, such as a header that stayed in place, counts against it.
fn find_move(had: &Image, known: &[Option<u64>], powers: &[u64], now: &Image, threshold: f32, far: &[f32]) -> Option<(Move, Image)> {
    let unit = powers.len();
    // With this few squares to send, no move could save more than it costs.
    if far.iter().filter(|d| **d > threshold).count() as i32 <= MOVE_COST {
        return None;
    }
    let by = likely_offset(known, powers, now, threshold, far)?;
    let from = displaced(had, by);
    let after = distance(&from, now, unit);
    let gain: Vec<i32> = far.iter().zip(&after).map(|(a, b)| (*a > threshold) as i32 - (*b > threshold) as i32).collect();
    let (saved, rows, cols) = best_rectangle(&gain, now.width / unit);
    (saved > MOVE_COST).then(|| (grown(cols.start * unit..cols.end * unit, rows.start * unit..rows.end * unit, by, &from, had, now), from))
}

/// The edges of a page or a window seldom fall on the edges of squares. Each side of the area moves out over the lines
/// of pixels that the same move explains, as far as the last one that changed. Blank lines between lines of text are
/// explained without having changed, so they are passed over but never end the area.
fn grown(x: Range<usize>, y: Range<usize>, (dx, dy): (isize, isize), from: &Image, had: &Image, now: &Image) -> Move {
    // Only pixels that have somewhere to have come from.
    let (wide, high) = (reach(now.width, dx), reach(now.height, dy));
    let (mut x, mut y) = (x.start.max(wide.start)..x.end.min(wide.end), y.start.max(high.start)..y.end.min(high.end));
    let check_line = |xs: Range<usize>, ys: Range<usize>| -> Option<bool> {
        let mut any_changed = false;
        for row in ys {
            let base = row * now.width;
            for col in xs.clone() {
                let p = (base + col) * 3;
                let cur = &now.rgb[p..p + 3];
                if cur != &from.rgb[p..p + 3] {
                    return None;
                }
                any_changed |= cur != &had.rgb[p..p + 3];
            }
        }
        Some(any_changed)
    };
    let take = |lines: &mut dyn Iterator<Item = (Range<usize>, Range<usize>)>| {
        let mut kept = 0;
        for (i, (xs, ys)) in lines.enumerate() {
            match check_line(xs, ys) {
                None => break,
                Some(true) => kept = i + 1,
                Some(false) => {}
            }
        }
        kept
    };
    loop {
        let before = (x.clone(), y.clone());
        x.start -= take(&mut (wide.start..x.start).rev().map(|c| (c..c + 1, y.clone())));
        x.end += take(&mut (x.end..wide.end).map(|c| (c..c + 1, y.clone())));
        y.start -= take(&mut (high.start..y.start).rev().map(|r| (x.clone(), r..r + 1)));
        y.end += take(&mut (y.end..high.end).map(|r| (x.clone(), r..r + 1)));
        if before == (x.clone(), y.clone()) {
            return Move { x, y, dx, dy };
        }
    }
}

/// A square of pixels as one number, to find it again somewhere else. It is built so that the number for the square
/// one pixel along, or one pixel down, follows from it in one step: a row is the sum of its pixels times powers of
/// ACROSS, and a square the sum of its rows times powers of DOWN.
const ACROSS: u64 = 0x100000001b3;
const DOWN: u64 = 0x9e3779b97f4a7c15;

fn pixel(p: &[u8; 3]) -> u64 {
    u32::from_le_bytes([p[0], p[1], p[2], 0]) as u64
}

/// The powers of ACROSS for a row of `unit` pixels, the highest first.
fn powers(unit: usize) -> Vec<u64> {
    (0..unit as u32).rev().map(|i| ACROSS.wrapping_pow(i)).collect()
}

/// The number of the square whose corner is at `x`, `y`. A square of a single colour could have come from anywhere,
/// so it has none.
fn number(image: &Image, powers: &[u64], x: usize, y: usize) -> Option<u64> {
    let unit = powers.len();
    let rows = (y..y + unit).map(|y| &image.rgb[(y * image.width + x) * 3..][..unit * 3]);
    let first = &image.rgb[(y * image.width + x) * 3..][..3];
    let run = |row: &[u8]| row.as_chunks().0.iter().zip(powers).fold(0u64, |n, (p, power)| n.wrapping_add(pixel(p).wrapping_mul(*power)));
    rows.clone().any(|row| row.as_chunks::<3>().0.iter().any(|p| p != first)).then(|| rows.fold(0u64, |n, row| n.wrapping_mul(DOWN).wrapping_add(run(row))))
}

/// A square that is found in more places than this could have come from any of them, so it does not vote.
const ALIKE: usize = 8;

/// The offset, across and down, that most of what changed agrees on.
///
/// `known` holds the number of each of the model's squares. Everything that changed lies inside one rectangle of the
/// new picture, and every place in that rectangle is asked the same question: is the square of pixels that starts here
/// one of the model's squares? Each time it is, that is one vote for the offset from here to where the model has it.
/// Something that moved votes for the same offset with every square in it, and anything else scatters its votes.
///
/// This only proposes. `find_move` then counts what the offset would save, so a poor proposal costs time and nothing
/// else.
fn likely_offset(known: &[Option<u64>], powers: &[u64], now: &Image, threshold: f32, far: &[f32]) -> Option<(isize, isize)> {
    let (unit, width) = (powers.len(), now.width);
    let cols = width / unit;
    let mut known: Vec<(u64, usize)> = known.iter().enumerate().filter_map(|(i, n)| Some(((*n)?, i))).collect();
    known.sort_unstable();
    // Nearly every place holds none of the model's squares, and this says so in one step.
    let slot = |n: u64| (n.wrapping_mul(0x9e3779b97f4a7c15) >> 46) as usize;
    let mut seen = vec![0u64; (1 << 18) / 64];
    for k in &known {
        seen[slot(k.0) / 64] |= 1 << (slot(k.0) % 64);
    }

    // The rectangle that holds everything that changed, as far as a whole square still fits.
    let (mut min_c, mut max_c, mut min_r, mut max_r) = (usize::MAX, 0, usize::MAX, 0);
    for (i, &d) in far.iter().enumerate() {
        if d > threshold {
            let (c, r) = (i % cols, i / cols);
            (min_c, max_c, min_r, max_r) = (min_c.min(c), max_c.max(c), min_r.min(r), max_r.max(r));
        }
    }
    if min_c == usize::MAX {
        return None;
    }
    let across = min_c * unit..((max_c + 1) * unit).min(width - unit + 1);
    let down = min_r * unit..((max_r + 1) * unit).min(now.height - unit + 1);
    // Where each of the model's squares was found, by the first of those alike, and how often.
    let (mut places, mut found) = (vec![], vec![0usize; known.len()]);
    let (out_across, out_down) = (powers[0], DOWN.wrapping_pow(unit as u32 - 1));
    // For each place across: the numbers of the last `unit` rows that start there, and of the square they make up.
    let (mut rows, mut squares) = (vec![0u64; unit * across.len()], vec![0u64; across.len()]);
    // One row of the picture, pixel by pixel, and a nought after it.
    let mut line = vec![0u64; across.len() + unit];
    for y in down.start..down.end + unit - 1 {
        let row = &now.rgb[(y * width + across.start) * 3..][..(line.len() - 1) * 3];
        line.iter_mut().zip(row.as_chunks().0).for_each(|(value, p)| *value = pixel(p));
        let leaving = &mut rows[y % unit * across.len()..][..across.len()];
        let whole = y + 1 >= down.start + unit;
        let mut n = line.iter().zip(powers).fold(0u64, |n, (p, power)| n.wrapping_add(p.wrapping_mul(*power)));
        for (i, ((square, left), (out, into))) in squares.iter_mut().zip(leaving).zip(line.iter().zip(&line[unit..])).enumerate() {
            *square = square.wrapping_sub(left.wrapping_mul(out_down)).wrapping_mul(DOWN).wrapping_add(n);
            *left = n;
            if whole && seen[slot(*square) / 64] >> (slot(*square) % 64) & 1 == 1 {
                let first = known.partition_point(|k| k.0 < *square);
                if known.get(first).is_some_and(|k| k.0 == *square) {
                    found[first] += 1;
                    if found[first] <= ALIKE {
                        places.push((first, across.start + i, y + 1 - unit));
                    }
                }
            }
            n = n.wrapping_sub(out.wrapping_mul(out_across)).wrapping_mul(ACROSS).wrapping_add(*into);
        }
    }
    let mut votes: Vec<(isize, isize)> = vec![];
    for (first, x, y) in places.into_iter().filter(|p| found[p.0] <= ALIKE) {
        for k in known[first..].iter().take_while(|k| k.0 == known[first].0) {
            let has = (k.1 % cols * unit, k.1 / cols * unit);
            // A square that is still where the model has it is no news.
            if has != (x, y) {
                votes.push((has.0 as isize - x as isize, has.1 as isize - y as isize));
            }
        }
    }
    votes.sort_unstable();
    votes.chunk_by(|a, b| a == b).max_by_key(|same| same.len()).map(|most| most[0])
}

/// The rectangle with the largest sum, and of those the smallest: the sum, its rows and its columns. An empty one if
/// nothing is above zero.
fn best_rectangle(gain: &[i32], cols: usize) -> (i32, Range<usize>, Range<usize>) {
    let mut best = (0, 0..0, 0..0);
    for top in 0..gain.len() / cols {
        let mut sums = vec![0; cols];
        for bottom in top..gain.len() / cols {
            let (mut run, mut from) = (0, 0);
            for (c, sum) in sums.iter_mut().enumerate() {
                *sum += gain[bottom * cols + c];
                if run <= 0 {
                    (run, from) = (0, c);
                }
                run += *sum;
                let smaller = (bottom + 1 - top) * (c + 1 - from) < best.1.len() * best.2.len();
                if run > best.0 || (run == best.0 && run > 0 && smaller) {
                    best = (run, top..bottom + 1, from..c + 1);
                }
            }
        }
    }
    best
}

/// What to send for one frame: first the move, if there is one, and then the squares, counted row by row, most
/// pressing first.
#[derive(Clone, Debug, PartialEq)]
pub struct Update {
    pub moved: Option<Move>,
    pub squares: Vec<usize>,
}

/// Chooses which squares of the screen to send: those that differ enough from what the model already has.
///
/// A square is owed once its `distance` from the copy the model was last sent passes `threshold`. Each frame sends up
/// to `budget` owed squares, chosen the longest-waiting first and then the most different, and gives them in reading
/// order: left to right, top row first. That is the order a whole picture comes in, and the model's recurrent layers
/// know a token's place only by the order it arrives in.
///
/// Because the comparison is with what was sent, and not with the frame before:
/// - a slow fade adds up until it is sent, so nothing is lost;
/// - a square that changes back before its turn is owed nothing;
/// - with `n` squares owed, every one of them is sent within `n / budget` frames, whatever else keeps changing.
///
/// Before that comparison, an area that only moved is moved in the model's copy too: see `find_move`. The model is told
/// the area and how far it moved, across and down, and then only what the move did not explain is owed.
#[derive(Clone)]
pub struct Diff {
    unit: usize,
    threshold: f32,
    budget: usize,
    /// The screen as the model knows it.
    sent: Option<Image>,
    /// The number of each square of that copy, as `number` gives it, kept up as squares are sent.
    known: Vec<Option<u64>>,
    powers: Vec<u64>,
    /// For each square, how many frames it has been owed.
    waited: Vec<u32>,
    left: usize,
    moves: bool,
}

impl Diff {
    pub fn new(unit: usize, threshold: f32, budget: usize) -> Self {
        Self { unit, threshold, budget, sent: None, known: vec![], powers: powers(unit), waited: vec![], left: 0, moves: true }
    }

    /// For comparison only: never says that anything moved.
    pub fn without_moves(mut self) -> Self {
        self.moves = false;
        self
    }

    /// What to send for this picture. The first picture, or one of a new size, is sent whole.
    pub fn frame(&mut self, image: &Image) -> Update {
        let Some(sent) = self.sent.as_mut().filter(|s| (s.width, s.height) == (image.width, image.height)) else {
            let cols = image.width / self.unit;
            let all = cols * (image.height / self.unit);
            self.known = (0..all).map(|i| number(image, &self.powers, i % cols * self.unit, i / cols * self.unit)).collect();
            (self.sent, self.waited, self.left) = (Some(image.clone()), vec![0; all], 0);
            return Update { moved: None, squares: (0..all).collect() };
        };
        let mut far = distance(sent, image, self.unit);
        let (unit, cols) = (self.unit, image.width / self.unit);
        let found = if self.moves { find_move(sent, &self.known, &self.powers, image, self.threshold, &far) } else { None };
        if let Some((m, from)) = &found {
            for y in m.y.clone() {
                let part = (y * image.width + m.x.start) * 3..(y * image.width + m.x.end) * 3;
                sent.rgb[part.clone()].copy_from_slice(&from.rgb[part]);
            }
            for i in (m.y.start / unit..m.y.end.div_ceil(unit)).flat_map(|r| (m.x.start / unit..m.x.end.div_ceil(unit)).map(move |c| r * cols + c)) {
                self.known[i] = number(sent, &self.powers, i % cols * unit, i / cols * unit);
            }
            far = distance(sent, image, unit);
        }
        let mut owed = vec![];
        for (i, d) in far.iter().enumerate() {
            self.waited[i] = if *d > self.threshold { self.waited[i] + 1 } else { 0 };
            if *d > self.threshold {
                owed.push(i);
            }
        }
        self.left = owed.len().saturating_sub(self.budget);
        if self.left > 0 {
            let cmp = |a: &usize, b: &usize| self.waited[*b].cmp(&self.waited[*a]).then(far[*b].total_cmp(&far[*a])).then(a.cmp(b));
            owed.select_nth_unstable_by(self.budget, cmp);
            owed.truncate(self.budget);
            owed.sort_unstable();
        }
        let (side, row_bytes) = (unit * 3, image.width * 3);
        for &i in &owed {
            for y in i / cols * unit..(i / cols + 1) * unit {
                let at = y * row_bytes + i % cols * side;
                sent.rgb[at..at + side].copy_from_slice(&image.rgb[at..at + side]);
            }
            self.known[i] = number(sent, &self.powers, i % cols * unit, i / cols * unit);
            self.waited[i] = 0;
        }
        Update { moved: found.map(|f| f.0), squares: owed }
    }

    /// How many owed squares the last frame left for later, for want of budget.
    pub fn left(&self) -> usize {
        self.left
    }

    /// The screen as the other side has it.
    pub fn has(&self) -> Option<&Image> {
        self.sent.as_ref()
    }

    /// Brings the entire stored screen into exact sync with `image` (used after sending a full-screen refresh).
    pub fn sync_full(&mut self, image: &Image) {
        let cols = image.width / self.unit;
        let all = cols * (image.height / self.unit);
        self.known = (0..all).map(|i| number(image, &self.powers, i % cols * self.unit, i / cols * self.unit)).collect();
        (self.sent, self.waited, self.left) = (Some(image.clone()), vec![0; all], 0);
    }

    /// Brings all squares inside `cols x rows` into exact sync with `image` (used after sending a padded crop).
    pub fn sync_region(&mut self, image: &Image, cols_range: Range<usize>, rows_range: Range<usize>) {
        let Some(sent) = self.sent.as_mut().filter(|s| (s.width, s.height) == (image.width, image.height)) else {
            return;
        };
        let (unit, cols, rows) = (self.unit, image.width / self.unit, image.height / self.unit);
        let (side, row_bytes) = (unit * 3, image.width * 3);
        let r_end = rows_range.end.min(rows);
        let c_end = cols_range.end.min(cols);
        for r in rows_range.start.min(r_end)..r_end {
            for c in cols_range.start.min(c_end)..c_end {
                let i = r * cols + c;
                for y in r * unit..(r + 1) * unit {
                    let at = y * row_bytes + c * side;
                    sent.rgb[at..at + side].copy_from_slice(&image.rgb[at..at + side]);
                }
                self.known[i] = number(sent, &self.powers, c * unit, r * unit);
                self.waited[i] = 0;
            }
        }
    }
}

impl Update {
    pub fn is_empty(&self) -> bool {
        self.moved.is_none() && self.squares.is_empty()
    }
}

/// The pixels of these squares and nothing else, packed side by side in the order given, in rows as wide as the
/// picture. All the squares of a picture, in order, give the picture itself.
pub fn cut(image: &Image, squares: &[usize], unit: usize) -> Image {
    let (cols, side) = (image.width / unit, unit * 3);
    let mut out = Image { width: cols * unit, height: squares.len().div_ceil(cols) * unit, rgb: vec![0; squares.len().div_ceil(cols) * unit * cols * side] };
    for (n, &i) in squares.iter().enumerate() {
        for line in 0..unit {
            let from = ((i / cols * unit + line) * image.width + i % cols * unit) * 3;
            let to = ((n / cols * unit + line) * out.width + n % cols * unit) * 3;
            out.rgb[to..to + side].copy_from_slice(&image.rgb[from..from + side]);
        }
    }
    out
}

/// The receiving end of `Diff`: brings a copy of the screen up to date from an update and the pixels `cut` for it.
/// First the move, then the squares. Whoever applies every update has exactly the picture each one was made from.
///
/// The update may come from outside, so anything that does not fit the screen is refused and nothing is changed.
pub fn apply(screen: &mut Image, update: &Update, pixels: &Image, unit: usize) -> Result<()> {
    let (cols, side, row_bytes) = (screen.width / unit, unit * 3, screen.width * 3);
    ensure!(update.squares.iter().all(|i| *i < cols * (screen.height / unit)), "a square is off the screen");
    ensure!((pixels.width, pixels.height) == (cols * unit, update.squares.len().div_ceil(cols) * unit), "the pixels do not match the squares");
    if let Some(m) = &update.moved {
        let fits = |r: &Range<usize>, by: isize, size: usize| r.start <= r.end && r.end <= size && r.start as isize + by >= 0 && r.end as isize + by <= size as isize;
        ensure!(fits(&m.x, m.dx, screen.width) && fits(&m.y, m.dy, screen.height), "a move points off the screen");
        let len = m.x.len() * 3;
        let mut copy_row = |y: usize| {
            let from = (y as isize + m.dy) as usize * row_bytes + (m.x.start as isize + m.dx) as usize * 3;
            let to = y * row_bytes + m.x.start * 3;
            screen.rgb.copy_within(from..from + len, to);
        };
        if m.dy < 0 {
            m.y.clone().rev().for_each(&mut copy_row);
        } else {
            m.y.clone().for_each(&mut copy_row);
        }
    }
    for (n, &i) in update.squares.iter().enumerate() {
        for line in 0..unit {
            let from = ((n / cols * unit + line) * pixels.width + n % cols * unit) * 3;
            let to = (i / cols * unit + line) * row_bytes + i % cols * side;
            screen.rgb[to..to + side].copy_from_slice(&pixels.rgb[from..from + side]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grey picture of 4 x 2 squares, with the given squares set to a value.
    fn picture(squares: &[(usize, u8)]) -> Image {
        let mut p = Image::new(128, 64, vec![100; 128 * 64 * 3]).unwrap();
        for &(i, value) in squares {
            for y in i / 4 * 32..(i / 4 + 1) * 32 {
                p.rgb[(y * 128 + i % 4 * 32) * 3..][..96].fill(value);
            }
        }
        p
    }

    #[test]
    fn distance_is_the_size_of_the_difference() {
        let (a, mut b) = (picture(&[]), picture(&[(1, 110)]));
        // One value of one pixel of square 6: sqrt(100 * 100 / (32 * 32 * 3)).
        b.rgb[(40 * 128 + 70) * 3] = 200;
        let d = distance(&a, &b, 32);
        assert_eq!((d[0], d[1], d.len()), (0.0, 10.0, 8));
        assert!((d[6] - 1.804).abs() < 0.001, "{}", d[6]);
    }

    #[test]
    fn only_what_changed_is_sent() {
        let mut d = Diff::new(32, 4.0, usize::MAX);
        assert_eq!(d.frame(&picture(&[])).squares, (0..8).collect::<Vec<_>>(), "the first picture is sent whole");
        assert_eq!(d.frame(&picture(&[])).squares, [0usize; 0]);
        assert_eq!(d.frame(&picture(&[(5, 30)])).squares, [5]);
        assert_eq!(d.frame(&picture(&[(5, 30)])).squares, [0usize; 0], "the model has it now");
        // A change under the threshold is not sent. What is sent comes in reading order, whichever is more different.
        assert_eq!(d.frame(&picture(&[(5, 30), (2, 120), (3, 200), (7, 103)])).squares, [2, 3]);
        assert_eq!(d.frame(&picture(&[])).squares, [2, 3, 5], "changing back is a change");
        assert_eq!(d.frame(&Image::new(64, 64, vec![0; 64 * 64 * 3]).unwrap()).squares, [0, 1, 2, 3], "a new size starts over");
    }

    /// Compared with the frame before, each step would be too small to send, and the model would never see the fade.
    #[test]
    fn a_slow_fade_adds_up_until_it_is_sent() {
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&picture(&[]));
        let sent: Vec<usize> = (1..=10).map(|step| d.frame(&picture(&[(0, 100 + step * 3)])).squares.len()).collect();
        assert_eq!(sent, [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn a_square_that_changes_back_before_its_turn_is_owed_nothing() {
        let mut d = Diff::new(32, 4.0, 1);
        d.frame(&picture(&[]));
        assert_eq!((d.frame(&picture(&[(0, 200), (1, 120)])).squares, d.left()), (vec![0], 1));
        assert_eq!((d.frame(&picture(&[(0, 200)])).squares, d.left()), (vec![], 0));
    }

    /// Squares 0 to 3 change in every frame, like a video, and are more different than square 6, which changed once. With room for two squares a frame, square 6 still gets its turn within three frames.
    #[test]
    fn nothing_waits_longer_than_the_backlog_takes_to_send() {
        let mut d = Diff::new(32, 4.0, 2);
        d.frame(&picture(&[]));
        let mut sent = vec![];
        for f in 0..12u8 {
            let video = (0..4).map(|i| (i, f * 20));
            sent.push(d.frame(&picture(&video.chain([(6, 110)]).collect::<Vec<_>>())).squares);
            assert_eq!(sent[f as usize].len(), 2, "the budget holds: {sent:?}");
        }
        assert_eq!(sent.iter().position(|s| s.contains(&6)), Some(2), "{sent:?}");
        assert_eq!(sent.iter().flatten().filter(|i| **i == 6).count(), 1, "{sent:?}");
        // The video's squares share what is left, and none goes without for more than two frames.
        for i in 0..4 {
            let turns: Vec<usize> = (0..12).filter(|f| sent[*f].contains(&i)).collect();
            assert!(turns.windows(2).all(|w| w[1] - w[0] <= 3) && turns.len() >= 5, "square {i}: {turns:?}");
        }
    }

    /// A screen of 8 x 8 squares. Columns 1 to 4 hold a page of text-like marks, scrolled down by `scrolled` pixels,
    /// under a header one square high that stays where it is. Around it is a desktop that is darker towards the top.
    fn page(scrolled: usize) -> Image {
        page_at(32, scrolled)
    }

    /// The same with the page's left edge at `left`, which need not be the edge of a square.
    fn page_at(left: usize, scrolled: usize) -> Image {
        let mut p = Image::new(256, 256, (0..256 * 256 * 3).map(|i| 60 + (i / (256 * 3) / 2) as u8).collect()).unwrap();
        for y in 32..224 {
            for x in left..left + 128 {
                let line = if y < 64 { y } else { y + scrolled };
                let ink = y < 64 || (line % 11 > 3 && ((x / 2 * 2654435761) ^ (line / 2 * 40503)) % 5 < 2);
                p.rgb[(y * 256 + x) * 3..][..3].fill(if y < 64 { 200 } else if ink { 20 } else { 250 });
            }
        }
        p
    }

    /// The squares of the page that hold text, in rows 2 to 6.
    fn text(rows: Range<usize>) -> Vec<usize> {
        rows.flat_map(|r| (1..5).map(move |c| r * 8 + c)).collect()
    }

    fn sorted(mut squares: Vec<usize>) -> Vec<usize> {
        squares.sort_unstable();
        squares
    }

    #[test]
    fn a_scrolled_page_is_moved_and_only_the_new_part_is_sent() {
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&page(0));
        // 40 pixels is a square and a quarter, so the new part reaches into two rows of squares.
        let u = d.frame(&page(40));
        // What moved ends 40 pixels above the foot of the page, which is not the edge of a square.
        assert_eq!(u.moved, Some(Move { x: 32..160, y: 64..184, dx: 0, dy: 40 }));
        assert_eq!(sorted(u.squares), text(5..7));
        assert_eq!(d.frame(&page(40)), Update { moved: None, squares: vec![] }, "the model's copy is now exact");
        // And back up: what comes in at the top is new to the model, because it was written over.
        let u = d.frame(&page(0));
        assert_eq!((u.moved, sorted(u.squares)), (Some(Move { x: 32..160, y: 104..224, dx: 0, dy: -40 }), text(2..4)));
        assert_eq!(d.frame(&page(0)).squares, [0usize; 0]);
    }

    /// The page starts 8 pixels into a column of squares and ends 8 pixels into another. Those columns hold desktop as
    /// well as page, and are still not sent again.
    #[test]
    fn a_page_that_is_not_lined_up_with_the_squares_is_moved_to_the_pixel() {
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&page_at(40, 0));
        let u = d.frame(&page_at(40, 40));
        assert_eq!(u.moved, Some(Move { x: 40..168, y: 64..184, dx: 0, dy: 40 }));
        assert_eq!(sorted(u.squares), (5..7).flat_map(|r| (1..6).map(move |c| r * 8 + c)).collect::<Vec<_>>());
    }

    /// The page starts 12 pixels below the edge of a row of squares, and blank lines lie between its lines of text.
    /// What moved still reaches up to the header, across the blank lines.
    #[test]
    fn blank_lines_do_not_end_what_moved() {
        let lower = |scrolled: usize| {
            let mut p = page(scrolled);
            // Push the text down by 12 pixels and fill the gap with more header.
            p.rgb.copy_within(64 * 256 * 3..212 * 256 * 3, 76 * 256 * 3);
            for y in 64..76 {
                p.rgb[(y * 256 + 32) * 3..(y * 256 + 160) * 3].fill(200);
            }
            p
        };
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&lower(0));
        let u = d.frame(&lower(12));
        let m = u.moved.expect("a move");
        assert!((m.x.clone(), m.dx, m.dy) == (32..160, 0, 12) && (76..80).contains(&m.y.start), "{m:?}");
        assert_eq!(sorted(u.squares), text(6..7), "the row of squares with the header in it is not sent again");
    }

    /// Beside the page is a plain strip. Moving it would change nothing, so it is not counted as part of what moved.
    #[test]
    fn what_moved_does_not_spread_into_what_stayed_the_same() {
        let plain = |mut p: Image| {
            for y in 0..256 {
                p.rgb[y * 256 * 3..][..32 * 3].fill(77);
            }
            p
        };
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&plain(page(0)));
        assert_eq!(d.frame(&plain(page(40))).moved, Some(Move { x: 32..160, y: 64..184, dx: 0, dy: 40 }));
    }

    /// The same picture with across and down swapped.
    fn turned(p: &Image) -> Image {
        let rgb = (0..p.width).flat_map(|y| (0..p.height).flat_map(move |x| p.rgb[(x * p.width + y) * 3..][..3].to_vec())).collect();
        Image::new(p.height, p.width, rgb).unwrap()
    }

    /// Sideways is not a case of its own: the page of the tests above, lying on its side, gives the same answer lying
    /// on its side.
    #[test]
    fn a_page_scrolled_sideways_is_moved_the_same_way() {
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&turned(&page(0)));
        let u = d.frame(&turned(&page(40)));
        assert_eq!(u.moved, Some(Move { x: 64..184, y: 32..160, dx: 40, dy: 0 }));
        assert_eq!(sorted(u.squares), sorted(text(5..7).iter().map(|i| i % 8 * 8 + i / 8).collect()));
        assert_eq!(d.frame(&turned(&page(40))), Update { moved: None, squares: vec![] });
    }

    /// A screen of 8 x 8 squares with a window of 4 x 4 squares on a patterned desktop, its corner at `left`, `top`.
    fn desk(left: usize, top: usize) -> Image {
        let mut p = Image::new(256, 256, (0..256 * 256).flat_map(|i| [60 + ((i % 256 * 7 + i / 256 * 13) % 97) as u8; 3]).collect()).unwrap();
        for y in top..top + 128 {
            for x in left..left + 128 {
                let (u, v) = (x - left, y - top);
                let ink = v % 11 > 3 && ((u / 2 * 2654435761) ^ (v / 2 * 40503)) % 5 < 2;
                p.rgb[(y * 256 + x) * 3..][..3].fill(if ink { 20 } else { 250 });
            }
        }
        p
    }

    /// A window dragged 24 pixels right and 12 down. Every square under it changed. The window is moved to the pixel,
    /// and what is sent is the desktop it uncovered: a strip down its old left side and one along its old top.
    #[test]
    fn a_dragged_window_is_moved_and_only_what_it_uncovered_is_sent() {
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&desk(40, 50));
        let u = d.frame(&desk(64, 62));
        assert_eq!(u.moved, Some(Move { x: 64..192, y: 62..190, dx: -24, dy: -12 }));
        assert_eq!(sorted(u.squares), [9, 10, 11, 12, 13, 17, 25, 33, 41]);
        assert_eq!(d.frame(&desk(64, 62)), Update { moved: None, squares: vec![] }, "the model's copy is now exact");
        // Up and to the left by other amounts, where what it moves onto and what it leaves overlap.
        let u = d.frame(&desk(57, 23));
        assert_eq!((u.moved, u.squares.len()), (Some(Move { x: 57..185, y: 23..151, dx: 7, dy: 39 }), 11));
        assert_eq!(d.frame(&desk(57, 23)).squares, [0usize; 0]);
        // Without moves, all 25 squares the window touched before or after are sent.
        let mut d = Diff::new(32, 4.0, usize::MAX).without_moves();
        d.frame(&desk(40, 50));
        assert_eq!(d.frame(&desk(64, 62)).squares.len(), 25);
    }

    /// A page that fills the screen is scrolled up by 8 pixels, so its top 8 rows came from off the screen. Here they
    /// happen to be blank before and after, and nothing needs sending. What moved still starts below them: every pixel
    /// in it has somewhere on the screen to have come from.
    #[test]
    fn what_moved_is_only_what_has_somewhere_to_have_come_from() {
        let sheet = |scrolled: usize| {
            let ink = |x: usize, line: usize| !(100..116).contains(&line) && line % 11 > 3 && ((x / 2 * 2654435761) ^ (line / 2 * 40503)) % 5 < 2;
            let rgb = (0..256 * 256).flat_map(|i| [if ink(i % 256, i / 256 + scrolled) { 20 } else { 250 }; 3]).collect();
            Image::new(256, 256, rgb).unwrap()
        };
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&sheet(108));
        assert_eq!(d.frame(&sheet(100)), Update { moved: Some(Move { x: 0..256, y: 8..256, dx: 0, dy: -8 }), squares: vec![] });
        // Scrolled back down, the 8 rows that come in at the bottom are new, and their squares are sent.
        let u = d.frame(&sheet(108));
        assert_eq!((u.moved, sorted(u.squares)), (Some(Move { x: 0..256, y: 0..248, dx: 0, dy: 8 }), (56..64).collect()));
    }

    /// The page was not there in the first picture, so all of it reached the model as squares. It can still move later.
    #[test]
    fn what_was_sent_as_squares_can_move_later() {
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&Image::new(256, 256, vec![100; 256 * 256 * 3]).unwrap());
        let u = d.frame(&page(0));
        assert_eq!((u.moved, sorted(u.squares)), (None, (0..64).collect()));
        assert_eq!(d.frame(&page(40)).moved, Some(Move { x: 32..160, y: 64..184, dx: 0, dy: 40 }));
    }

    /// The page scrolls on a desktop full of detail, none of which changes, while a mark changes in each of two
    /// opposite corners. Most of what lies between the changes stayed where it was. It gets no say in what moved.
    #[test]
    fn what_stayed_where_it_was_has_no_say() {
        let screen = |scrolled: usize, mark: u8| {
            let mut p = page(scrolled);
            for (i, value) in p.rgb.iter_mut().enumerate() {
                let (x, y) = (i / 3 % 256, i / 3 / 256);
                if !(32..160).contains(&x) || !(32..224).contains(&y) {
                    *value = 60 + (((x * 2654435761) ^ (y * 40503)) % 97) as u8;
                }
            }
            for at in [0, 255 * 256 * 3 + 240 * 3] {
                p.rgb[at..at + 48].fill(mark);
            }
            p
        };
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&screen(0, 0));
        let u = d.frame(&screen(40, 255));
        assert_eq!(u.moved, Some(Move { x: 32..160, y: 64..184, dx: 0, dy: 40 }));
        assert_eq!(sorted(u.squares), [vec![0], text(5..7), vec![63]].concat());
    }

    #[test]
    fn without_moves_the_whole_page_is_sent() {
        let mut d = Diff::new(32, 4.0, usize::MAX).without_moves();
        d.frame(&page(0));
        let u = d.frame(&page(40));
        assert_eq!((u.moved, sorted(u.squares)), (None, text(2..7)));
    }

    /// New content that is not the old content somewhere else. Nothing is said to have moved, and all of it is sent.
    #[test]
    fn a_change_that_is_not_a_move_is_not_called_one() {
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&page(0));
        let u = d.frame(&page(5000));
        assert_eq!((u.moved, sorted(u.squares)), (None, text(2..7)));
        // A long scroll that leaves one row of squares in view: saying so would cost more than sending them.
        let u = d.frame(&page(5104));
        assert_eq!((u.moved, sorted(u.squares)), (None, text(2..7)));
        // The same for a short scroll of a small area.
        let mut small = picture(&[]);
        small.rgb[..128 * 16 * 3].fill(30);
        let mut d = Diff::new(32, 4.0, usize::MAX);
        d.frame(&small);
        small.rgb.copy_within(0..128 * 28 * 3, 128 * 4 * 3);
        assert_eq!(d.frame(&small), Update { moved: None, squares: vec![0, 1, 2, 3] });
    }

    #[test]
    fn the_best_rectangle_leaves_out_what_a_move_would_spoil() {
        // 4 columns. The top row would be spoiled, the rest saved, except one square that changes either way.
        let gain = [-1, -1, -1, -1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1];
        assert_eq!(best_rectangle(&gain, 4), (8, 1..4, 1..4));
        assert_eq!(best_rectangle(&[0, -1, 0, 0], 2), (0, 0..0, 0..0));
    }

    /// A receiver that applies every update has the screen exactly, whatever happened on it: nothing is lost on the
    /// way. Scrolling, dragging, a change of size and plain changes, one after another.
    #[test]
    fn applying_what_was_cut_rebuilds_the_screen() {
        let pictures = [page(0), page(40), page(40), page_at(40, 40), desk(40, 50), desk(64, 62), desk(57, 23), picture(&[]), picture(&[(5, 30)]), turned(&page(0)), turned(&page(40))];
        let (mut d, mut has, mut moves) = (Diff::new(32, 0.0, usize::MAX), None::<Image>, 0);
        for (n, p) in pictures.iter().enumerate() {
            let u = d.frame(p);
            let copy = has.get_or_insert_with(|| Image::new(p.width, p.height, vec![0; p.rgb.len()]).unwrap());
            if (copy.width, copy.height) != (p.width, p.height) {
                *copy = Image::new(p.width, p.height, vec![0; p.rgb.len()]).unwrap();
            }
            moves += u.moved.is_some() as usize;
            apply(copy, &u, &cut(p, &u.squares, 32), 32).unwrap();
            assert!(copy == p && d.has() == Some(p), "picture {n} did not arrive whole");
        }
        assert!(moves >= 4, "the test is meant to cover moves, and saw {moves}");
        assert!(cut(&page(40), &(0..64).collect::<Vec<_>>(), 32) == page(40), "all the squares in order are the picture");
    }

    #[test]
    fn an_update_that_does_not_fit_the_screen_is_refused() {
        let (was, none) = (page(0), Image::new(256, 0, vec![]).unwrap());
        let mut screen = was.clone();
        let moved = |x: Range<usize>, y: Range<usize>, dx, dy| Update { moved: Some(Move { x, y, dx, dy }), squares: vec![] };
        for bad in [moved(0..256, 0..256, 0, 1), moved(0..256, 0..256, -1, 0), moved(10..300, 0..10, 0, 0), moved(0..10, 250..260, 0, -8), moved(Range { start: 20, end: 10 }, 0..10, 0, 0)] {
            assert!(apply(&mut screen, &bad, &none, 32).is_err(), "{bad:?}");
        }
        assert!(apply(&mut screen, &Update { moved: None, squares: vec![64] }, &cut(&was, &[0], 32), 32).is_err(), "there are 64 squares, counted from 0");
        assert!(apply(&mut screen, &Update { moved: None, squares: (0..9).collect() }, &cut(&was, &[1], 32), 32).is_err(), "two rows of squares, pixels for one");
        assert!(apply(&mut screen, &Update { moved: None, squares: vec![1] }, &none, 32).is_err());
        assert!(screen == was, "a refused update changes nothing");
        apply(&mut screen, &moved(0..256, 8..256, 0, -8), &none, 32).unwrap();
        assert!(screen != was);
    }

    #[test]
    fn region_clustering_and_rect_mapping() {
        let cfg = RegionConfig::default();
        assert_eq!(cluster_regions(&[], 20, 10, cfg), RegionPlan::None);

        // Single square at corner (0, 0) pads to 2x2 clamped at (0, 0).
        let RegionPlan::Crops(r) = cluster_regions(&[0], 20, 10, cfg) else { panic!("expected crops") };
        assert_eq!(r.len(), 1);
        assert_eq!((r[0].cols.clone(), r[0].rows.clone()), (0..2, 0..2));
        assert_eq!(r[0].rect.box_1000, [0, 0, 100, 200]);

        // Two distant corners remain 2 separate crops, ordered top-to-bottom, left-to-right.
        let RegionPlan::Crops(r) = cluster_regions(&[0, 199], 20, 10, cfg) else { panic!("expected crops") };
        assert_eq!(r.len(), 2);
        assert_eq!((r[0].cols.clone(), r[0].rows.clone()), (0..2, 0..2));
        assert_eq!((r[1].cols.clone(), r[1].rows.clone()), (18..20, 8..10));

        // Four distant corners get capped at max_regions = 3.
        let RegionPlan::Crops(r) = cluster_regions(&[0, 19, 180, 199], 20, 10, cfg) else { panic!("expected crops") };
        assert_eq!(r.len(), 3);

        // Large change >= 50% falls back to Full.
        let half: Vec<usize> = (0..100).collect();
        assert_eq!(cluster_regions(&half, 20, 10, cfg), RegionPlan::Full);

        // Rect map / unmap round-trip.
        let rect = Rect { box_1000: [266, 176, 716, 617], zoomed: false };
        let screen = rect.map((955, 160));
        assert_eq!(screen, (696, 247));
        let back = rect.unmap(screen).unwrap();
        assert!(back.0.abs_diff(955) <= 2 && back.1.abs_diff(160) <= 2);
        assert_eq!(rect.unmap((10, 10)), None);
    }
}
