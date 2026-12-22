//! Measures the difference function on a screen, without the engine: how many squares it would send at full
//! resolution, for several thresholds and budgets at once, with and without saying what moved. Only counts are kept,
//! never pictures, unless samples are asked for.
//!
//! It also checks that nothing is lost. For each thing tried, the screen is rebuilt from nothing but what was sent, by
//! the code the engine receives frames with (`engine::patches::apply`), and compared with the real screen after
//! every picture.

use crate::source::Source;
use anyhow::Result;
use engine::patches::{Diff, Update, apply, cut, distance};
use engine::recorder::encode_png;
use engine::standin::Speeds;
use engine::vision::{Image, fit};
use std::io::Write;
use std::time::{Duration, Instant};

/// How different a square has to be before it is sent, as `engine::patches::distance` measures it. At 0 every square
/// that differs at all is sent, so nothing is ever left out.
const THRESHOLDS: [f32; 3] = [0.0, 4.0, 8.0];
/// The most squares in one frame. 512 take the model about 90 ms to read at the target speeds.
const BUDGETS: [usize; 2] = [usize::MAX, 512];

struct Tried {
    threshold: f32,
    budget: usize,
    moves: bool,
    diff: Diff,
    /// Per frame that sent anything: how many squares.
    sent: Vec<usize>,
    /// How far each move went, across and down, in pixels.
    moved: Vec<(isize, isize)>,
    /// The longest run of frames that each left owed squares for later, and the current one.
    behind: (usize, usize),
    /// Milliseconds to choose what to send, per picture.
    taking: Vec<f64>,
    /// The screen rebuilt from what was sent.
    rebuilt: Option<Image>,
    /// Per picture, after sending: how many squares of the rebuilt screen are not exactly the real one, how far the
    /// worst of them is, and the largest difference in any one value, 0 to 255.
    rest: Vec<(usize, f32, u8)>,
    /// Moves that pointed off the screen. There should be none.
    astray: usize,
}

/// Runs for `seconds`, or until `FILE.stop` exists. `file` gets one line per picture: the clock time, the number of
/// squares, then for each thing tried the squares sent, the squares left for later, and how far an area moved across and down.
///
/// With `samples`, a folder and a number of seconds, it also saves pictures that often, named by the clock time: the
/// screen as it was, and what was sent at threshold 0 with no budget, without and with moves. This is the only thing
/// here that keeps pictures.
pub fn run(source: &dyn Source, unit: usize, seconds: f64, fps: f64, file: &str, samples: Option<(&str, f64)>, start: Instant) -> Result<()> {
    let mut tried = vec![];
    for moves in [false, true] {
        for budget in BUDGETS {
            for threshold in THRESHOLDS {
                let diff = Diff::new(unit, threshold, budget);
                let diff = if moves { diff } else { diff.without_moves() };
                tried.push(Tried { threshold, budget, moves, diff, sent: vec![], moved: vec![], behind: (0, 0), taking: vec![], rebuilt: None, rest: vec![], astray: 0 });
            }
        }
    }
    let began = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs_f64();
    let mut log = std::io::BufWriter::new(std::fs::File::create(file)?);
    let names: Vec<String> = tried.iter().map(|t| format!("{}/{}/{}", t.threshold, name(t.budget), if t.moves { "moves" } else { "plain" })).collect();
    writeln!(log, "# time squares, then for each threshold/budget/kind: sent, left for later, pixels moved, squares not exact after sending, the worst of them, largest difference in one value: {}", names.join(" "))?;
    let stop = std::path::PathBuf::from(format!("{file}.stop"));
    let (mut next, mut pictures, mut squares, mut first, mut sample_due) = (0.0, 0usize, 0, 0.0, 0.0);
    while start.elapsed().as_secs_f64() < seconds && !stop.exists() {
        let now = start.elapsed().as_secs_f64();
        if now < next {
            std::thread::sleep(Duration::from_secs_f64(next - now));
        }
        // macOS sends no picture while nothing on the screen changes, and then nothing is sent on either.
        let Some((at, image, _)) = source.newest(Duration::from_millis(50)) else { continue };
        next = start.elapsed().as_secs_f64() + 1.0 / fps;
        write!(log, "{:.3} {}", began + at, image.width / unit * (image.height / unit))?;
        let mut chosen = vec![];
        for t in &mut tried {
            let timer = Instant::now();
            let update = t.diff.frame(&image);
            let sent = update.squares.len();
            t.astray += !rebuild(&mut t.rebuilt, &update, &image, unit) as usize;
            let rest = rest(t.rebuilt.as_ref().expect("just rebuilt"), &image, unit);
            // The first picture is sent whole, whatever the threshold. It is reported by itself.
            if pictures > 0 {
                t.taking.push(timer.elapsed().as_secs_f64() * 1000.0);
                let by = update.moved.as_ref().map_or((0, 0), |m| (m.dx, m.dy));
                write!(log, " {} {} {},{} {} {:.1} {}", sent, t.diff.left(), by.0, by.1, rest.0, rest.1, rest.2)?;
                t.rest.push(rest);
                if sent > 0 {
                    t.sent.push(sent);
                }
                t.moved.extend(update.moved.as_ref().map(|m| (m.dx, m.dy)));
                t.behind.1 = if t.diff.left() > 0 { t.behind.1 + 1 } else { 0 };
                t.behind.0 = t.behind.0.max(t.behind.1);
            } else {
                (squares, first) = (sent, at);
            }
            chosen.push(update);
        }
        writeln!(log)?;
        if let Some((folder, every)) = samples.filter(|_| pictures > 0 && at >= sample_due) {
            sample_due = at + every;
            let stem = format!("{folder}/{:.3}", began + at);
            std::fs::write(format!("{stem}-screen.png"), encode_png(&image)?)?;
            for (t, update) in tried.iter().zip(&chosen).filter(|(t, _)| t.threshold == 0.0 && t.budget == usize::MAX) {
                let kind = if t.moves { "moves" } else { "plain" };
                std::fs::write(format!("{stem}-sent-{kind}.png"), encode_png(&only(&image, update, unit))?)?;
            }
            next = start.elapsed().as_secs_f64() + 1.0 / fps;
        }
        pictures += 1;
    }
    drop(log);
    let lasted = start.elapsed().as_secs_f64() - first;
    if pictures < 2 {
        println!("only {pictures} pictures arrived, so there is nothing to compare");
        return Ok(());
    }
    let (w, h) = source.size();
    let half = fit(w, h, 0.5, unit);
    let half = half.0 / unit * half.1 / unit;
    let read = |n: usize| n as f64 * (1.0 / Speeds::TARGET.encode + 1.0 / Speeds::TARGET.read) * 1000.0;
    println!("\n{} pictures in {lasted:.0} s; the screen is {w} x {h}, {squares} squares at full resolution, {half} at half", pictures - 1);
    println!("the whole screen takes the model {:.0} ms to read at full resolution and {:.0} ms at half, at the target speeds", read(squares), read(half));
    println!("sending every picture whole: {:.0} tokens a second at full resolution, {:.0} at half\n", (squares * (pictures - 1)) as f64 / lasted, (half * (pictures - 1)) as f64 / lasted);
    println!("                                   squares when sending   ms to read them     behind      moves said        ms to choose");
    println!("kind   threshold  budget  tokens/s  median   90%   most   median  90% longest  for      count  on the grid  median   90%");
    for t in &mut tried {
        t.sent.sort_unstable();
        t.taking.sort_by(f64::total_cmp);
        let n = t.sent.len();
        let at = |part: usize| t.sent.get((n * part / 10).min(n.saturating_sub(1))).copied().unwrap_or(0);
        let (mid, high, most) = (at(5), at(9), at(10));
        let took = |part: usize| t.taking[(t.taking.len() * part / 10).min(t.taking.len() - 1)];
        println!(
            "{:5}  {:9}  {:>6}  {:8.0}  {:6} {:5} {:6}   {:6.0} {:4.0} {:7.0}  {:2} frames  {:5}  {:11}  {:6.1} {:5.1}",
            if t.moves { "moves" } else { "plain" },
            t.threshold,
            name(t.budget),
            t.sent.iter().sum::<usize>() as f64 / lasted,
            mid,
            high,
            most,
            read(mid),
            read(high),
            read(most),
            t.behind.0,
            t.moved.len(),
            t.moved.iter().filter(|by| by.0 % unit as isize == 0 && by.1 % unit as isize == 0).count(),
            took(5),
            took(9),
        );
    }
    println!("\nwhat the screen rebuilt from what was sent still lacks, after each picture");
    println!("                           pictures      squares not exact   worst square  largest difference  pictures over   moves off    at the end:");
    println!("kind   threshold  budget   not exact     median    most      (0 to 255)    in one value        the threshold   the screen   squares not exact");
    for t in &tried {
        let mut lacking: Vec<usize> = t.rest.iter().map(|r| r.0).filter(|n| *n > 0).collect();
        lacking.sort_unstable();
        println!(
            "{:5}  {:9}  {:>6}   {:5} of {:<5} {:6} {:7}   {:10.1}    {:8}            {:8}        {:5}        {:5}",
            if t.moves { "moves" } else { "plain" },
            t.threshold,
            name(t.budget),
            lacking.len(),
            t.rest.len(),
            lacking.get(lacking.len() / 2).copied().unwrap_or(0),
            lacking.last().copied().unwrap_or(0),
            t.rest.iter().map(|r| r.1).fold(0.0, f32::max),
            t.rest.iter().map(|r| r.2).max().unwrap_or(0),
            t.rest.iter().filter(|r| r.1 > t.threshold).count(),
            t.astray,
            t.rest.last().map_or(0, |r| r.0),
        );
    }
    Ok(())
}

/// Brings the rebuilt screen up to date from what was sent and nothing else, as the engine does on receiving it.
/// `Diff` keeps a copy of its own by other code, so the two check each other. Returns whether the update fitted the
/// screen.
fn rebuild(rebuilt: &mut Option<Image>, update: &Update, image: &Image, unit: usize) -> bool {
    let blank = || Image { width: image.width, height: image.height, rgb: vec![0; image.rgb.len()] };
    let copy = rebuilt.get_or_insert_with(blank);
    if (copy.width, copy.height) != (image.width, image.height) {
        *copy = blank();
    }
    apply(copy, update, &cut(image, &update.squares, unit), unit).is_ok()
}

/// How the rebuilt screen differs from the real one: how many squares are not exact, how far the worst is, and the
/// largest difference in any one value.
fn rest(rebuilt: &Image, image: &Image, unit: usize) -> (usize, f32, u8) {
    let far = distance(rebuilt, image, unit);
    let lacking = far.iter().filter(|d| **d > 0.0).count();
    let largest = if lacking == 0 { 0 } else { rebuilt.rgb.iter().zip(&image.rgb).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0) };
    (lacking, far.iter().copied().fold(0.0, f32::max), largest)
}

/// What was sent, on grey: the squares, and around a moved area a light outline. The area itself is a lighter grey:
/// the model is told it moved, and is sent none of it.
fn only(image: &Image, update: &Update, unit: usize) -> Image {
    let mut out = Image { width: image.width, height: image.height, rgb: vec![56; image.rgb.len()] };
    let row_bytes = image.width * 3;
    if let Some(m) = &update.moved {
        let (left, right, top, bottom) = (m.x.start, m.x.end, m.y.start, m.y.end);
        for y in top..bottom {
            let edge = y < top + 3 || y >= bottom - 3;
            out.rgb[y * row_bytes + left * 3..y * row_bytes + right * 3].fill(if edge { 230 } else { 84 });
            for x in [left, left + 1, left + 2, right - 3, right - 2, right - 1] {
                out.rgb[y * row_bytes + x * 3..][..3].fill(230);
            }
        }
    }
    let (cols, side) = (image.width / unit, unit * 3);
    for &i in &update.squares {
        for y in i / cols * unit..(i / cols + 1) * unit {
            let at = y * row_bytes + i % cols * side;
            out.rgb[at..at + side].copy_from_slice(&image.rgb[at..at + side]);
        }
    }
    out
}

fn name(budget: usize) -> String {
    if budget == usize::MAX { "none".into() } else { budget.to_string() }
}
