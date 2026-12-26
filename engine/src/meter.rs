//! Measures a session the way real-time systems are measured: how long the user waits for the first word, how long a
//! change on the screen waits for the action on it, how fast the model stops when it is interrupted, and how long any
//! one piece of work holds everything else up. It watches what arrives and what goes out, and decides nothing.

use crate::stream::{Event, Opening, Out, Timing};

#[derive(Default)]
pub struct Meter {
    /// The user finished saying or typing something at this time, and nothing has come back yet.
    asked: Option<f64>,
    /// The user's words arrived while the model was writing, at this time.
    cut_at: Option<f64>,
    /// What the model said and did in the turn it is in, and in its last one.
    turn: String,
    last: String,
    openings: usize,

    /// Seconds from the end of what the user said to the model's first word or action.
    pub answer: Vec<f64>,
    /// Times the user said something and the model chose to write nothing.
    pub unanswered: usize,
    /// Seconds from when a picture was taken to the action the model took on seeing it.
    pub react: Vec<f64>,
    /// Seconds from the user's first word to the model having stopped.
    pub cut: Vec<f64>,
    /// Seconds each piece of work took.
    pub steps: Vec<f64>,
    /// Turns that said and did exactly what the turn before did.
    pub repeats: usize,
    pub acts: usize,
}

impl Meter {
    /// Called with everything that arrives, before it is handed on. `writing` is whether the model is in the middle
    /// of its turn.
    pub fn arrived(&mut self, event: &Event, now: f64, writing: bool) {
        let words = match event {
            Event::Typed(_) | Event::Heard(_) | Event::Pause | Event::CanvasEvent { .. } => {
                self.asked = Some(now);
                !matches!(event, Event::Pause)
            }
            Event::Word(_) => true,
            _ => false,
        };
        if words && writing {
            self.cut_at.get_or_insert(now);
        }
    }

    /// Called after every piece of work with how long it took and what came of it.
    pub fn stepped(&mut self, took: f64, out: &[Out], now: f64, seen: Option<Timing>, writing: bool, openings: &[Opening]) {
        self.steps.push(took);
        for o in out {
            if matches!(o, Out::Say(_) | Out::Act { .. })
                && let Some(asked) = self.asked.take()
            {
                self.answer.push(now - asked);
            }
            match o {
                Out::Say(words) => self.turn.push_str(words),
                Out::Act { action, .. } => {
                    self.acts += 1;
                    self.turn.push_str(&format!("[{}]", action.short()));
                    self.react.extend(seen.map(|s| now - s.at));
                }
                Out::End => {
                    let turn = std::mem::take(&mut self.turn);
                    self.repeats += (!turn.trim().is_empty() && turn == self.last) as usize;
                    self.last = turn;
                }
                _ => {}
            }
        }
        // An opening that began after the user spoke and ended with nothing sent: the model chose to keep quiet.
        for opening in &openings[self.openings..] {
            if self.asked.is_some_and(|asked| opening.at >= asked) && opening.first.is_none() && !opening.cut {
                (self.asked, self.unanswered) = (None, self.unanswered + 1);
            }
        }
        self.openings = openings.len();
        if !writing {
            self.cut.extend(self.cut_at.take().map(|at| now - at));
        }
    }

    pub fn report(&self, openings: &[Opening]) -> String {
        let n = openings.len();
        let count = |f: fn(&Opening) -> bool| openings.iter().filter(|o| f(o)).count();
        let mut out = format!(
            "openings: {n}. The model kept quiet at {}, spoke at {}, acted at {} and only thought at {}; the user cut {} short\n",
            count(|o| !o.kept && !o.cut),
            count(|o| o.said > 0),
            count(|o| o.calls > 0),
            count(|o| o.kept && o.said == 0 && o.calls == 0 && o.unread == 0),
            count(|o| o.cut),
        );
        let thought: Vec<f64> = openings.iter().map(|o| o.thought as f64).collect();
        out += &format!("  it chose to think at {} of them, {}\n", thought.iter().filter(|t| **t > 0.0).count(), spread(&thought, "tokens", 1.0));
        let quiet: Vec<f64> = openings.iter().filter_map(|o| o.quiet).map(f64::from).collect();
        out += &format!("  its own chance of ending its turn without a word: {}\n", spread(&quiet, "", 1.0));
        let unread: usize = openings.iter().map(|o| o.unread).sum();
        out += &format!("  calls that could not be read: {unread}; turns that repeated the turn before: {}\n", self.repeats);
        out += &format!("from the end of what the user said to the first word or action: {}; left unanswered: {}\n", spread(&self.answer, "ms", 1000.0), self.unanswered);
        if self.asked.is_some() {
            out += "  the session ended before the last thing the user said was answered\n";
        }
        out += &format!("from a picture being taken to the action on it: {}\n", spread(&self.react, "ms", 1000.0));
        out += &format!("from the user's first word to the model having stopped: {}\n", spread(&self.cut, "ms", 1000.0));
        out += &format!("one piece of work, which is how long anything else can be kept waiting: {}\n", spread(&self.steps, "ms", 1000.0));
        out
    }
}

/// The middle, the 90th and 99th of every hundred, and the largest.
pub fn spread(values: &[f64], unit: &str, scale: f64) -> String {
    let mut v: Vec<f64> = values.iter().map(|x| x * scale).collect();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return "never happened".into();
    }
    let at = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
    let digits = if scale == 1.0 && unit.is_empty() { 3 } else { 0 };
    format!("median {:.digits$} {unit}, 90% {:.digits$}, 99% {:.digits$}, longest {:.digits$} ({} times)", at(0.5), at(0.9), at(0.99), at(1.0), v.len()).replace("  ", " ").replace(" ,", ",")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::Action;

    #[test]
    fn times_what_the_user_waits_for() {
        let mut m = Meter::default();
        let mut openings = vec![];
        // The user types, and the first word comes 0.4 s later.
        m.arrived(&Event::Typed("Hello".into()), 1.0, false);
        m.stepped(0.1, &[], 1.1, None, true, &openings);
        m.stepped(0.3, &[Out::Say("Hi".into())], 1.4, None, true, &openings);
        // The user speaks over it; it has stopped 0.2 s after their first word.
        m.arrived(&Event::Word("No".into()), 2.0, true);
        m.arrived(&Event::Word("wait".into()), 2.1, true);
        openings.push(Opening { at: 1.05, cut: true, kept: true, said: 1, first: Some(1.4), ..Opening::default() });
        m.stepped(0.05, &[Out::End], 2.2, None, false, &openings);
        // They pause, and the model keeps quiet.
        m.arrived(&Event::Pause, 2.7, false);
        openings.push(Opening { at: 2.71, ..Opening::default() });
        m.stepped(0.1, &[], 2.8, None, false, &openings);
        // A screen from 3.0 is acted on at 3.5, twice the same way.
        let seen = Some(Timing { at: 3.0, ..Timing::default() });
        for _ in 0..2 {
            m.stepped(0.5, &[Out::Act { id: 0, action: Action::Click((1, 2)) }, Out::End], 3.5, seen, false, &openings);
        }
        assert_eq!((m.answer.len(), m.unanswered, m.cut.len(), m.react.len(), m.repeats, m.acts), (1, 1, 1, 2, 1, 2));
        assert!((m.answer[0] - 0.4).abs() < 1e-9 && (m.cut[0] - 0.2).abs() < 1e-9 && (m.react[0] - 0.5).abs() < 1e-9);
        assert!(m.report(&openings).contains("left unanswered: 1"));
    }
}
