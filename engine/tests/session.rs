//! Step 4: adding input in pieces changes nothing, and rollback leaves nothing behind.

mod common;
use candle_core::{Device, Tensor};
use common::*;
use engine::session::{Encoded, Pick, Piece, Session};
use std::sync::Arc;

struct Setup {
    model: Arc<engine::model::Model>,
    image_token: u32,
    ids: Vec<u32>,
    /// Where the model is and in what number format. A picture has to be in the same place.
    place: (Device, candle_core::DType),
}

fn setup() -> Setup {
    let t = tiny();
    Setup { image_token: t.config.image_token_id, ids: ids(&t.gold["text.ids"]), place: (t.weights.device.clone(), t.weights.dtype), model: Arc::new(t.model) }
}

impl Setup {
    fn session(&self) -> Session {
        Session::new(self.model.clone(), None, self.image_token, 42).unwrap()
    }

    /// A made-up picture, as the vision encoder would hand it over.
    fn picture(&self, rows: usize, cols: usize, seed: f32) -> Encoded {
        let v: Vec<f32> = (0..rows * cols * 64).map(|i| ((i as f32 + seed) * 0.7).sin() * 0.1).collect();
        let tokens = Tensor::from_vec(v, (rows * cols, 64), &self.place.0).unwrap().to_dtype(self.place.1).unwrap();
        Encoded { tokens, rows, cols, only: None }
    }
}

/// A small repeatable source of numbers for the tests.
struct Dice(u64);
impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }
}

fn identical(a: &Session, b: &Session) {
    let (a, b) = (a.values().unwrap(), b.values().unwrap());
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(gap(x, y).0, 0.0, "remembered value {i} differs");
    }
}

#[test]
fn any_split_gives_the_same_result() {
    let s = setup();
    let img = s.picture(5, 7, 1.0);
    let mut whole = s.session();
    whole.add(&[Piece::Text(&s.ids[..120]), Piece::Image(&img), Piece::Text(&s.ids[120..])]).unwrap();
    let want = whole.logits().unwrap();
    let mut dice = Dice(1);
    let mut worst = 0f32;
    for round in 0..60 {
        let most = [1, 2, 3, 4, 5, 9, 33, 64, 65, 130][round % 10];
        let mut part = s.session();
        for (a, b) in [(0, 120), (120, 300)] {
            if a == 120 {
                part.add(&[Piece::Image(&img)]).unwrap();
            }
            let mut at = a;
            while at < b {
                let n = (1 + dice.below(most)).min(b - at);
                part.add_text(&s.ids[at..at + n]).unwrap();
                at += n;
            }
        }
        let off = gap(&part.logits().unwrap(), &want).1;
        worst = worst.max(off);
        for (i, (x, y)) in part.values().unwrap().iter().zip(whole.values().unwrap()).enumerate() {
            let off = gap(x, &y).1;
            assert!(off < 1e-4, "round {round}: remembered value {i} is off by {off}");
        }
        assert!(off < 1e-4, "round {round}: off by {off}");
    }
    println!("60 random splits, worst relative difference {worst:.1e}");
}

/// Wanders off at random (writing, reading text and images, nested snapshots), comes back, and must match a session
/// that never left, exactly and not just closely.
#[test]
fn rollback_leaves_no_trace() {
    let s = setup();
    let mut dice = Dice(2);
    for round in 0..12 {
        let pick = if round % 2 == 0 { Pick::Best } else { Pick::Random { temperature: 1.0, top_p: 0.95 } };
        let (mut a, mut b) = (s.session(), s.session());
        let mut at = 0;
        for _ in 0..4 {
            let n = 1 + dice.below(70);
            a.add_text(&s.ids[at..at + n]).unwrap();
            b.add_text(&s.ids[at..at + n]).unwrap();
            at += n;
            if dice.below(2) == 0 {
                // Leaves a written token unread on both sides.
                assert_eq!(a.write(pick).unwrap(), b.write(pick).unwrap());
            }
            let mark = a.snapshot();
            for _ in 0..1 + dice.below(3) {
                for _ in 0..1 + dice.below(4) {
                    match dice.below(4) {
                        0 => a.add_text(&s.ids[..1 + dice.below(290)]).unwrap(),
                        1 => a.add(&[Piece::Image(&s.picture(1 + dice.below(6), 1 + dice.below(6), round as f32))]).unwrap(),
                        2 => _ = a.snapshot(),
                        _ => (0..dice.below(12)).for_each(|_| _ = a.write(pick).unwrap()),
                    }
                }
                a.rollback(mark).unwrap();
                identical(&a, &b);
            }
        }
        let (x, y): (Vec<_>, Vec<_>) = (0..20).map(|_| (a.write(pick).unwrap(), b.write(pick).unwrap())).unzip();
        assert_eq!(x, y);
        identical(&a, &b);
    }
}

#[test]
fn old_snapshots_are_refused() {
    let s = setup();
    let mut a = s.session();
    a.add_text(&s.ids[..10]).unwrap();
    let first = a.snapshot();
    a.add_text(&s.ids[10..20]).unwrap();
    let second = a.snapshot();
    a.rollback(first).unwrap();
    assert!(a.rollback(second).is_err(), "a snapshot from an abandoned branch must not come back");
    (0..8).for_each(|_| _ = a.snapshot());
    assert!(a.rollback(first).is_err(), "only the last eight are kept");
}

#[test]
fn a_new_task_starts_from_the_saved_prompt() {
    let s = setup();
    let (mut a, mut b) = (s.session(), s.session());
    a.add_text(&s.ids[..50]).unwrap();
    a.set_base().unwrap();
    a.add_text(&s.ids[50..200]).unwrap();
    a.restart().unwrap();
    b.add_text(&s.ids[..50]).unwrap();
    identical(&a, &b);
}
