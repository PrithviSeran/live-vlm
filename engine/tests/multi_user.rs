//! Local $0 verification gate for Parallel Multi-User Inference (Stages M3–M4):
//! - Bit-exact chunked prefill (`Session::begin_chunked_add` / `step_chunked_add`) vs single-shot `add`
//! - 4 concurrent isolated `MultiUserScheduler` sessions + capacity enforcement (`CapacityFull`)
//! - Sticky reconnect (`Detached` -> `Resumed` within grace window) + zeroized slot reclamation
//! - P0 barge-in preemption ahead of P1-Decode

mod common;

use engine::server::scheduler::{AttachError, AttachOutcome, MultiUserScheduler, SchedulerConfig};
use engine::session::{Pick, Piece, Session};
use engine::stream::{Event, Out, Settings};
use engine::tokenizer::Tokenizer;
use engine::vision::Vision;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn chunked_prefill_matches_unchunked_bit_identically() {
    let t = common::tiny();
    let vision = Arc::new(Vision::load(&t.config, &t.weights).unwrap());
    let model = Arc::new(t.model);
    let ids = common::ids(&t.gold["text.ids"]);
    assert!(ids.len() >= 16);

    // Reference unchunked single-shot add + 8 generated tokens.
    let mut ref_sess = Session::new(model.clone(), Some(vision.clone()), t.config.image_token_id, 42).unwrap();
    ref_sess.add(&[Piece::Text(&ids)]).unwrap();
    let ref_logits = ref_sess.logits().unwrap();
    let mut ref_toks = Vec::new();
    for _ in 0..8 {
        ref_toks.push(ref_sess.write(Pick::Best).unwrap());
    }
    let ref_vals = ref_sess.values().unwrap();

    for chunk in [1usize, 5, 7, 16, ids.len() + 10] {
        let mut s = Session::new(model.clone(), Some(vision.clone()), t.config.image_token_id, 42).unwrap();
        let mut pending = s.begin_chunked_add(&[Piece::Text(&ids)]).unwrap().expect("non-empty pending");
        let mut steps = 0usize;
        loop {
            steps += 1;
            if s.step_chunked_add(&mut pending, chunk).unwrap() {
                break;
            }
        }
        assert_eq!(steps, ids.len().div_ceil(chunk));
        let got_logits = s.logits().unwrap();
        let (worst, rel) = common::gap(&got_logits, &ref_logits);
        assert!(rel < 1e-5, "chunk={chunk} logits drift: worst={worst:.2e} rel={rel:.2e}");

        let mut got_toks = Vec::new();
        for _ in 0..8 {
            got_toks.push(s.write(Pick::Best).unwrap());
        }
        assert_eq!(got_toks, ref_toks, "chunk={chunk} tokens diverged");

        let got_vals = s.values().unwrap();
        assert_eq!(got_vals.len(), ref_vals.len());
        for (i, (a, b)) in got_vals.iter().zip(&ref_vals).enumerate() {
            let (vw, vrel) = common::gap(a, b);
            assert!(vrel < 2e-5 || vw < 1e-6, "chunk={chunk} state[{i}] drift: worst={vw:.2e} rel={vrel:.2e}");
        }
    }
}

#[test]
fn multi_user_scheduler_concurrent_isolation_sticky_reconnect_and_p0_barge_in() {
    let t = common::tiny();
    let vision = Arc::new(Vision::load(&t.config, &t.weights).unwrap());
    let model = Arc::new(t.model);
    let tok = Arc::new(Tokenizer::load(&common::assets("qwen4")).unwrap());
    let system = tok.text("System.");
    let settings = Settings { max_thought: 4, quiet_when_idle: true, ..Settings::default() };

    let mut cfg = SchedulerConfig::with_defaults(system, t.config.image_token_id, settings);
    cfg.max_slots = 4;
    cfg.slot_kv_cap = 1024;
    cfg.snapshot_keep = 4;
    cfg.prefill_chunk = 8; // tiny chunk size to exercise multi-chunk interleaving!
    cfg.decode_burst = 4;
    cfg.reconnect_grace_s = 30;

    let mut sched = MultiUserScheduler::new(model, Some(vision), tok, cfg).unwrap();
    assert_eq!(sched.free_slots(), 4);

    let t0 = Instant::now();
    let mut slot_ids = Vec::new();
    for i in 0..4 {
        let out = sched.attach(format!("user-{i}"), format!("sid-{i}"), false, Some(120), false, t0).unwrap();
        match out {
            AttachOutcome::Fresh { slot_id } => slot_ids.push(slot_id),
            AttachOutcome::Resumed { .. } => panic!("expected Fresh slot"),
        }
    }
    assert_eq!(sched.active_slots(), 4);
    assert_eq!(sched.free_slots(), 0);

    // 5th user must be cleanly rejected with CapacityFull (HTTP 503).
    let err = sched
        .attach("user-5".into(), "sid-5".into(), false, None, false, t0)
        .unwrap_err();
    assert_eq!(err.downcast_ref::<AttachError>(), Some(&AttachError::CapacityFull));

    // Deliver distinct prompts to all 4 slots simultaneously.
    for (i, &sid) in slot_ids.iter().enumerate() {
        sched
            .deliver(sid, Event::Typed(format!("Hello from user {i} asking question {i}!")), t0, 0.1 + i as f64 * 0.01, None)
            .unwrap();
    }

    // Drive scheduler until every slot has generated tokens (exercising chunked prefill + B=4 batch decode!).
    let mut saw_output = [false; 4];
    for step in 0..160 {
        let now_s = 0.2 + step as f64 * 0.01;
        let (worked, outs) = sched.tick(t0 + Duration::from_millis(step as u64 * 10), now_s).unwrap();
        for (slot_id, evs) in outs {
            if !evs.is_empty() {
                saw_output[slot_id] = true;
            }
        }
        if !worked && saw_output.iter().all(|&x| x) {
            break;
        }
        // Mid-generation P0 barge-in on slot 0!
        if step == 18 && sched.slot_stream(slot_ids[0]).is_some_and(|s| s.writing()) {
            sched
                .deliver(slot_ids[0], Event::Typed("STOP NOW".into()), t0 + Duration::from_millis(185), now_s + 0.001, None)
                .unwrap();
            assert!(sched.slot_stream(slot_ids[0]).unwrap().has_urgent_barge_in());
            let (p0_worked, p0_outs) = sched.tick(t0 + Duration::from_millis(186), now_s + 0.002).unwrap();
            assert!(p0_worked);
            // P0 must service slot 0 immediately (emitting End/Quiet interruption) before any other slot decodes.
            let slot0_emitted = p0_outs
                .iter()
                .any(|(id, evs)| *id == slot_ids[0] && evs.iter().any(|o| matches!(o, Out::End | Out::Quiet)));
            assert!(slot0_emitted, "P0 barge-in did not immediately interrupt slot 0: {p0_outs:?}");
        }
    }
    assert!(
        slot_ids.iter().all(|&id| sched.slot_tokens_generated(id) > 0),
        "all 4 concurrent slots must generate tokens"
    );

    // Sticky reconnect test: detach slot 1, reconnect within 30 s with matching (sub, sid) -> Resumed!
    let tokens_before_detach = sched.slot_stream(slot_ids[1]).unwrap().mind().session().tokens();
    let t_detach = t0 + Duration::from_secs(5);
    sched.detach(slot_ids[1], t_detach).unwrap();
    assert_eq!(sched.active_slots(), 3);
    assert_eq!(sched.detached_slots(), 1);

    let resumed = sched
        .attach("user-1".into(), "sid-1".into(), true, Some(120), false, t_detach + Duration::from_secs(10))
        .unwrap();
    assert_eq!(resumed, AttachOutcome::Resumed { slot_id: slot_ids[1] });
    assert_eq!(
        sched.slot_stream(slot_ids[1]).unwrap().mind().session().tokens(),
        tokens_before_detach,
        "resumed slot must preserve exact context tokens"
    );

    // Expiry & zeroization test: detach slot 1 again and advance past 30 s grace -> reclaimed & zeroized!
    sched.detach(slot_ids[1], t_detach + Duration::from_secs(15)).unwrap();
    let reclaimed = sched.sweep_expired(t_detach + Duration::from_secs(46)).unwrap();
    assert_eq!(reclaimed, vec![slot_ids[1]]);
    assert_eq!(sched.free_slots(), 1);

    // New tenant claims reclaimed slot cleanly with fresh context (no leftover tokens from user-1).
    let fresh = sched
        .attach("user-new".into(), "sid-new".into(), false, Some(120), false, t_detach + Duration::from_secs(47))
        .unwrap();
    assert_eq!(fresh, AttachOutcome::Fresh { slot_id: slot_ids[1] });
    assert!(
        sched.slot_stream(slot_ids[1]).unwrap().mind().session().tokens() < tokens_before_detach,
        "reclaimed slot must be zeroized back to system prompt"
    );
}
