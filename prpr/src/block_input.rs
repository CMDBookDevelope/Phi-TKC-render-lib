//! Gameplay touch-frame merging and BA finger ownership.
use macroquad::prelude::{Touch, TouchPhase, Vec2};
use std::collections::HashSet;

/// Preserve a press's initial position/time through coalesced motion. A complete
/// tap between frames survives for one frame, while cancellation removes it.
pub(super) fn merge_event(touches: &mut Vec<Touch>, blocked: &mut HashSet<u64>, event: Touch) {
    let current = touches.iter().position(|touch| touch.id == event.id);
    match event.phase {
        TouchPhase::Started => {
            blocked.remove(&event.id);
            if let Some(index) = current {
                touches[index] = event;
            } else {
                touches.push(event);
            }
        }
        TouchPhase::Moved | TouchPhase::Stationary => {
            if let Some(index) = current {
                if touches[index].phase != TouchPhase::Started {
                    touches[index] = event;
                }
            } else {
                touches.push(event);
            }
        }
        TouchPhase::Ended | TouchPhase::Cancelled => {
            blocked.remove(&event.id);
            if let Some(index) = current {
                if event.phase == TouchPhase::Cancelled || touches[index].phase != TouchPhase::Started {
                    touches.remove(index);
                }
            }
        }
    }
}

/// Block ownership lasts for the contact's lifetime. Released IDs disappear
/// with the next snapshot, and other fingers continue through normal judgement.
pub(super) fn filter_blocked(
    touches: &mut Vec<Touch>,
    blocked: &mut HashSet<u64>,
    mut contains: impl FnMut(Vec2) -> bool,
    mut on_blocked: impl FnMut(&Touch),
) {
    blocked.retain(|id| touches.iter().any(|touch| touch.id == *id));
    touches.retain(|touch| {
        if blocked.contains(&touch.id) || contains(touch.position) {
            blocked.insert(touch.id);
            on_blocked(touch);
            false
        } else {
            true
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contact(id: u64, phase: TouchPhase, x: f32) -> Touch {
        Touch {
            id,
            phase,
            position: Vec2::new(x, 0.),
            time: x as f64,
        }
    }

    #[test]
    fn coalesced_motion_preserves_press_origin_in_both_directions() {
        for (start, end) in [(-0.5, 0.5), (0.5, -0.5)] {
            let mut blocked = HashSet::new();
            let mut touches = vec![contact(1, TouchPhase::Moved, end)];
            merge_event(&mut touches, &mut blocked, contact(1, TouchPhase::Started, start));
            merge_event(&mut touches, &mut blocked, contact(1, TouchPhase::Moved, end));
            assert_eq!(touches.len(), 1);
            assert_eq!(touches[0].phase, TouchPhase::Started);
            assert_eq!(touches[0].time, start as f64);
            filter_blocked(&mut touches, &mut blocked, |p| p.x > 0., |_| {});
            assert_eq!(blocked.contains(&1), start > 0.);
            assert_eq!(touches.is_empty(), start > 0.);
        }
    }

    #[test]
    fn same_frame_tap_survives_release_but_cancel_always_removes_it() {
        for phase in [TouchPhase::Ended, TouchPhase::Cancelled] {
            let mut blocked = HashSet::new();
            let mut touches = Vec::new();
            merge_event(&mut touches, &mut blocked, contact(7, TouchPhase::Started, 0.5));
            merge_event(&mut touches, &mut blocked, contact(7, phase, 0.5));
            assert_eq!(touches.len(), usize::from(phase == TouchPhase::Ended));
            filter_blocked(&mut touches, &mut blocked, |_| true, |_| {});
            touches.clear();
            filter_blocked(&mut touches, &mut blocked, |_| false, |_| {});
            assert!(blocked.is_empty());
        }
    }

    #[test]
    fn release_cannot_revive_snapshot_and_reused_id_starts_clean() {
        let mut blocked = HashSet::from([3]);
        let mut touches = vec![contact(3, TouchPhase::Stationary, 0.5)];
        merge_event(&mut touches, &mut blocked, contact(3, TouchPhase::Ended, 0.5));
        assert!(touches.is_empty());
        assert!(blocked.is_empty());
        merge_event(&mut touches, &mut blocked, contact(3, TouchPhase::Started, -0.5));
        filter_blocked(&mut touches, &mut blocked, |p| p.x > 0., |_| {});
        assert_eq!(touches.len(), 1);
        assert!(blocked.is_empty());
    }

    #[test]
    fn moved_zone_blocks_stationary_contact_until_lift_and_preserves_other_fingers() {
        let mut blocked = HashSet::new();
        let mut touches = vec![contact(1, TouchPhase::Stationary, 0.5), contact(2, TouchPhase::Stationary, -0.5)];
        filter_blocked(&mut touches, &mut blocked, |_| false, |_| {});
        assert_eq!(touches.len(), 2);
        filter_blocked(&mut touches, &mut blocked, |p| p.x > 0., |_| {});
        assert_eq!(touches.len(), 1);
        assert_eq!(touches[0].id, 2);
        touches.push(contact(1, TouchPhase::Moved, -0.7));
        let mut feedback = Vec::new();
        filter_blocked(&mut touches, &mut blocked, |_| false, |touch| feedback.push(touch.id));
        assert_eq!(feedback, [1]);
        merge_event(&mut touches, &mut blocked, contact(1, TouchPhase::Ended, -0.7));
        assert!(blocked.is_empty());
    }
}
