//! Touch camera adapted from Phira-Pro/Phira-Pro at
//! 3572792895ed4bff00b8cfe32860a74b5be70552, prpr/src/core/block_touch.rs.
//! Round10_Blur4 uses a 44px sprite, PPU 100, prefab size 11.5 and camera
//! orthographic size 5. Show and Hide interpolate scale over 0.1 seconds.

use macroquad::prelude::Vec2;

const MAX_TOUCHES: usize = 10;
const DURATION: f32 = 0.1;
const SPRITE_HEIGHT: f32 = 44. / 100. * 11.5 / 10.;
// A tap can start and end in one frame. Give it a visible footprint even
// before the native scale-in has had time to advance.
const TAP_SCALE: f32 = 0.35;

#[derive(Clone, Copy, Default)]
struct Slot {
    finger: Option<u64>,
    seen: bool,
    center: Vec2,
    start_time: f32,
    start_scale: f32,
    end_scale: f32,
    scale: f32,
}

impl Slot {
    fn advance(&mut self, time: f32) {
        let t = ((time - self.start_time) / DURATION).clamp(0., 1.);
        self.scale = self.start_scale + (self.end_scale - self.start_scale) * t;
    }

    fn show(&mut self, finger: u64, center: Vec2, time: f32) {
        self.finger = Some(finger);
        self.center = center;
        self.seen = true;
        self.start_time = time;
        self.start_scale = TAP_SCALE;
        self.end_scale = 1.;
        self.scale = TAP_SCALE;
    }

    fn hide(&mut self, time: f32) {
        self.finger = None;
        self.start_time = time;
        self.start_scale = self.scale;
        self.end_scale = 0.;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_frame_tap_leaves_a_fading_mask() {
        let mut mask = TouchMask::default();
        let center = Vec2::splat(0.5);
        mask.update_fingers(&[(7, center)], 0.);
        assert!(mask.sample(center, 1.) > 0);
        mask.update_fingers(&[], DURATION / 4.);
        assert!(mask.bounds(1.).is_some());
        mask.update_fingers(&[], DURATION * 2.);
        assert!(!mask.visible());
        assert_eq!(mask.sample(center, 1.), 0);
    }
}

pub(super) struct TouchMask {
    slots: [Slot; MAX_TOUCHES],
    source: Vec<u8>,
    width: usize,
    height: usize,
    last_time: Option<f32>,
}

impl Default for TouchMask {
    fn default() -> Self {
        let source = image::load_from_memory(include_bytes!("../../assets/blockarea/TouchHover.png"))
            .expect("native block touch hover source")
            .to_rgba8();
        Self {
            slots: [Slot::default(); MAX_TOUCHES],
            width: source.width() as usize,
            height: source.height() as usize,
            source: source.into_raw(),
            last_time: None,
        }
    }
}

impl TouchMask {
    /// Centers use bottom-left screen UV. Stable IDs retain scale while moving.
    pub fn update_fingers(&mut self, touches: &[(u64, Vec2)], time: f32) {
        if !time.is_finite() {
            return;
        }
        if self.last_time.is_some_and(|previous| time < previous) {
            self.slots.fill(Slot::default());
        }
        self.last_time = Some(time);
        for slot in &mut self.slots {
            slot.advance(time);
            slot.seen = false;
        }
        for &(finger, center) in touches.iter().take(MAX_TOUCHES) {
            if !center.is_finite() {
                continue;
            }
            if let Some(slot) = self.slots.iter_mut().find(|slot| slot.finger == Some(finger)) {
                slot.center = center;
                slot.seen = true;
            } else if let Some(slot) = self.slots.iter_mut().find(|slot| slot.finger.is_none()) {
                slot.show(finger, center, time);
            }
        }
        for slot in &mut self.slots {
            if slot.finger.is_some() && !slot.seen {
                slot.hide(time);
            }
        }
    }

    pub fn visible(&self) -> bool {
        self.slots.iter().any(|slot| slot.finger.is_some() || slot.scale > 0.)
    }

    pub fn bounds(&self, aspect: f32) -> Option<(Vec2, Vec2)> {
        let mut min = Vec2::splat(f32::INFINITY);
        let mut max = Vec2::splat(f32::NEG_INFINITY);
        for slot in &self.slots {
            if slot.scale <= 0. {
                continue;
            }
            let size = SPRITE_HEIGHT * slot.scale * 0.5;
            let half = Vec2::new(size / aspect, size);
            min = min.min(slot.center - half);
            max = max.max(slot.center + half);
        }
        min.x.is_finite().then(|| (min.max(Vec2::ZERO), max.min(Vec2::ONE)))
    }

    /// Native R8 sprite blending, sampled on the touch camera's 1/8 grid.
    pub fn sample(&self, uv: Vec2, aspect: f32) -> u8 {
        let mut result = 0_f32;
        for slot in &self.slots {
            if slot.scale <= 0. {
                continue;
            }
            let size = SPRITE_HEIGHT * slot.scale;
            let source_uv = Vec2::new((uv.x - slot.center.x) * aspect / size + 0.5, (uv.y - slot.center.y) / size + 0.5);
            if source_uv.x < 0. || source_uv.x > 1. || source_uv.y < 0. || source_uv.y > 1. {
                continue;
            }
            let (red, alpha) = self.source_sample(source_uv);
            result = ((red * alpha + result * (1. - alpha)) * 255.).round().clamp(0., 255.) / 255.;
        }
        (result * 255.).round() as u8
    }

    fn source_sample(&self, uv: Vec2) -> (f32, f32) {
        let x = uv.x * self.width as f32 - 0.5;
        // PNG rows are top-down, sprite UV is Y-up.
        let y = (1. - uv.y) * self.height as f32 - 0.5;
        let x0 = x.floor() as isize;
        let y0 = y.floor() as isize;
        let fx = x - x.floor();
        let fy = y - y.floor();
        let pixel = |x: isize, y: isize, channel: usize| {
            let x = x.clamp(0, self.width as isize - 1) as usize;
            let y = y.clamp(0, self.height as isize - 1) as usize;
            self.source[(y * self.width + x) * 4 + channel] as f32 / 255.
        };
        let bilinear = |channel| {
            let bottom = pixel(x0, y0, channel) * (1. - fx) + pixel(x0 + 1, y0, channel) * fx;
            let top = pixel(x0, y0 + 1, channel) * (1. - fx) + pixel(x0 + 1, y0 + 1, channel) * fx;
            bottom * (1. - fy) + top * fy
        };
        (bilinear(0), bilinear(3))
    }
}
