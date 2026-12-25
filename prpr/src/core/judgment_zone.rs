//! Real-time Judgment Zone Display synchronized with `crate::judge` and
//! Terrysquid《关于Phigros判定》(https://www.bilibili.com/opus/1226031520301449218).
//!
//! Timing & spatial model:
//! - Normal mode: Tap/Hold `P=80ms, G=180ms, B=220ms`, Drag `±100ms` (closed),
//!   Flick `1.75 * P = 140ms`.
//! - Challenge mode: Tap/Hold `P=40ms+0.5t̄, G=90ms+0.5t̄, B=140ms+0.5t̄`
//!   (rolling average of up to 10 frames), Drag `±100ms` (closed), Flick `1.75 * P`.
//! - Spatial vertical strip: `1 world unit = screen_height / 10`; Tap/Hold
//!   click matching uses `±1.9 wu` (with off-center Early-Bad reduction
//!   `B - 0.04 * max(dx_wu - 0.9, 0)`), Drag & Flick use `±2.1 wu`.
//! - Priority competition: within `0.01s` time diff, Tap/Hold beats Drag/Flick
//!   and same-tier notes compare weighted Manhattan distance `|dx| + |dy| / 2.2`;
//!   beyond `0.01s`, closer time wins (exact yellow-note & red-note protection).
//! - Optional Drag sweep union across `[t, note.time + D]`.
//! - Active `BlockArea` touch exclusion (`touch_blocked_by_geometry`).

use super::{block::BlockTouchGeometry, Chart, JudgeLine, NoteKind, Resource};
use crate::config::Config;
use crate::judge::{JudgeLimits, JudgeStatus, BAD_REDUCE_RATE, BAD_REDUCE_START_WU, TIE_TIME_WINDOW};
use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation, PipelineParams, UniformType};
use macroquad::prelude::*;
use std::cell::RefCell;

const MAX_COMPETITORS: usize = 48;
const MAX_BLOCKS: usize = 24;
const MAX_SWEEP_SAMPLES: usize = 48;
const MAX_BATCH_VERTS: usize = 4096;
const MAX_BATCH_INDICES: usize = 4096;

/// Pure black mixed with 30% pure white (`#4D4D4D` / `rgb(77, 77, 77)`).
const BAD_ZONE_COLOR: Color = Color::new(77.0 / 255.0, 77.0 / 255.0, 77.0 / 255.0, 1.0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ZoneJudgeBucket {
    EarlyBad,
    EarlyGood,
    Perfect,
    LateGood,
    LateBad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimpleNoteKind {
    Click,
    Hold,
    Drag,
    Flick,
}

impl SimpleNoteKind {
    #[inline]
    fn from_kind(kind: &NoteKind) -> Self {
        match kind {
            NoteKind::Click => Self::Click,
            NoteKind::Hold { .. } => Self::Hold,
            NoteKind::Drag => Self::Drag,
            NoteKind::Flick => Self::Flick,
        }
    }

    #[inline]
    fn selected(self, config: &Config) -> bool {
        match self {
            Self::Click => config.judgment_zone_tap,
            Self::Hold => config.judgment_zone_hold,
            Self::Drag => config.judgment_zone_drag,
            Self::Flick => config.judgment_zone_flick,
        }
    }

    #[inline]
    fn is_tap_hold(self) -> bool {
        matches!(self, Self::Click | Self::Hold)
    }

    #[inline]
    fn half_width(self, limits: JudgeLimits) -> f32 {
        if self.is_tap_hold() {
            limits.click_half_x
        } else {
            limits.wide_half_x
        }
    }
}

/// Classify a note's current judgment tier strictly following `Judge::update_gameplay`.
///
/// Returns `None` when the note cannot be judged at `rel_time` (in seconds,
/// relative to the note's 0ms target time, already divided by `speed`).
pub(crate) fn classify_zone_bucket(kind: &NoteKind, rel_time: f32, limits: JudgeLimits) -> Option<ZoneJudgeBucket> {
    if !rel_time.is_finite() {
        return None;
    }
    let abs_dt = rel_time.abs();
    match kind {
        NoteKind::Drag => {
            // Drag uses `±100ms` closed interval in both Normal and Challenge modes.
            if abs_dt <= limits.drag {
                Some(ZoneJudgeBucket::Perfect)
            } else {
                None
            }
        }
        NoteKind::Flick => {
            // Flick uses `±1.75 * P` open interval (Perfect / Miss only).
            if abs_dt < limits.flick {
                Some(ZoneJudgeBucket::Perfect)
            } else {
                None
            }
        }
        NoteKind::Hold { .. } => {
            // Hold head shares Tap's window; early Bad marks Good if held, late > G triggers delayed Miss.
            if rel_time < 0.0 {
                if abs_dt >= limits.bad {
                    None
                } else if abs_dt < limits.perfect {
                    Some(ZoneJudgeBucket::Perfect)
                } else {
                    Some(ZoneJudgeBucket::EarlyGood)
                }
            } else if abs_dt >= limits.good {
                None
            } else if abs_dt < limits.perfect {
                Some(ZoneJudgeBucket::Perfect)
            } else {
                Some(ZoneJudgeBucket::LateGood)
            }
        }
        NoteKind::Click => {
            // Tap: Early (-B, 0) has Early-Bad / Early-Good / Perfect;
            // Late [0, +G + 1 frame) has Perfect / Late-Good / 1-frame Late-Bad.
            if rel_time < 0.0 {
                if abs_dt >= limits.bad {
                    None
                } else if abs_dt < limits.perfect {
                    Some(ZoneJudgeBucket::Perfect)
                } else if abs_dt < limits.good {
                    Some(ZoneJudgeBucket::EarlyGood)
                } else {
                    Some(ZoneJudgeBucket::EarlyBad)
                }
            } else if abs_dt >= limits.good + limits.frame_dt {
                None
            } else if abs_dt < limits.perfect {
                Some(ZoneJudgeBucket::Perfect)
            } else if abs_dt < limits.good {
                Some(ZoneJudgeBucket::LateGood)
            } else {
                Some(ZoneJudgeBucket::LateBad)
            }
        }
    }
}

#[inline]
fn bucket_selected(bucket: ZoneJudgeBucket, config: &Config) -> bool {
    match bucket {
        ZoneJudgeBucket::EarlyBad => config.judgment_zone_early_bad,
        ZoneJudgeBucket::EarlyGood => config.judgment_zone_early_good,
        ZoneJudgeBucket::Perfect => config.judgment_zone_perfect,
        ZoneJudgeBucket::LateGood => config.judgment_zone_late_good,
        ZoneJudgeBucket::LateBad => config.judgment_zone_late_bad,
    }
}

/// Compute zone alpha (`0.0..=1.0`) from relative time (`-0.22..=+0.22`).
/// Linearly ramps `min -> max` over `[-limits.bad, 0ms]` and `max -> min` over `[0ms, +limits.bad]`.
#[inline]
pub(crate) fn compute_zone_alpha(rel_time: f32, config: &Config, limits: JudgeLimits) -> f32 {
    let min_pct = if config.judgment_zone_opacity_min.is_finite() {
        config.judgment_zone_opacity_min.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let max_pct = if config.judgment_zone_opacity_max.is_finite() {
        config.judgment_zone_opacity_max.clamp(0.0, 100.0)
    } else {
        100.0
    };
    let (lo, hi) = if min_pct <= max_pct {
        (min_pct / 100.0, max_pct / 100.0)
    } else {
        (max_pct / 100.0, min_pct / 100.0)
    };
    let progress = (1.0 - rel_time.abs() / limits.bad.max(1e-4)).clamp(0.0, 1.0);
    lo + (hi - lo) * progress
}

#[inline]
fn bucket_base_color(bucket: ZoneJudgeBucket, res: &Resource) -> Color {
    match bucket {
        ZoneJudgeBucket::Perfect => Color::from_hex(res.res_pack.info.color_perfect_line),
        ZoneJudgeBucket::EarlyGood | ZoneJudgeBucket::LateGood => Color::from_hex(res.res_pack.info.color_good_line),
        ZoneJudgeBucket::EarlyBad | ZoneJudgeBucket::LateBad => BAD_ZONE_COLOR,
    }
}

#[derive(Clone, Copy)]
struct ActiveNote {
    line_id: usize,
    note_time: f32,
    note_id: usize,
    kind: SimpleNoteKind,
    cos_a: f32,
    sin_a: f32,
    offset: f32,
    offset_y: f32,
    rel_time: f32,
    abs_dt: f32,
    touch_down_eligible: bool,
    flick_eligible: bool,
    bucket: Option<ZoneJudgeBucket>,
    /// In gameplay (`!autoplay`), a `Click` that already triggered `Bad` (`PreJudge`)
    /// cannot trigger another `Bad` (`judge.rs` line 819).
    click_pre_judged: bool,
}

struct ZoneMaterial {
    material: Material,
}

#[derive(Default)]
struct ZoneScratch {
    active_notes: Vec<ActiveNote>,
    draw_indices: Vec<(usize, f32, Color)>,
    /// `(cos_a, sin_a, offset_x, offset_y, abs_dt, is_tap_hold, valid_half_x, tie_bias)`
    competitors: Vec<(f32, f32, f32, f32, f32, f32, f32, f32)>,
    sweep_poses: Vec<(f32, f32, f32)>,
    batch_vertices: Vec<Vertex>,
    batch_indices: Vec<u16>,
}

thread_local! {
    static ZONE_MATERIAL: RefCell<Option<ZoneMaterial>> = const { RefCell::new(None) };
    static ZONE_SCRATCH: RefCell<ZoneScratch> = RefCell::new(ZoneScratch::default());
}

/// Compile and cache the masked judgment-zone pipeline during scene loading so
/// the first frame with an active note never hitches in preview or gameplay.
pub(crate) fn prewarm() {
    ZONE_MATERIAL.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.is_none() {
            *guard = Some(create_material());
        }
    });
}

/// Release the thread-local judgment zone pipeline before GPU context teardown.
pub(crate) fn clear() {
    ZONE_MATERIAL.with(|slot| {
        if let Some(mut zm) = slot.borrow_mut().take() {
            zm.material.delete();
        }
    });
    ZONE_SCRATCH.with(|slot| {
        *slot.borrow_mut() = ZoneScratch::default();
    });
}

fn create_material() -> ZoneMaterial {
    let color_blend = BlendState::new(
        Equation::Add,
        BlendFactor::Value(BlendValue::SourceAlpha),
        BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
    );
    let alpha_blend = BlendState::new(
        Equation::Add,
        BlendFactor::One,
        BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
    );
    let mut uniforms = Vec::with_capacity(4 + MAX_COMPETITORS * 2 + MAX_BLOCKS * 2);
    uniforms.push(("target_strip".to_owned(), UniformType::Float4));
    uniforms.push(("target_extra".to_owned(), UniformType::Float4));
    uniforms.push(("target_params".to_owned(), UniformType::Float4));
    uniforms.push(("bounds_params".to_owned(), UniformType::Float4));
    uniforms.extend((0..MAX_COMPETITORS).map(|i| (format!("comp_a[{i}]"), UniformType::Float4)));
    uniforms.extend((0..MAX_COMPETITORS).map(|i| (format!("comp_b[{i}]"), UniformType::Float4)));
    uniforms.extend((0..MAX_BLOCKS).map(|i| (format!("block_pos[{i}]"), UniformType::Float4)));
    uniforms.extend((0..MAX_BLOCKS).map(|i| (format!("block_size[{i}]"), UniformType::Float4)));
    let material = load_material(
        shader::VERTEX,
        shader::FRAGMENT,
        MaterialParams {
            pipeline_params: PipelineParams {
                color_blend: Some(color_blend),
                alpha_blend: Some(alpha_blend),
                ..Default::default()
            },
            uniforms,
            textures: Vec::new(),
        },
    )
    .expect("judgment zone material");
    ZoneMaterial { material }
}

#[inline]
fn precedes_in_judge_order(a: &ActiveNote, b: &ActiveNote) -> bool {
    a.line_id
        .cmp(&b.line_id)
        .then_with(|| a.note_time.total_cmp(&b.note_time))
        .then_with(|| a.note_id.cmp(&b.note_id))
        == std::cmp::Ordering::Less
}

/// Check whether two oriented strips can intersect anywhere in the screen bounds,
/// and whether competitor `c` completely dominates target `t` on an identical strip.
#[inline]
fn strip_relation(t: &ActiveNote, c: &ActiveNote, t_half: f32, c_half: f32) -> (bool, bool) {
    // Competitor `c` can never beat `t` if `c` is strictly farther in time by > 0.01s,
    // or within 0.01s while `t` is Tap/Hold and `c` is Drag/Flick.
    if c.abs_dt > t.abs_dt + TIE_TIME_WINDOW + 1e-5 {
        return (false, false);
    }
    if (c.abs_dt - t.abs_dt).abs() <= TIE_TIME_WINDOW && t.kind.is_tap_hold() && !c.kind.is_tap_hold() {
        return (false, false);
    }
    let dot = t.cos_a * c.cos_a + t.sin_a * c.sin_a;
    let strict_time_win = c.abs_dt + TIE_TIME_WINDOW < t.abs_dt;
    let tier_win = (c.abs_dt - t.abs_dt).abs() <= TIE_TIME_WINDOW && !t.kind.is_tap_hold() && c.kind.is_tap_hold();
    let same_pos = (t.offset_y - c.offset_y).abs() < 1e-4;
    if dot > 0.9999 {
        let delta = (t.offset - c.offset).abs();
        if delta > t_half + c_half + 1e-4 {
            return (false, false);
        }
        let covers = delta + t_half <= c_half + 1e-4;
        let dominated = covers
            && (strict_time_win
                || tier_win
                || (delta < 1e-4 && same_pos && precedes_in_judge_order(c, t)));
        return (true, dominated);
    }
    if dot < -0.9999 {
        let delta = (t.offset + c.offset).abs();
        if delta > t_half + c_half + 1e-4 {
            return (false, false);
        }
        let covers = delta + t_half <= c_half + 1e-4;
        let dominated = covers
            && (strict_time_win
                || tier_win
                || (delta < 1e-4 && (t.offset_y + c.offset_y).abs() < 1e-4 && precedes_in_judge_order(c, t)));
        return (true, dominated);
    }
    (true, false)
}

fn sample_line_world_pos(chart: &Chart, line_id: usize, time: f32, inv_aspect: f32, depth: u8) -> (f32, f32) {
    let line = &chart.lines[line_id];
    let lx = line.object.translation.0.sample_at(time);
    let ly = line.object.translation.1.sample_at(time) * inv_aspect;
    if depth < 16 {
        if let Some(parent) = line.parent.filter(|&p| p < chart.lines.len() && p != line_id) {
            let (px, py) = sample_line_world_pos(chart, parent, time, inv_aspect, depth + 1);
            let prad = chart.lines[parent].object.rotation.sample_at(time).to_radians();
            let (ps, pc) = prad.sin_cos();
            return (px + pc * lx - ps * ly, py + ps * lx + pc * ly);
        }
    }
    (lx, ly)
}

/// Sample a Drag note's oriented strip `(cos_a, sin_a, offset)` across its
/// remaining valid window `[t, note.time + limits.drag * spd]`. Returns `true`
/// if the strip actually moves or rotates during that window.
fn sample_drag_sweep(
    chart: &Chart,
    target: &ActiveNote,
    t: f32,
    spd: f32,
    limits: JudgeLimits,
    inv_aspect: f32,
    out: &mut Vec<(f32, f32, f32)>,
) -> bool {
    out.clear();
    let tau_end = target.note_time + limits.drag * spd;
    let span = tau_end - t;
    if span <= 1e-4 {
        return false;
    }
    let steps = ((span / 0.010).ceil() as usize).clamp(1, MAX_SWEEP_SAMPLES - 1);
    let line = &chart.lines[target.line_id];
    let note = &line.notes[target.note_id];
    out.push((target.cos_a, target.sin_a, target.offset));
    let mut moved = false;
    for step in 1..=steps {
        let tau = t + span * (step as f32 / steps as f32);
        let (wx, wy) = sample_line_world_pos(chart, target.line_id, tau, inv_aspect, 0);
        let rad = line.object.rotation.sample_at(tau).to_radians();
        let (sin_a, cos_a) = rad.sin_cos();
        let note_x = note.object.translation.0.sample_at(tau);
        let offset = cos_a * wx + sin_a * wy + note_x;
        if (cos_a - target.cos_a).abs() > 1e-4
            || (sin_a - target.sin_a).abs() > 1e-4
            || (offset - target.offset).abs() > 1e-4
        {
            moved = true;
        }
        out.push((cos_a, sin_a, offset));
    }
    moved
}

#[inline]
fn clip_half_plane(
    input: &[(f32, f32); 8],
    in_len: usize,
    nx: f32,
    ny: f32,
    c: f32,
    output: &mut [(f32, f32); 8],
) -> usize {
    if in_len == 0 {
        return 0;
    }
    let mut out_len = 0;
    let mut prev = input[in_len - 1];
    let mut prev_d = nx * prev.0 + ny * prev.1 + c;
    let mut prev_in = prev_d <= 0.0;
    for &curr in &input[..in_len] {
        let curr_d = nx * curr.0 + ny * curr.1 + c;
        let curr_in = curr_d <= 0.0;
        if prev_in != curr_in {
            let denom = prev_d - curr_d;
            let t = if denom.abs() > 1e-7 { (prev_d / denom).clamp(0.0, 1.0) } else { 0.0 };
            if out_len < 8 {
                output[out_len] = (prev.0 + (curr.0 - prev.0) * t, prev.1 + (curr.1 - prev.1) * t);
                out_len += 1;
            }
        }
        if curr_in && out_len < 8 {
            output[out_len] = curr;
            out_len += 1;
        }
        prev = curr;
        prev_d = curr_d;
        prev_in = curr_in;
    }
    out_len
}

/// Exact intersection of the oriented strip `lo <= ux*x + uy*y <= hi` with the
/// playable viewport rectangle `[-1, 1] x [-inv_aspect, +inv_aspect]`.
#[inline]
pub(crate) fn clip_strip_to_viewport(ux: f32, uy: f32, lo: f32, hi: f32, inv_aspect: f32) -> ([(f32, f32); 8], usize) {
    let rect = [
        (-1.0, -inv_aspect),
        (1.0, -inv_aspect),
        (1.0, inv_aspect),
        (-1.0, inv_aspect),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    ];
    let mut mid = [(0.0, 0.0); 8];
    let mid_len = clip_half_plane(&rect, 4, ux, uy, -hi, &mut mid);
    let mut out = [(0.0, 0.0); 8];
    let out_len = clip_half_plane(&mid, mid_len, -ux, -uy, lo, &mut out);
    (out, out_len)
}

#[inline]
fn flush_native_batch(vertices: &mut Vec<Vertex>, indices: &mut Vec<u16>) {
    if vertices.is_empty() {
        return;
    }
    let gl = unsafe { get_internal_gl() };
    gl.quad_gl.texture(None);
    gl.quad_gl.draw_mode(DrawMode::Triangles);
    gl.quad_gl.geometry(vertices, indices);
    vertices.clear();
    indices.clear();
}

/// Render judgment zones for the current frame.
///
/// Must be called inside `Chart::render`'s `(flip_x ? -1 : 1, -1)` model space,
/// right before judge lines and notes are drawn.
pub(crate) fn draw(chart: &Chart, res: &Resource) {
    let config = &res.config;
    if !config.judgment_zone_display {
        return;
    }
    if !(config.judgment_zone_tap || config.judgment_zone_hold || config.judgment_zone_drag || config.judgment_zone_flick) {
        return;
    }
    if !(config.judgment_zone_early_bad
        || config.judgment_zone_early_good
        || config.judgment_zone_perfect
        || config.judgment_zone_late_good
        || config.judgment_zone_late_bad)
    {
        return;
    }
    if res.alpha <= 1e-4 {
        return;
    }

    let t = res.time;
    let spd = config.speed.max(1e-4);
    let autoplay = config.autoplay();
    let limits = JudgeLimits::from_resource(res);
    let max_window = limits.bad.max(limits.drag).max(limits.flick).max(limits.good + limits.frame_dt);
    let time_lo = t - max_window * spd;
    let time_hi = t + max_window * spd;

    ZONE_SCRATCH.with(|scratch_cell| {
        let mut scratch = scratch_cell.borrow_mut();
        let ZoneScratch {
            active_notes,
            draw_indices,
            competitors,
            sweep_poses,
            batch_vertices,
            batch_indices,
        } = &mut *scratch;
        active_notes.clear();
        draw_indices.clear();
        sweep_poses.clear();
        batch_vertices.clear();
        batch_indices.clear();

        // Collect every non-fake note currently inside the `[-220ms, +220ms]` window.
        // We collect ALL note types (even unchecked ones) so they accurately participate
        // in input priority competition (`TouchDown` / `Flick` stealing).
        for (line_id, line) in chart.lines.iter().enumerate() {
            if line.notes.is_empty() {
                continue;
            }
            let mut line_geom: Option<(f32, f32, f32, f32)> = None; // (cos_a, sin_a, world_x, world_y)
            for (note_id, note) in line.notes.iter().enumerate() {
                if note.fake {
                    continue;
                }
                if note.time < time_lo || note.time > time_hi {
                    continue;
                }
                if !autoplay && !matches!(note.judge, JudgeStatus::NotJudged | JudgeStatus::PreJudge) {
                    continue;
                }
                let rel_time = (t - note.time) / spd;
                if rel_time.abs() > max_window {
                    continue;
                }
                let simple_kind = SimpleNoteKind::from_kind(&note.kind);
                let click_pre_judged = !autoplay && simple_kind == SimpleNoteKind::Click && matches!(note.judge, JudgeStatus::PreJudge);
                let abs_dt = rel_time.abs();
                let touch_down_eligible = match simple_kind {
                    SimpleNoteKind::Click | SimpleNoteKind::Hold => {
                        if rel_time < 0.0 {
                            abs_dt < limits.bad
                        } else {
                            abs_dt < limits.good + limits.frame_dt
                        }
                    }
                    SimpleNoteKind::Drag => abs_dt <= limits.drag,
                    SimpleNoteKind::Flick => abs_dt < limits.flick,
                };
                let flick_eligible = simple_kind == SimpleNoteKind::Flick && abs_dt < limits.flick;
                let bucket = classify_zone_bucket(&note.kind, rel_time, limits);

                // Skip notes that neither render nor compete in any input path.
                // Note: Drag / Flick in `JudgeStatus::PreJudge` are still falling toward
                // the judge line (committed at `t >= note.time`) and remain active in
                // `judge.rs` line 755, so keep their zone visible until `Judged`.
                let can_render = bucket.is_some_and(|b| {
                    simple_kind.selected(config)
                        && bucket_selected(b, config)
                        && !(click_pre_judged && abs_dt >= limits.good)
                });
                if !can_render && !touch_down_eligible {
                    continue;
                }

                let (cos_a, sin_a, wx, wy) = *line_geom.get_or_insert_with(|| {
                    let world_pos = line.cached_world_pos.unwrap_or_else(|| JudgeLine::fetch_pos(line, res, &chart.lines));
                    let rad = line.object.rotation.sample_at(t).to_radians();
                    let (s, c) = rad.sin_cos();
                    (c, s, world_pos.x, world_pos.y)
                });
                let note_x = note.object.translation.0.sample_at(t);
                let offset = cos_a * wx + sin_a * wy + note_x;
                let offset_y = -sin_a * wx + cos_a * wy;

                active_notes.push(ActiveNote {
                    line_id,
                    note_time: note.time,
                    note_id,
                    kind: simple_kind,
                    cos_a,
                    sin_a,
                    offset,
                    offset_y,
                    rel_time,
                    abs_dt,
                    touch_down_eligible,
                    flick_eligible,
                    bucket,
                    click_pre_judged,
                });
            }
        }

        if active_notes.is_empty() {
            return;
        }

        // Collect active BlockArea touch geometry once for the frame (matching `Judge::update_gameplay`).
        let block_geometry: Vec<BlockTouchGeometry> = if chart.has_block_areas() {
            chart.block_touch_geometry(t as f64, res.aspect_ratio)
        } else {
            Vec::new()
        };
        let block_count = block_geometry.len().min(MAX_BLOCKS);

        let inv_aspect = res.inv_aspect_ratio;
        let flip_x_sign = if config.flip_x() { -1.0_f32 } else { 1.0_f32 };

        // Draw renderable notes ordered from lowest alpha to highest alpha so higher-priority
        // / closer-to-0ms zones read clearly on top when multiple zones overlap.
        for (idx, note) in active_notes.iter().enumerate() {
            let Some(bucket) = note.bucket else { continue };
            if !note.kind.selected(config) || !bucket_selected(bucket, config) {
                continue;
            }
            if note.click_pre_judged && note.abs_dt >= limits.good {
                continue;
            }
            let alpha = compute_zone_alpha(note.rel_time, config, limits) * res.alpha;
            if alpha <= 1e-4 {
                continue;
            }
            let mut color = bucket_base_color(bucket, res);
            color.a = alpha;
            draw_indices.push((idx, alpha, color));
        }

        if draw_indices.is_empty() {
            return;
        }
        draw_indices.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut masked_mat: Option<Material> = None;
        let mut blocks_uploaded = false;
        let mut using_custom = false;
        let sweep_union = config.judgment_zone_sweep_union;

        for &(idx, _alpha, color) in draw_indices.iter() {
            let target = active_notes[idx];
            let is_swept_drag = sweep_union
                && target.kind == SimpleNoteKind::Drag
                && sample_drag_sweep(chart, &target, t, spd, limits, inv_aspect, sweep_poses);

            if is_swept_drag {
                flush_native_batch(batch_vertices, batch_indices);
                let mat = *masked_mat.get_or_insert_with(|| {
                    ZONE_MATERIAL.with(|slot| slot.borrow_mut().get_or_insert_with(create_material).material)
                });
                if !blocks_uploaded && block_count > 0 {
                    for (i, block) in block_geometry.iter().take(block_count).enumerate() {
                        let m = block.rotation.matrix();
                        let (cos_r, sin_r) = (m[(0, 0)], m[(1, 0)]);
                        mat.set_uniform(&format!("block_pos[{i}]"), vec4(block.center.x, block.center.y, cos_r, sin_r));
                        let signed_hx = if block.subtract { -block.half.x } else { block.half.x };
                        mat.set_uniform(
                            &format!("block_size[{i}]"),
                            vec4(signed_hx, block.half.y, block.inset_half.x, block.inset_half.y),
                        );
                    }
                    blocks_uploaded = true;
                }
                if !using_custom {
                    gl_use_material(mat);
                    using_custom = true;
                }
                let sweep_count = sweep_poses.len().min(MAX_COMPETITORS);
                for (i, &(cc, cs, co)) in sweep_poses.iter().take(sweep_count).enumerate() {
                    mat.set_uniform(&format!("comp_a[{i}]"), vec4(cc, cs, co, 0.0));
                }
                mat.set_uniform("target_strip", vec4(target.cos_a, target.sin_a, target.offset, target.offset_y));
                mat.set_uniform("target_extra", vec4(target.abs_dt, 0.0, limits.wide_half_x, limits.world_unit));
                mat.set_uniform("target_params", vec4(-2.0, sweep_count as f32, block_count as f32, flip_x_sign));
                mat.set_uniform("bounds_params", vec4(inv_aspect, limits.bad, limits.good, 0.0));

                let verts = [
                    Vertex::new(-1.0, -inv_aspect, 0.0, -1.0, -inv_aspect, color),
                    Vertex::new(1.0, -inv_aspect, 0.0, 1.0, -inv_aspect, color),
                    Vertex::new(1.0, inv_aspect, 0.0, 1.0, inv_aspect, color),
                    Vertex::new(-1.0, inv_aspect, 0.0, -1.0, inv_aspect, color),
                ];
                let idxs: [u16; 6] = [0, 1, 2, 0, 2, 3];
                let gl = unsafe { get_internal_gl() };
                gl.quad_gl.texture(None);
                gl.quad_gl.draw_mode(DrawMode::Triangles);
                gl.quad_gl.geometry(&verts, &idxs);
                continue;
            }

            // Effective x half-width for this note: Tap/Hold use ±1.9 wu (and Early-Bad
            // Tap/Hold taper inward via `B - 0.04 * max(dx_wu - 0.9, 0)`), Drag/Flick use ±2.1 wu.
            let mut target_half_x = target.kind.half_width(limits);
            if target.kind.is_tap_hold() && target.rel_time < 0.0 && target.abs_dt > limits.good {
                let max_dx_wu = BAD_REDUCE_START_WU + (limits.bad - target.abs_dt).max(0.0) / BAD_REDUCE_RATE;
                target_half_x = target_half_x.min(max_dx_wu * limits.world_unit);
            }
            if target_half_x <= 1e-5 {
                continue;
            }
            let lo = target.offset - target_half_x;
            let hi = target.offset + target_half_x;
            let (poly, poly_len) = clip_strip_to_viewport(target.cos_a, target.sin_a, lo, hi, inv_aspect);
            if poly_len < 3 {
                continue;
            }

            competitors.clear();
            let mut fully_occluded = false;
            if target.kind != SimpleNoteKind::Drag {
                let is_flick = target.kind == SimpleNoteKind::Flick;
                for (c_idx, cand) in active_notes.iter().enumerate() {
                    if c_idx == idx {
                        continue;
                    }
                    let eligible = if is_flick { cand.flick_eligible } else { cand.touch_down_eligible };
                    if !eligible {
                        continue;
                    }
                    // In click matching, every candidate uses `click_half_x` (±1.9 wu), with
                    // Early-Bad x taper applied to Tap/Hold; Flick matching uses `wide_half_x` (±2.1 wu).
                    let mut cand_half_x = if is_flick { limits.wide_half_x } else { limits.click_half_x };
                    if !is_flick && cand.kind.is_tap_hold() && cand.rel_time < 0.0 && cand.abs_dt > limits.good {
                        let max_dx_wu = BAD_REDUCE_START_WU + (limits.bad - cand.abs_dt).max(0.0) / BAD_REDUCE_RATE;
                        cand_half_x = cand_half_x.min(max_dx_wu * limits.world_unit);
                    }
                    if cand_half_x <= 1e-5 {
                        continue;
                    }
                    let (overlaps, dominated) = strip_relation(&target, cand, target_half_x, cand_half_x);
                    if dominated {
                        fully_occluded = true;
                        break;
                    }
                    if !overlaps {
                        continue;
                    }
                    let tie_bias = if precedes_in_judge_order(cand, &target) { -1e-6 } else { 1e-6 };
                    let cand_tier = if cand.kind.is_tap_hold() { 1.0_f32 } else { 0.0_f32 };
                    competitors.push((
                        cand.cos_a,
                        cand.sin_a,
                        cand.offset,
                        cand.offset_y,
                        cand.abs_dt,
                        cand_tier,
                        cand_half_x,
                        tie_bias,
                    ));
                }
            }

            if fully_occluded {
                continue;
            }

            // Fast native batched path: exact Early-Bad x taper is already folded into
            // `target_half_x`, so notes with no active competitors and no active BlockAreas
            // batch directly into `quad_gl`'s default untextured pipeline.
            let needs_shader = block_count > 0 || !competitors.is_empty();

            if !needs_shader {
                if using_custom {
                    gl_use_default_material();
                    using_custom = false;
                }
                let tri_indices = (poly_len - 2) * 3;
                if batch_vertices.len() + poly_len > MAX_BATCH_VERTS || batch_indices.len() + tri_indices > MAX_BATCH_INDICES {
                    flush_native_batch(batch_vertices, batch_indices);
                }
                let base = batch_vertices.len() as u16;
                for &(px, py) in &poly[..poly_len] {
                    batch_vertices.push(Vertex::new(px, py, 0.0, 0.0, 0.0, color));
                }
                for i in 1..(poly_len - 1) {
                    batch_indices.push(base);
                    batch_indices.push(base + i as u16);
                    batch_indices.push(base + i as u16 + 1);
                }
                continue;
            }

            // Flush any preceding unoccluded batch in exact back-to-front order before
            // submitting a shader-masked zone.
            flush_native_batch(batch_vertices, batch_indices);

            let mat = *masked_mat.get_or_insert_with(|| {
                ZONE_MATERIAL.with(|slot| slot.borrow_mut().get_or_insert_with(create_material).material)
            });
            if !blocks_uploaded && block_count > 0 {
                for (i, block) in block_geometry.iter().take(block_count).enumerate() {
                    let m = block.rotation.matrix();
                    let (cos_r, sin_r) = (m[(0, 0)], m[(1, 0)]);
                    mat.set_uniform(&format!("block_pos[{i}]"), vec4(block.center.x, block.center.y, cos_r, sin_r));
                    let signed_hx = if block.subtract { -block.half.x } else { block.half.x };
                    mat.set_uniform(
                        &format!("block_size[{i}]"),
                        vec4(signed_hx, block.half.y, block.inset_half.x, block.inset_half.y),
                    );
                }
                blocks_uploaded = true;
            }
            if !using_custom {
                gl_use_material(mat);
                using_custom = true;
            }

            if competitors.len() > MAX_COMPETITORS {
                competitors.sort_by(|a, b| a.4.total_cmp(&b.4));
                competitors.truncate(MAX_COMPETITORS);
            }

            let comp_count = competitors.len();
            for (i, &(cc, cs, cox, coy, cdt, ctier, chalf, cbias)) in competitors.iter().enumerate() {
                mat.set_uniform(&format!("comp_a[{i}]"), vec4(cc, cs, cox, coy));
                mat.set_uniform(&format!("comp_b[{i}]"), vec4(cdt, ctier, chalf, cbias));
            }
            let mode = if target.kind == SimpleNoteKind::Drag {
                -1.0_f32
            } else {
                1.0_f32
            };
            let target_tier = if target.kind.is_tap_hold() { 1.0_f32 } else { 0.0_f32 };
            mat.set_uniform("target_strip", vec4(target.cos_a, target.sin_a, target.offset, target.offset_y));
            mat.set_uniform("target_extra", vec4(target.abs_dt, target_tier, target_half_x, limits.world_unit));
            mat.set_uniform("target_params", vec4(mode, comp_count as f32, block_count as f32, flip_x_sign));
            mat.set_uniform("bounds_params", vec4(inv_aspect, limits.bad, limits.good, 0.0));

            let mut verts = [Vertex::new(0.0, 0.0, 0.0, 0.0, 0.0, color); 8];
            for (i, &(px, py)) in poly[..poly_len].iter().enumerate() {
                verts[i] = Vertex::new(px, py, 0.0, px, py, color);
            }
            let mut idxs = [0u16; 18];
            let mut idx_len = 0;
            for i in 1..(poly_len - 1) {
                idxs[idx_len] = 0;
                idxs[idx_len + 1] = i as u16;
                idxs[idx_len + 2] = i as u16 + 1;
                idx_len += 3;
            }
            let gl = unsafe { get_internal_gl() };
            gl.quad_gl.texture(None);
            gl.quad_gl.draw_mode(DrawMode::Triangles);
            gl.quad_gl.geometry(&verts[..poly_len], &idxs[..idx_len]);
        }

        if using_custom {
            gl_use_default_material();
        }
        flush_native_batch(batch_vertices, batch_indices);
    });
}

mod shader {
    pub const VERTEX: &str = r#"#version 450 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec2 texcoord;
layout(location = 2) in uvec4 color0;

layout(set = 0, binding = 0) uniform Uniforms {
    mat4 Projection;
    mat4 Model;
    vec4 _Time;
    vec4 target_strip;
    vec4 target_extra;
    vec4 target_params;
    vec4 bounds_params;
    vec4 comp_a[48];
    vec4 comp_b[48];
    vec4 block_pos[24];
    vec4 block_size[24];
};

layout(location = 0) out vec4 color;
layout(location = 1) out vec2 chartPos;

void main() {
    gl_Position = Projection * Model * vec4(position, 1.0);
    color = vec4(color0) / 255.0;
    chartPos = texcoord;
}"#;

    pub const FRAGMENT: &str = r#"#version 450 core
layout(location = 0) in vec4 color;
layout(location = 1) in vec2 chartPos;

layout(set = 0, binding = 0) uniform Uniforms {
    mat4 Projection;
    mat4 Model;
    vec4 _Time;
    vec4 target_strip;
    vec4 target_extra;
    vec4 target_params;
    vec4 bounds_params;
    vec4 comp_a[48];
    vec4 comp_b[48];
    vec4 block_pos[24];
    vec4 block_size[24];
};

layout(location = 0) out vec4 fragColor;

void main() {
    float invAspect = bounds_params.x;
    if (abs(chartPos.x) > 1.0 || abs(chartPos.y) > invAspect) {
        discard;
    }

    float mode = target_params.x;
    float targetDt = target_extra.x;
    float targetTier = target_extra.y;
    float targetHalfX = target_extra.z;
    float worldUnit = max(target_extra.w, 0.00001);
    const float TIE_WIN = 0.01;
    const float MAN_Y_W = 1.0 / 2.2;

    float targetDist = 0.0;
    if (mode >= -1.5) {
        targetDist = abs(dot(target_strip.xy, chartPos) - target_strip.z);
        if (targetDist > targetHalfX) {
            discard;
        }
    }

    // Active BlockArea touch exclusion (`touch_blocked_by_geometry` even-odd + inset rule).
    int blockCount = int(target_params.z + 0.5);
    if (blockCount > 0) {
        vec2 blockPt = vec2(chartPos.x * target_params.w, chartPos.y);
        bool normal = false;
        bool subtract = false;
        bool insetNormal = false;
        bool insetSubtract = false;
        for (int i = 0; i < 24; i++) {
            if (i >= blockCount) { break; }
            vec4 bp = block_pos[i];
            vec4 bs = block_size[i];
            vec2 d = blockPt - bp.xy;
            vec2 local = vec2(bp.z * d.x - bp.w * d.y, bp.w * d.x + bp.z * d.y);
            vec2 absLocal = abs(local);
            bool isSub = bs.x < 0.0;
            vec2 halfSz = vec2(abs(bs.x), bs.y);
            bool inside = absLocal.x <= halfSz.x && absLocal.y <= halfSz.y;
            bool insideInset = absLocal.x <= bs.z && absLocal.y <= bs.w;
            if (isSub) {
                if (inside) { subtract = !subtract; }
                if (insideInset) { insetSubtract = !insetSubtract; }
            } else {
                if (inside) { normal = true; }
                if (insideInset) { insetNormal = true; }
            }
        }
        if ((normal != subtract) && (insetNormal != insetSubtract)) {
            discard;
        }
    }

    // Swept Drag union (`mode == -2.0`): comp_a[0..sweepCount] hold sampled strip
    // poses `(cos_a, sin_a, offset_x, 0)` across `[t, note.time + drag_limit]`.
    if (mode < -1.5) {
        int sweepCount = int(target_params.y + 0.5);
        bool hit = false;
        if (sweepCount > 0) {
            vec4 prev = comp_a[0];
            float prevD = dot(prev.xy, chartPos) - prev.z;
            if (abs(prevD) <= targetHalfX) {
                hit = true;
            } else {
                for (int i = 1; i < 48; i++) {
                    if (i >= sweepCount) { break; }
                    vec4 curr = comp_a[i];
                    float currD = dot(curr.xy, chartPos) - curr.z;
                    if (abs(currD) <= targetHalfX) {
                        hit = true;
                        break;
                    }
                    if (dot(prev.xy, curr.xy) > 0.0 && prevD * currD <= 0.0) {
                        hit = true;
                        break;
                    }
                    prev = curr;
                    prevD = currD;
                }
            }
        }
        if (!hit) {
            discard;
        }
    }

    // Per-pixel input priority competition (Terrysquid `opus/1226031520301449218`):
    // - Within `0.01s`: Tap/Hold beats Drag/Flick; same tier compares weighted
    //   Manhattan distance `(|dx| + |dy| / 2.2) / worldUnit`.
    // - Beyond `0.01s`: smaller `|dt|` wins (exact yellow-note & red-note protection).
    if (mode >= 0.0) {
        float targetDy = abs((-target_strip.y * chartPos.x + target_strip.x * chartPos.y) - target_strip.w);
        float targetMan = (targetDist + targetDy * MAN_Y_W) / worldUnit;
        int compCount = int(target_params.y + 0.5);
        for (int i = 0; i < 48; i++) {
            if (i >= compCount) { break; }
            vec4 ca = comp_a[i];
            vec4 cb = comp_b[i];
            float cDist = abs(dot(ca.xy, chartPos) - ca.z);
            if (cDist >= cb.z) {
                continue;
            }
            float cDt = cb.x;
            float cTier = cb.y;
            bool cWins = false;
            if (abs(cDt - targetDt) <= TIE_WIN) {
                if (abs(cTier - targetTier) > 0.5) {
                    cWins = cTier > targetTier;
                } else {
                    float cDy = abs((-ca.y * chartPos.x + ca.x * chartPos.y) - ca.w);
                    float cMan = (cDist + cDy * MAN_Y_W) / worldUnit + cb.w;
                    cWins = cMan < targetMan;
                }
            } else {
                cWins = cDt < targetDt;
            }
            if (cWins) {
                discard;
            }
        }
    }

    fragColor = color;
}"#;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn click_buckets_follow_judge_early_offset() {
        let normal = JudgeLimits::new(false, 9.0 / 16.0, 1.0 / 60.0);
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.221, normal), None);
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.20, normal), Some(ZoneJudgeBucket::EarlyBad));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.12, normal), Some(ZoneJudgeBucket::EarlyGood));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.05, normal), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.07, normal), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.17, normal), Some(ZoneJudgeBucket::LateGood));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.185, normal), Some(ZoneJudgeBucket::LateBad));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.21, normal), None);

        // 60 FPS Challenge Mode: P≈48.3ms, G≈98.3ms, B≈148.3ms, F≈84.6ms, D=100ms.
        let chal60 = JudgeLimits::new(true, 9.0 / 16.0, 1.0 / 60.0);
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.149, chal60), None);
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.12, chal60), Some(ZoneJudgeBucket::EarlyBad));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.07, chal60), Some(ZoneJudgeBucket::EarlyGood));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.045, chal60), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.045, chal60), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.09, chal60), Some(ZoneJudgeBucket::LateGood));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.105, chal60), Some(ZoneJudgeBucket::LateBad));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.12, chal60), None);
        // Normal edge Bad reduction reaches G at 1.9 wu; Challenge retains positive Bad margin.
        assert!((normal.effective_bad(normal.click_half_x) - normal.good).abs() < 1e-5);
        assert!(chal60.effective_bad(chal60.click_half_x) > chal60.good + 0.005);
    }

    #[test]
    fn hold_drag_flick_buckets_match_judge_windows() {
        let hold = NoteKind::Hold { end_time: 1.0, end_height: 1.0 };
        let normal = JudgeLimits::new(false, 9.0 / 16.0, 1.0 / 60.0);
        assert_eq!(classify_zone_bucket(&hold, -0.20, normal), Some(ZoneJudgeBucket::EarlyGood));
        assert_eq!(classify_zone_bucket(&hold, -0.12, normal), Some(ZoneJudgeBucket::EarlyGood));
        assert_eq!(classify_zone_bucket(&hold, 0.0, normal), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&hold, 0.17, normal), Some(ZoneJudgeBucket::LateGood));
        assert_eq!(classify_zone_bucket(&hold, 0.19, normal), None);
        assert_eq!(classify_zone_bucket(&NoteKind::Drag, -0.10, normal), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Drag, 0.10, normal), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Drag, 0.101, normal), None);
        assert_eq!(classify_zone_bucket(&NoteKind::Flick, -0.141, normal), None);
        assert_eq!(classify_zone_bucket(&NoteKind::Flick, -0.13, normal), Some(ZoneJudgeBucket::Perfect));

        let chal120 = JudgeLimits::new(true, 9.0 / 16.0, 1.0 / 120.0);
        assert_eq!(classify_zone_bucket(&hold, -0.12, chal120), Some(ZoneJudgeBucket::EarlyGood));
        assert_eq!(classify_zone_bucket(&hold, 0.03, chal120), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Drag, 0.10, chal120), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Drag, 0.101, chal120), None);
        assert_eq!(classify_zone_bucket(&NoteKind::Flick, 0.075, chal120), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Flick, 0.080, chal120), None);
    }

    #[test]
    fn alpha_ramps_linearly_across_220ms_window() {
        let mut cfg = Config::default();
        cfg.judgment_zone_opacity_min = 20.0;
        cfg.judgment_zone_opacity_max = 80.0;
        let normal = JudgeLimits::new(false, 9.0 / 16.0, 1.0 / 60.0);
        assert!((compute_zone_alpha(-0.22, &cfg, normal) - 0.2).abs() < 1e-5);
        assert!((compute_zone_alpha(-0.11, &cfg, normal) - 0.5).abs() < 1e-5);
        assert!((compute_zone_alpha(0.0, &cfg, normal) - 0.8).abs() < 1e-5);
        assert!((compute_zone_alpha(0.11, &cfg, normal) - 0.5).abs() < 1e-5);
        assert!((compute_zone_alpha(0.22, &cfg, normal) - 0.2).abs() < 1e-5);

        let chal = JudgeLimits::new(true, 9.0 / 16.0, 1.0 / 60.0);
        assert!((compute_zone_alpha(-chal.bad, &cfg, chal) - 0.2).abs() < 1e-5);
        assert!((compute_zone_alpha(0.0, &cfg, chal) - 0.8).abs() < 1e-5);
        assert!((compute_zone_alpha(chal.bad, &cfg, chal) - 0.2).abs() < 1e-5);
    }

    #[test]
    fn clip_strip_matches_axis_aligned_and_rotated_viewport_bounds() {
        let inv_aspect = 9.0 / 16.0;
        let (poly, len) = clip_strip_to_viewport(1.0, 0.0, -0.2, 0.2, inv_aspect);
        assert_eq!(len, 4);
        for &(x, y) in &poly[..len] {
            assert!(x >= -0.2 - 1e-5 && x <= 0.2 + 1e-5);
            assert!(y >= -inv_aspect - 1e-5 && y <= inv_aspect + 1e-5);
        }
        let (off, off_len) = clip_strip_to_viewport(1.0, 0.0, 2.0, 2.5, inv_aspect);
        assert_eq!(off_len, 0);
        let _ = off;
        let rad = (-95.0_f32).to_radians();
        let (s, c) = rad.sin_cos();
        let (rot_poly, rot_len) = clip_strip_to_viewport(c, s, -0.2, 0.2, inv_aspect);
        assert!(rot_len >= 4 && rot_len <= 6);
        for &(x, y) in &rot_poly[..rot_len] {
            assert!(x.abs() <= 1.0 + 1e-4 && y.abs() <= inv_aspect + 1e-4);
            let d = c * x + s * y;
            assert!(d >= -0.2 - 1e-4 && d <= 0.2 + 1e-4);
        }
    }
}
