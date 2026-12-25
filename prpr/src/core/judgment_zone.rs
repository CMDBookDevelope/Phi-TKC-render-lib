//! Real-time Judgment Zone Display synchronized with `crate::judge`.
//!
//! Renders the exact 2D touch-judgeable region (Region A) for every eligible
//! note in the `[-LIMIT_BAD, +LIMIT_BAD]` window, including:
//! - Judge-line world translation (with parent chains), rotation, and note
//!   lateral motion (`note.object.translation.0`);
//! - Full perpendicular strip extent clipped to the playable chart viewport;
//! - Exact per-pixel input priority / competition matching `Judge::update_gameplay`
//!   (including `EARLY_OFFSET`, distance penalty, `Flick` key narrowing, and
//!   `Drag` rejection / yellow-note protection);
//! - Active `BlockArea` touch exclusion (`touch_blocked_by_geometry` even-odd +
//!   inset rule, respecting `flip_x`).

use super::{block::BlockTouchGeometry, Chart, JudgeLine, NoteKind, Resource, NOTE_WIDTH_RATIO_BASE};
use crate::config::Config;
use crate::judge::{JudgeStatus, DIST_FACTOR, EARLY_OFFSET, LIMIT_BAD, LIMIT_GOOD, LIMIT_PERFECT, X_DIFF_MAX};
use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation, PipelineParams, UniformType};
use macroquad::prelude::*;
use std::cell::RefCell;

const MAX_COMPETITORS: usize = 64;
const MAX_BLOCKS: usize = 24;
const MAX_BATCH_VERTS: usize = 4096;
const MAX_BATCH_INDICES: usize = 4096;

/// Matches `closest.3` initial threshold in `Judge::update_gameplay`.
const MAX_DIST_PENALTY: f32 = ((X_DIFF_MAX / NOTE_WIDTH_RATIO_BASE) - 1.0) * DIST_FACTOR;
const INITIAL_CLOSEST_KEY: f32 = LIMIT_BAD + MAX_DIST_PENALTY;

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

    /// Extra key offset applied in `Judge::update_gameplay` lines 781-785.
    #[inline]
    fn competition_bonus(self) -> f32 {
        match self {
            Self::Flick | Self::Drag => LIMIT_GOOD,
            Self::Click | Self::Hold => 0.0,
        }
    }
}

/// Effective `dt` used by `Judge::update_gameplay` lines 761-765.
#[inline]
pub(crate) fn effective_judge_dt(rel_time: f32) -> f32 {
    let raw_dt = -rel_time;
    if raw_dt < 0.0 {
        (raw_dt + EARLY_OFFSET).min(0.0).abs()
    } else {
        raw_dt
    }
}

/// Classify a note's current judgment tier strictly following `Judge::update_gameplay`.
///
/// Returns `None` when the note cannot be judged at `rel_time` (in seconds,
/// relative to the note's 0ms target time, already divided by `speed`).
pub(crate) fn classify_zone_bucket(kind: &NoteKind, rel_time: f32) -> Option<ZoneJudgeBucket> {
    if !rel_time.is_finite() || rel_time < -LIMIT_BAD || rel_time > LIMIT_BAD {
        return None;
    }
    match kind {
        NoteKind::Drag => {
            // `Judge::update_gameplay` lines 914-939: any unblocked touch inside
            // `[-LIMIT_BAD, +LIMIT_BAD]` pre-judges Drag as Perfect.
            Some(ZoneJudgeBucket::Perfect)
        }
        NoteKind::Flick => {
            // `Judge::update_gameplay` lines 772-789: Flick requires `eff_dt <= LIMIT_GOOD`
            // and `eff_dt + LIMIT_GOOD < INITIAL_CLOSEST_KEY`, and always commits Perfect.
            let eff = effective_judge_dt(rel_time);
            if eff <= LIMIT_GOOD && eff + LIMIT_GOOD < INITIAL_CLOSEST_KEY {
                Some(ZoneJudgeBucket::Perfect)
            } else {
                None
            }
        }
        NoteKind::Hold { .. } => {
            // `Judge::update_gameplay` lines 772-814: Hold head accepts `eff_dt <= LIMIT_GOOD`,
            // judging Perfect when `eff_dt <= LIMIT_PERFECT` and Good otherwise.
            let eff = effective_judge_dt(rel_time);
            if eff > LIMIT_GOOD {
                None
            } else if eff <= LIMIT_PERFECT {
                Some(ZoneJudgeBucket::Perfect)
            } else if rel_time < 0.0 {
                Some(ZoneJudgeBucket::EarlyGood)
            } else {
                Some(ZoneJudgeBucket::LateGood)
            }
        }
        NoteKind::Click => {
            // `Judge::update_gameplay` lines 772-824: Click accepts `eff_dt <= LIMIT_BAD`.
            // Because `EARLY_OFFSET = 0.07`, late clicks inside `(0, +0.22]` have
            // `eff_dt <= 0.15 <= LIMIT_GOOD`, so Click has Perfect / Late-Good on the late
            // side and Early-Bad / Early-Good / Perfect on the early side.
            let eff = effective_judge_dt(rel_time);
            if eff > LIMIT_BAD {
                None
            } else if eff <= LIMIT_PERFECT {
                Some(ZoneJudgeBucket::Perfect)
            } else if eff <= LIMIT_GOOD {
                if rel_time < 0.0 {
                    Some(ZoneJudgeBucket::EarlyGood)
                } else {
                    Some(ZoneJudgeBucket::LateGood)
                }
            } else if rel_time < 0.0 {
                Some(ZoneJudgeBucket::EarlyBad)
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
/// Linearly ramps `min -> max` over `[-220ms, 0ms]` and `max -> min` over `[0ms, +220ms]`.
#[inline]
pub(crate) fn compute_zone_alpha(rel_time: f32, config: &Config) -> f32 {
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
    let progress = (1.0 - rel_time.abs() / LIMIT_BAD).clamp(0.0, 1.0);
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
    rel_time: f32,
    eff_dt: f32,
    base_key: f32,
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
    competitors: Vec<(f32, f32, f32, f32)>,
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
    let mut uniforms = Vec::with_capacity(3 + MAX_COMPETITORS + MAX_BLOCKS * 2);
    uniforms.push(("target_strip".to_owned(), UniformType::Float4));
    uniforms.push(("target_params".to_owned(), UniformType::Float4));
    uniforms.push(("bounds_params".to_owned(), UniformType::Float4));
    uniforms.extend((0..MAX_COMPETITORS).map(|i| (format!("comp[{i}]"), UniformType::Float4)));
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
fn strip_relation(t: &ActiveNote, c: &ActiveNote, t_max_key: f32) -> (bool, bool) {
    if c.base_key > t_max_key + 1e-5 {
        return (false, false);
    }
    let dot = t.cos_a * c.cos_a + t.sin_a * c.sin_a;
    if dot > 0.9999 {
        let delta = (t.offset - c.offset).abs();
        if delta > 2.0 * X_DIFF_MAX + 1e-4 {
            return (false, false);
        }
        let dominated = delta < 1e-4 && (c.base_key < t.base_key - 1e-6 || (c.base_key <= t.base_key + 1e-6 && precedes_in_judge_order(c, t)));
        return (true, dominated);
    }
    if dot < -0.9999 {
        let delta = (t.offset + c.offset).abs();
        if delta > 2.0 * X_DIFF_MAX + 1e-4 {
            return (false, false);
        }
        let dominated = delta < 1e-4 && (c.base_key < t.base_key - 1e-6 || (c.base_key <= t.base_key + 1e-6 && precedes_in_judge_order(c, t)));
        return (true, dominated);
    }
    (true, false)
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
    let time_lo = t - LIMIT_BAD * spd;
    let time_hi = t + LIMIT_BAD * spd;

    ZONE_SCRATCH.with(|scratch_cell| {
        let mut scratch = scratch_cell.borrow_mut();
        let ZoneScratch {
            active_notes,
            draw_indices,
            competitors,
            batch_vertices,
            batch_indices,
        } = &mut *scratch;
        active_notes.clear();
        draw_indices.clear();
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
                if rel_time < -LIMIT_BAD || rel_time > LIMIT_BAD {
                    continue;
                }
                let simple_kind = SimpleNoteKind::from_kind(&note.kind);
                let click_pre_judged = !autoplay && simple_kind == SimpleNoteKind::Click && matches!(note.judge, JudgeStatus::PreJudge);
                let eff_dt = effective_judge_dt(rel_time);
                let base_key = eff_dt + simple_kind.competition_bonus();
                let max_dt = if simple_kind == SimpleNoteKind::Click { LIMIT_BAD } else { LIMIT_GOOD };
                let touch_down_eligible = eff_dt <= max_dt && base_key < INITIAL_CLOSEST_KEY;
                let flick_eligible = matches!(simple_kind, SimpleNoteKind::Flick | SimpleNoteKind::Drag) && touch_down_eligible;
                let bucket = classify_zone_bucket(&note.kind, rel_time);

                // Skip notes that neither render nor compete in any input path.
                // Note: Drag / Flick in `JudgeStatus::PreJudge` are still falling toward
                // the judge line (committed at `t >= note.time`) and remain active in
                // `judge.rs` line 755, so keep their zone visible until `Judged`.
                let can_render = bucket.is_some_and(|b| {
                    simple_kind.selected(config)
                        && bucket_selected(b, config)
                        && !(click_pre_judged && eff_dt > LIMIT_GOOD)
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

                active_notes.push(ActiveNote {
                    line_id,
                    note_time: note.time,
                    note_id,
                    kind: simple_kind,
                    cos_a,
                    sin_a,
                    offset,
                    rel_time,
                    eff_dt,
                    base_key,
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
            if note.click_pre_judged && note.eff_dt > LIMIT_GOOD {
                continue;
            }
            let alpha = compute_zone_alpha(note.rel_time, config) * res.alpha;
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

        for &(idx, _alpha, color) in draw_indices.iter() {
            let target = active_notes[idx];
            let lo = target.offset - X_DIFF_MAX;
            let hi = target.offset + X_DIFF_MAX;
            let (poly, poly_len) = clip_strip_to_viewport(target.cos_a, target.sin_a, lo, hi, inv_aspect);
            if poly_len < 3 {
                continue;
            }

            competitors.clear();
            let mut fully_occluded = false;
            if target.kind != SimpleNoteKind::Drag {
                let t_max_key = (target.base_key + MAX_DIST_PENALTY).min(INITIAL_CLOSEST_KEY);
                let is_flick = target.kind == SimpleNoteKind::Flick;
                for (c_idx, cand) in active_notes.iter().enumerate() {
                    if c_idx == idx {
                        continue;
                    }
                    let eligible = if is_flick { cand.flick_eligible } else { cand.touch_down_eligible };
                    if !eligible {
                        continue;
                    }
                    let (overlaps, dominated) = strip_relation(&target, cand, t_max_key);
                    if dominated {
                        fully_occluded = true;
                        break;
                    }
                    if !overlaps {
                        continue;
                    }
                    // Exact tie-breaking matching `Judge::update_gameplay` strict `<`:
                    // an earlier competitor beats `target` on equal key, while a later
                    // competitor must be strictly smaller.
                    let tie_bias = if precedes_in_judge_order(cand, &target) { -1e-6 } else { 1e-6 };
                    let key_base = cand.base_key + tie_bias;
                    // Deduplicate stacked notes on the exact same oriented strip.
                    let mut merged = false;
                    for existing in competitors.iter_mut() {
                        let same_dir = existing.0 * cand.cos_a + existing.1 * cand.sin_a;
                        if same_dir > 0.9999 && (existing.2 - cand.offset).abs() < 1e-4 {
                            if key_base < existing.3 {
                                existing.3 = key_base;
                            }
                            merged = true;
                            break;
                        }
                    }
                    if !merged {
                        competitors.push((cand.cos_a, cand.sin_a, cand.offset, key_base));
                    }
                }
            }

            if fully_occluded {
                continue;
            }

            // Fast native batched path: notes with no active competitors, no active
            // BlockAreas, and full strip key eligibility (`base_key + MAX_DIST_PENALTY < INITIAL_CLOSEST_KEY`,
            // which holds for all Drags and all Click/Hold notes with `eff_dt < LIMIT_BAD`)
            // batch directly into `quad_gl`'s default untextured pipeline with zero
            // custom shader switches or render-pass splits.
            let key_can_clip_edges = target.kind != SimpleNoteKind::Drag
                && target.base_key + MAX_DIST_PENALTY >= INITIAL_CLOSEST_KEY - 1e-5;
            let needs_shader = block_count > 0 || !competitors.is_empty() || key_can_clip_edges;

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
                competitors.sort_by(|a, b| a.3.total_cmp(&b.3));
                competitors.truncate(MAX_COMPETITORS);
            }

            let comp_count = competitors.len();
            for (i, &(cc, cs, co, ck)) in competitors.iter().enumerate() {
                mat.set_uniform(&format!("comp[{i}]"), vec4(cc, cs, co, ck));
            }
            let bonus = if target.kind == SimpleNoteKind::Drag {
                -1.0
            } else {
                target.kind.competition_bonus()
            };
            mat.set_uniform("target_strip", vec4(target.cos_a, target.sin_a, target.offset, target.eff_dt));
            mat.set_uniform("target_params", vec4(bonus, comp_count as f32, block_count as f32, flip_x_sign));
            mat.set_uniform("bounds_params", vec4(inv_aspect, X_DIFF_MAX, NOTE_WIDTH_RATIO_BASE, DIST_FACTOR));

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
    vec4 target_params;
    vec4 bounds_params;
    vec4 comp[64];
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
    vec4 target_params;
    vec4 bounds_params;
    vec4 comp[64];
    vec4 block_pos[24];
    vec4 block_size[24];
};

layout(location = 0) out vec4 fragColor;

void main() {
    float invAspect = bounds_params.x;
    if (abs(chartPos.x) > 1.0 || abs(chartPos.y) > invAspect) {
        discard;
    }

    float xDiffMax = bounds_params.y;
    float noteWidthBase = bounds_params.z;
    float distFactor = bounds_params.w;

    float targetDist = abs(dot(target_strip.xy, chartPos) - target_strip.z);
    if (targetDist > xDiffMax) {
        discard;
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

    // Per-pixel input priority competition (`Judge::update_gameplay` lines 750-797).
    float bonus = target_params.x;
    if (bonus >= 0.0) {
        float maxDistPenalty = max(xDiffMax / noteWidthBase - 1.0, 0.0) * distFactor;
        float initialClosestKey = 0.22 + maxDistPenalty;
        float targetKey = target_strip.w + bonus + max(targetDist / noteWidthBase - 1.0, 0.0) * distFactor;
        if (targetKey >= initialClosestKey) {
            discard;
        }
        int compCount = int(target_params.y + 0.5);
        for (int i = 0; i < 64; i++) {
            if (i >= compCount) { break; }
            vec4 c = comp[i];
            float cDist = abs(dot(c.xy, chartPos) - c.z);
            if (cDist > xDiffMax) {
                continue;
            }
            float cKey = c.w + max(cDist / noteWidthBase - 1.0, 0.0) * distFactor;
            if (cKey < targetKey) {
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
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.221), None);
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.20), Some(ZoneJudgeBucket::EarlyBad));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.12), Some(ZoneJudgeBucket::EarlyGood));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, -0.05), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.14), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.18), Some(ZoneJudgeBucket::LateGood));
        assert_eq!(classify_zone_bucket(&NoteKind::Click, 0.221), None);
    }

    #[test]
    fn hold_drag_flick_buckets_match_judge_windows() {
        let hold = NoteKind::Hold { end_time: 1.0, end_height: 1.0 };
        assert_eq!(classify_zone_bucket(&hold, -0.20), None);
        assert_eq!(classify_zone_bucket(&hold, -0.12), Some(ZoneJudgeBucket::EarlyGood));
        assert_eq!(classify_zone_bucket(&hold, 0.0), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&hold, 0.18), Some(ZoneJudgeBucket::LateGood));
        assert_eq!(classify_zone_bucket(&NoteKind::Drag, -0.20), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Drag, 0.20), Some(ZoneJudgeBucket::Perfect));
        assert_eq!(classify_zone_bucket(&NoteKind::Flick, -0.18), None);
        assert_eq!(classify_zone_bucket(&NoteKind::Flick, -0.10), Some(ZoneJudgeBucket::Perfect));
    }

    #[test]
    fn alpha_ramps_linearly_across_220ms_window() {
        let mut cfg = Config::default();
        cfg.judgment_zone_opacity_min = 20.0;
        cfg.judgment_zone_opacity_max = 80.0;
        assert!((compute_zone_alpha(-0.22, &cfg) - 0.2).abs() < 1e-5);
        assert!((compute_zone_alpha(-0.11, &cfg) - 0.5).abs() < 1e-5);
        assert!((compute_zone_alpha(0.0, &cfg) - 0.8).abs() < 1e-5);
        assert!((compute_zone_alpha(0.11, &cfg) - 0.5).abs() < 1e-5);
        assert!((compute_zone_alpha(0.22, &cfg) - 0.2).abs() < 1e-5);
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
