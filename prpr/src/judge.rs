use crate::{
    config::Config,
    core::{BadNote, Chart, NoteKind, Point, Resource, Vector, NOTE_WIDTH_RATIO_BASE},
    ext::{get_viewport, NotNanExt},
};
use macroquad::prelude::{
    utils::{register_input_subscriber, repeat_all_miniquad_input},
    *,
};
use macroquad::miniquad::{EventHandler, MouseButton};
use once_cell::unsync::Lazy;
use sasa::{PlaySfxParams, Sfx};
use serde::Serialize;
use std::{cell::RefCell, collections::{HashMap, HashSet}, num::FpCategory};
use tracing::debug;
use serde::Deserialize;

#[path = "block_input.rs"]
mod block_input;

pub const FLICK_SPEED_THRESHOLD: f32 = 0.8;
/// Reference Phigros judgement specification: Terrysquid《关于Phigros判定》
/// (https://www.bilibili.com/opus/1226031520301449218).
pub const LIMIT_PERFECT: f32 = 0.08;
pub const LIMIT_GOOD: f32 = 0.18;
pub const LIMIT_BAD: f32 = 0.22;
pub const LIMIT_DRAG: f32 = 0.10;
pub const LIMIT_FLICK_RATIO: f32 = 1.75;
pub const CHALLENGE_LIMIT_PERFECT: f32 = 0.04;
pub const CHALLENGE_LIMIT_GOOD: f32 = 0.09;
pub const CHALLENGE_LIMIT_BAD: f32 = 0.14;
pub const CLICK_HALF_WIDTH_WU: f32 = 1.9;
pub const WIDE_HALF_WIDTH_WU: f32 = 2.1;
pub const TIE_TIME_WINDOW: f32 = 0.01;
pub const MANHATTAN_Y_WEIGHT: f32 = 1.0 / 2.2;
pub const BAD_REDUCE_START_WU: f32 = 0.9;
pub const BAD_REDUCE_RATE: f32 = 0.04;
pub const UP_TOLERANCE: f32 = 0.05;
pub const DIST_FACTOR: f32 = 0.2;
pub(crate) const X_DIFF_MAX: f32 = 0.21 / (16. / 9.) * 2.;

pub(crate) const EARLY_OFFSET: f32 = 0.07;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JudgeLimits {
    pub perfect: f32,
    pub good: f32,
    pub bad: f32,
    pub drag: f32,
    pub flick: f32,
    /// Chart-space length of 1 Phigros world unit (`screen_height / 10 = 0.2 / aspect_ratio`).
    pub world_unit: f32,
    /// Half-width of Tap/Hold click vertical zone (`1.9 world units`) in chart coordinates.
    pub click_half_x: f32,
    /// Half-width of Drag/Flick vertical zone (`2.1 world units`) in chart coordinates.
    pub wide_half_x: f32,
    /// Average frame duration (seconds) over the last up to 10 frames.
    pub frame_dt: f32,
    pub challenge: bool,
}

impl JudgeLimits {
    pub fn new(challenge: bool, inv_aspect_ratio: f32, avg_frame_dt: f32) -> Self {
        let frame_dt = if avg_frame_dt.is_finite() && avg_frame_dt > 0.0 {
            avg_frame_dt
        } else {
            1.0 / 60.0
        };
        let (perfect, good, bad) = if challenge {
            let comp = 0.5 * frame_dt;
            (
                CHALLENGE_LIMIT_PERFECT + comp,
                CHALLENGE_LIMIT_GOOD + comp,
                CHALLENGE_LIMIT_BAD + comp,
            )
        } else {
            (LIMIT_PERFECT, LIMIT_GOOD, LIMIT_BAD)
        };
        let world_unit = 0.2 * inv_aspect_ratio.max(1e-4);
        Self {
            perfect,
            good,
            bad,
            drag: LIMIT_DRAG,
            flick: LIMIT_FLICK_RATIO * perfect,
            world_unit,
            click_half_x: CLICK_HALF_WIDTH_WU * world_unit,
            wide_half_x: WIDE_HALF_WIDTH_WU * world_unit,
            frame_dt,
            challenge,
        }
    }

    #[inline]
    pub fn from_config(config: &Config) -> Self {
        Self::new(config.challenge_judge, 9.0 / 16.0, 1.0 / 60.0)
    }

    #[inline]
    pub fn from_resource(res: &Resource) -> Self {
        Self::new(res.config.challenge_judge, res.inv_aspect_ratio, res.avg_frame_dt())
    }

    /// Effective Bad window for Tap/Hold click matching after off-center x
    /// reduction: `B - 0.04 * max(dx_wu - 0.9, 0)`.
    /// - In Normal mode (`B = 0.22, G = 0.18`), at the `±1.9 wu` edge this
    ///   reduces `B` to `0.18 = G` (zero Bad margin).
    /// - In Challenge mode (`B = 0.14 + 0.5t̄, G = 0.09 + 0.5t̄`), at `±1.9 wu`
    ///   this reduces `B` to `0.10 + 0.5t̄ > G` (Bad margin never shrinks to 0).
    #[inline]
    pub fn effective_bad(&self, dx_chart: f32) -> f32 {
        let dx_wu = dx_chart / self.world_unit.max(1e-6);
        (self.bad - BAD_REDUCE_RATE * (dx_wu - BAD_REDUCE_START_WU).max(0.0)).max(self.good)
    }

    /// Weighted Manhattan distance `(|dx| + |dy| / 2.2)` in world units.
    #[inline]
    pub fn weighted_manhattan(&self, dx_chart: f32, dy_chart: f32) -> f32 {
        (dx_chart.abs() + dy_chart.abs() * MANHATTAN_Y_WEIGHT) / self.world_unit.max(1e-6)
    }

    /// Hold lift-protection grace duration (3 frames: `S = 2` layers + current frame).
    #[inline]
    pub fn hold_lift_grace(&self) -> f32 {
        self.frame_dt * 3.0
    }
}

pub fn play_sfx(sfx: &mut Sfx, config: &Config) {
    if config.volume_sfx <= 1e-2 {
        return;
    }
    let _ = sfx.play(PlaySfxParams {
        amplifier: config.volume_sfx,
    });
}

#[cfg(all(not(target_os = "windows"), not(target_os = "ios")))]
fn get_uptime() -> f64 {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    let ret = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut time) };
    assert!(ret == 0);
    time.tv_sec as f64 + time.tv_nsec as f64 * 1e-9
}

#[cfg(target_os = "ios")]
fn get_uptime() -> f64 {
    use crate::objc::*;
    unsafe {
        let process_info: ObjcId = msg_send![class!(NSProcessInfo), processInfo];
        msg_send![process_info, systemUptime]
    }
}

pub struct FlickTracker {
    threshold: f32,
    last_point: Point,
    last_delta: Option<Vector>,
    last_time: f32,
    flicked: bool,
    stopped: bool,
}

impl FlickTracker {
    pub fn new(_dpi: u32, time: f32, point: Point) -> Self {
        // TODO maybe a better approach?
        let dpi = 275;
        Self {
            threshold: FLICK_SPEED_THRESHOLD * dpi as f32 / 386.,
            last_point: point,
            last_delta: None,
            last_time: time,
            flicked: false,
            stopped: true,
        }
    }

    pub fn push(&mut self, time: f32, position: Point) {
        let delta = position - self.last_point;
        self.last_point = position;
        if let Some(last_delta) = &self.last_delta {
            let dt = time - self.last_time;
            let speed = delta.dot(last_delta) / dt;
            if speed < self.threshold {
                self.stopped = true;
            }
            if self.stopped && !self.flicked {
                self.flicked = delta.magnitude() / dt >= self.threshold * 2.;
            }
            // if speed < self.threshold || self.stopped {
            // self.stopped = delta.magnitude() / dt < self.threshold * 5.;
            // self.flicked = self.threshold <= speed;
            // if self.flicked {
            // warn!("new flick!");
            // }
            // }
        }
        self.last_delta = Some(delta.normalize());
        self.last_time = time;
    }
}

#[derive(Serialize, Deserialize, Debug, PartialEq, Clone, Copy)]
pub enum JudgeStatus {
    NotJudged,
    PreJudge,
    Judged,
    Hold(bool, f32, f32, bool, f32), // perfect, at, diff, pre-judge, up-time
}

impl From<JudgeStatus> for u32 {
    fn from(status: JudgeStatus) -> u32 {
        match status {
            JudgeStatus::NotJudged => 0,
            JudgeStatus::PreJudge => 1,
            JudgeStatus::Judged => 2,
            JudgeStatus::Hold(..) => 3,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Copy, Clone, Serialize)]
pub enum Judgement {
    Perfect,
    Good,
    Bad,
    Miss,
}

#[cfg(not(feature = "closed"))]
#[derive(Default)]
pub(crate) struct JudgeInner {
    diffs: Vec<f32>,

    combo: u32,
    max_combo: u32,
    counts: [u32; 4],
    num_of_notes: u32,
}

#[cfg(not(feature = "closed"))]
impl JudgeInner {
    pub fn new(num_of_notes: u32) -> Self {
        Self {
            diffs: Vec::new(),

            combo: 0,
            max_combo: 0,
            counts: [0; 4],
            num_of_notes,
        }
    }

    pub fn commit(&mut self, what: Judgement, diff: f32) {
        use Judgement::*;
        if matches!(what, Judgement::Good) {
            self.diffs.push(diff);
        }
        self.counts[what as usize] += 1;
        match what {
            Perfect | Good => {
                self.combo += 1;
                if self.combo > self.max_combo {
                    self.max_combo = self.combo;
                }
            }
            _ => {
                self.combo = 0;
            }
        }
    }

    pub fn reset(&mut self) {
        self.combo = 0;
        self.max_combo = 0;
        self.counts = [0; 4];
        self.diffs.clear();
    }

    pub fn accuracy(&self) -> f64 {
        (self.counts[0] as f64 + self.counts[1] as f64 * 0.65) / self.num_of_notes as f64
    }

    pub fn real_time_accuracy(&self) -> f64 {
        let cnt = self.counts.iter().sum::<u32>();
        if cnt == 0 {
            return 1.;
        }
        (self.counts[0] as f64 + self.counts[1] as f64 * 0.65) / cnt as f64
    }

    pub fn score(&self) -> u32 {
        const TOTAL: u32 = 1000000;
        if self.counts[0] == self.num_of_notes {
            TOTAL
        } else {
            let score = (0.9 * self.accuracy() + self.max_combo as f64 / self.num_of_notes as f64 * 0.1) * TOTAL as f64;
            score.round() as u32
        }
    }

    pub fn result(&self) -> PlayResult {
        let early = self.diffs.iter().filter(|it| **it < 0.).count() as u32;
        PlayResult {
            score: self.score(),
            accuracy: self.accuracy(),
            max_combo: self.max_combo,
            num_of_notes: self.num_of_notes,
            counts: self.counts,
            early,
            late: self.diffs.len() as u32 - early,
            std: 0.,
        }
    }

    pub fn combo(&self) -> u32 {
        self.combo
    }

    pub fn counts(&self) -> [u32; 4] {
        self.counts
    }
}

#[cfg(feature = "closed")]
mod inner;
#[cfg(feature = "closed")]
use inner::*;

#[repr(C)]
pub struct Judge {
    // notes of each line in order
    // LinkedList::drain_filter is unstable...
    pub notes: Vec<(Vec<u32>, usize)>,
    pub trackers: HashMap<u64, FlickTracker>,
    pub last_time: f32,
    blocked_fingers: HashSet<u64>,
    blocked_touches: Vec<(u64, Vec2)>,
    /// Drag notes that have already consumed one TouchDown (yellow-note protection).
    /// Separate from `JudgeStatus::PreJudge` (`isJudgedForDrag`) so each Drag can
    /// trigger yellow-note protection at most once without blocking Drag scoring.
    click_consumed_drags: HashSet<(usize, u32)>,

    key_down_count: u32,

    pub(crate) inner: JudgeInner,
    pub judgements: RefCell<Vec<(f32, u32, u32, Result<Judgement, bool>)>>,

    // ── AI-Player: runs the physical skeletal model to generate fake
    //    touches that flow through the *real* judgement pipeline, so closing
    //    the official `autoplay` flag still leaves an AI that "plays" the
    //    chart with human-like timing.
    ai_hand_system: crate::hand_model::ErgonomicHandSystem,
    /// Per-line set of real note ids (into `chart.lines[i].notes`) that the
    /// AI has already emitted a touch for. Prevents re-triggering.
    ai_triggered: Vec<std::collections::HashSet<u32>>,
}

thread_local! {
    static SUBSCRIBER_ID: RefCell<Lazy<usize>> = RefCell::new(Lazy::new(register_input_subscriber));
    static TOUCHES: RefCell<(Vec<Touch>, i32, u32)> = RefCell::default();
}

impl Judge {
    // Input queues belong to a macroquad context, but this thread-local survives it.
    pub(crate) fn reset_input_subscriber() {
        SUBSCRIBER_ID.with(|id| *id.borrow_mut() = Lazy::new(register_input_subscriber));
    }

    pub fn new(chart: &Chart) -> Self {
        let notes = chart
            .lines
            .iter()
            .map(|line| {
                let mut idx: Vec<u32> = (0..(line.notes.len() as u32)).filter(|it| !line.notes[*it as usize].fake).collect();
                idx.sort_by_key(|id| line.notes[*id as usize].time.not_nan());
                (idx, 0)
            })
            .collect();
        Self {
            notes,
            trackers: HashMap::new(),
            blocked_fingers: HashSet::new(),
            blocked_touches: Vec::new(),
            click_consumed_drags: HashSet::new(),
            last_time: 0.,

            key_down_count: 0,

            inner: JudgeInner::new(chart.lines.iter().map(|it| it.notes.iter().filter(|it| !it.fake).count() as u32).sum()),
            judgements: RefCell::new(Vec::new()),

            ai_hand_system: crate::hand_model::ErgonomicHandSystem::new(),
            ai_triggered: chart.lines.iter().map(|_| std::collections::HashSet::new()).collect(),
        }
    }

    pub fn reset(&mut self) {
        self.notes.iter_mut().for_each(|it| it.1 = 0);
        self.trackers.clear();
        self.clear_block_touches();
        self.click_consumed_drags.clear();
        self.inner.reset();
        self.judgements.borrow_mut().clear();
        // Reset the AI player: drop memory of triggered notes and build a
        // fresh hand system so the next run starts from a neutral posture.
        self.ai_triggered.iter_mut().for_each(|s| s.clear());
        self.ai_hand_system = crate::hand_model::ErgonomicHandSystem::new();
    }

    pub fn commit(&mut self, t: f32, what: Judgement, line_id: u32, note_id: u32, diff: f32) {
        self.judgements.borrow_mut().push((t, line_id, note_id, Ok(what)));
        self.inner.commit(what, diff);
    }

    // AI player: hands assigned by the hand worker are played back as fake
    // touches at the physically predicted time, so they flow through the normal
    // judgement loop. Unreachable notes are left to the miss detection.
    fn inject_ai_touches(
        &mut self,
        t: f32,
        _spd: f32,
        chart: &Chart,
        res: &Resource,
        touches: &mut Vec<Touch>,
    ) {
        use crate::core::note::Hand;
        use crate::core::NoteKind;
        use crate::hand_model::Vector2 as HMVec;

        // Advance the skeletal simulation by one frame.
        let dt_frame = (t - self.last_time).max(0.0);
        self.ai_hand_system.step(dt_frame);

        const ANTICIPATION: f32 = 0.05; // up to 50 ms "early" tap
        let limits = JudgeLimits::from_resource(res);
        let window_lo = t - limits.bad;
        let window_hi = t + limits.bad + ANTICIPATION;

        let mut active_holds = 0u32;

        for (line_idx, (idx, _st)) in self.notes.iter().enumerate() {
            let Some(line) = chart.lines.get(line_idx) else { continue };
            let line_tr = line.now_transform(res, &chart.lines);

            for &note_id in idx.iter() {
                if !self.ai_triggered[line_idx].insert(note_id) {
                    // Was already triggered on a previous frame; check if it
                    // is still an active hold so we can sustain it.
                    let note = &line.notes[note_id as usize];
                    if matches!(note.kind, NoteKind::Hold { .. })
                        && matches!(note.judge, JudgeStatus::Hold(..))
                    {
                        active_holds += 1;
                    }
                    continue;
                }

                let note = &line.notes[note_id as usize];

                if note.fake {
                    continue;
                }
                if !matches!(note.judge, JudgeStatus::NotJudged | JudgeStatus::PreJudge) {
                    continue;
                }
                if note.time < window_lo || note.time > window_hi {
                    // Outside the window – remove from the triggered set so
                    // we can retry on a later frame (e.g. after a seek).
                    self.ai_triggered[line_idx].remove(&note_id);
                    continue;
                }

                // Physical prediction via the skeletal model. Use the full
                // local (x, y) so rotated / inclined judge lines still map
                // to the right world position.
                let local_x = note.object.translation.0.now();
                let local_y = note.object.translation.1.now();
                let local_pt = Point::new(local_x, local_y);
                let world_pt = line_tr.transform_point(&local_pt);
                let world_pos = HMVec::new(world_pt.x, world_pt.y);
                let hand: Hand = note.hand;
                let prediction = self.ai_hand_system.predict_outcome_for_note(
                    world_pos,
                    &note.kind,
                    note.time,
                    t,
                    hand,
                );

                if !prediction.feasible {
                    // Don't fire – let the miss-detection path below
                    // mark this note as Miss. That's how the AI gets
                    // realistic "I can't reach that" failures.
                    continue;
                }

                // The raw Fitts-derived dt is often > LIMIT_BAD (e.g. 0.25s
                // for a far-away note), which would push the touch past
                // the judge window and cause a Miss. Scale it down so the
                // AI's tap always lands inside LIMIT_GOOD: small dt →
                // Perfect, medium dt → Good, and the residual position
                // error can still push it to Bad on rotated / fast lines.
                //
                // `k < 1` keeps the AI from being mechanically perfect:
                // 0.4 means "the AI fires at 40% of the movement time it
                // actually needs", so the judgement pipeline sees real
                // early / on-time / late variation.
                const DT_SCALE: f32 = 0.4;
                let capped_dt = (prediction.dt * DT_SCALE).min(limits.good * 0.95);
                // Signed jitter so the AI isn't always early: map the
                // confidence (1 = sure, 0 = unsure) to a small offset in
                // [-0.02, +0.02] s.
                let jitter = (0.5 - prediction.confidence) * 0.04;
                let trigger_time = t + capped_dt + jitter;

                // Screen-space touch position, matching touch_transform's
                // inverse so the judge's inv_line_tr brings us back onto
                // the note.
                let vp = get_viewport();
                let aspect = vp.2 as f32 / vp.3 as f32;
                let sx = (world_pt.x + 1.0) * 0.5 * vp.2 as f32 + vp.0 as f32;
                let sy = screen_height()
                    - ((world_pt.y * aspect + 1.0) * 0.5 * vp.3 as f32 + vp.1 as f32);

                // Stable per-note touch id: 0x4149_ ("AI") | line | note_id.
                let ai_touch_id: u64 =
                    0x4149_0000_0000_0000 | ((line_idx as u64) << 24) | (note_id as u64);

                // Ids are unique per note, so this almost always appends; the
                // lookup only guards against a colliding real touch.
                let touch = Touch {
                    id: ai_touch_id,
                    phase: TouchPhase::Started,
                    position: vec2(sx, sy),
                    time: (trigger_time as f64).into(),
                };
                match touches.iter_mut().find(|it| it.id == ai_touch_id) {
                    Some(it) => *it = touch,
                    None => touches.push(touch),
                }

                if matches!(note.kind, NoteKind::Hold { .. }) {
                    active_holds += 1;
                }
            }
        }

        // While the AI is sustaining holds, pretend at least one keyboard
        // key is down so the existing hold-maintenance path in update()
        // keeps those notes alive without us having to emit continuous
        // Moved touches.
        self.key_down_count = self.key_down_count.max(active_holds);
    }

    #[inline]
    pub fn accuracy(&self) -> f64 {
        self.inner.accuracy()
    }

    #[inline]
    pub fn real_time_accuracy(&self) -> f64 {
        self.inner.real_time_accuracy()
    }

    #[inline]
    pub fn score(&self) -> u32 {
        self.inner.score()
    }

    pub(crate) fn on_new_frame() {
        let mut handler = Handler(Vec::new(), 0, 0);
        SUBSCRIBER_ID.with(|id| repeat_all_miniquad_input(&mut handler, **id.borrow()));
        handler.finalize();
        TOUCHES.with(|it| {
            *it.borrow_mut() = (handler.0, handler.1, handler.2);
        });
    }

    fn touch_transform(flip_x: bool) -> impl Fn(&mut Touch) {
        let vp = get_viewport();
        move |touch| {
            let p = touch.position;
            touch.position = vec2(
                (p.x - vp.0 as f32) / vp.2 as f32 * 2. - 1.,
                ((p.y - (screen_height() - (vp.1 + vp.3) as f32)) / vp.3 as f32 * 2. - 1.) / (vp.2 as f32 / vp.3 as f32),
            );
            if flip_x {
                touch.position.x *= -1.;
            }
        }
    }

    pub fn get_touches() -> Vec<Touch> {
        TOUCHES.with(|it| {
            let guard = it.borrow();
            let tr = Self::touch_transform(false);
            guard
                .0
                .iter()
                .cloned()
                .map(|mut it| {
                    tr(&mut it);
                    it
                })
                .collect()
        })
    }

    pub(crate) fn clear_block_touches(&mut self) {
        self.blocked_fingers.clear();
        self.blocked_touches.clear();
        self.trackers.clear();
    }

    pub(crate) fn blocked_touches(&self) -> &[(u64, Vec2)] {
        &self.blocked_touches
    }

    pub(crate) fn observe_paused_input(&mut self) {
        self.blocked_touches.clear();
        self.trackers.clear();
        let mut contacts = touches();
        if is_mouse_button_down(MouseButton::Left) {
            contacts.push(Touch {
                id: button_to_id(MouseButton::Left),
                phase: TouchPhase::Stationary,
                position: mouse_position().into(),
                time: f64::NEG_INFINITY,
            });
        }
        self.blocked_fingers.retain(|id| contacts.iter().any(|touch| {
            touch.id == *id && !matches!(touch.phase, TouchPhase::Ended | TouchPhase::Cancelled)
        }));
        TOUCHES.with(|events| {
            for event in &events.borrow().0 {
                if matches!(event.phase, TouchPhase::Started | TouchPhase::Ended | TouchPhase::Cancelled) {
                    self.blocked_fingers.remove(&event.id);
                }
            }
        });
    }

    pub fn update(&mut self, res: &mut Resource, chart: &mut Chart, bad_notes: &mut Vec<BadNote>, skip_sfx: bool) {
        self.update_gameplay(res, chart, bad_notes, skip_sfx, false);
    }

    pub(crate) fn update_gameplay(&mut self, res: &mut Resource, chart: &mut Chart, bad_notes: &mut Vec<BadNote>, skip_sfx: bool, block_interaction: bool) {
        // When `hand_split` is ON: the AI assigns hands, then
        // auto_play_update marks every note as Perfect.  The AI
        // hand assignment is used for the visual display but the
        // judgement pipeline is bypassed.
        //
        // When `hand_split` is OFF and `autoplay` is ON: legacy
        // flawless demo mode.
        if res.config.autoplay() {
            self.clear_block_touches();
            self.auto_play_update(res, chart, skip_sfx);
            return;
        }
        let spd = res.config.speed;
        let limits = JudgeLimits::from_resource(res);

        #[cfg(not(target_os = "windows"))]
        let uptime = get_uptime();

        let t = res.time;
        // A frame has at most a handful of active touches (one per finger plus
        // the synthetic mouse button), so a `Vec` with a linear id lookup beats
        // hashing into a `HashMap` — and it reuses the allocation `touches()`
        // already made instead of building a second one. It also gives the
        // judgement loop a stable order, which `HashMap` cannot: each instance
        // gets a fresh random seed, so its iteration order changed every frame.
        let dpi = if res.camera.render_target.is_some() { 1. } else { unsafe { get_internal_gl() }.quad_context.dpi_scale() };
        let viewport = get_viewport();
        let height = res.camera.render_target.map_or_else(screen_height, |target| target.texture.height());
        let transform = |touch: &mut Touch| {
            let p = touch.position;
            let top = height - (viewport.1 + viewport.3) as f32;
            touch.position = vec2(
                (p.x - viewport.0 as f32) / viewport.2 as f32 * 2. - 1.,
                ((p.y - top) / viewport.3 as f32 * 2. - 1.) / (viewport.2 as f32 / viewport.3 as f32),
            );
            if res.config.flip_x() { touch.position.x *= -1.; }
        };
        let mut touches: Vec<Touch> = {
            let mut touches = touches();
            for touch in &mut touches {
                touch.position /= dpi;
            }
            let btn = MouseButton::Left;
            let id = button_to_id(btn);
            if is_mouse_button_pressed(btn) {
                let p = mouse_position();
                touches.push(Touch {
                    id,
                    phase: TouchPhase::Started,
                    position: vec2(p.0, p.1),
                    time: f64::NEG_INFINITY,
                });
            } else if is_mouse_button_down(btn) {
                let p = mouse_position();
                touches.push(Touch {
                    id,
                    phase: TouchPhase::Moved,
                    position: vec2(p.0, p.1),
                    time: f64::NEG_INFINITY,
                });
            } else if is_mouse_button_released(btn) {
                let p = mouse_position();
                touches.push(Touch {
                    id,
                    phase: TouchPhase::Ended,
                    position: vec2(p.0, p.1),
                    time: f64::NEG_INFINITY,
                });
            }
            for it in &mut touches {
                transform(it);
            }
            touches.retain(|touch| !matches!(touch.phase, TouchPhase::Ended | TouchPhase::Cancelled));
            touches
        };
        let (events, keys_down) = TOUCHES.with(|it| {
            let guard = it.borrow();
            (guard.0.clone(), guard.2)
        });
        self.blocked_touches.clear();
        let has_blocks = block_interaction && !chart.block_areas.is_empty();
        if !block_interaction {
            self.blocked_fingers.clear();
        }
        self.key_down_count = self.key_down_count.saturating_add_signed(TOUCHES.with(|it| it.borrow().1));
        {
            let delta = (t / spd - self.last_time) as f64 / (events.len() + 1) as f64;
            let mut t = self.last_time as f64;
            for mut event in events {
                t += delta;
                let t = t as f32;
                let tracker_position = Point::new(
                    event.position.x / screen_width() * 2. - 1.,
                    event.position.y / screen_height() * 2. - 1.,
                );
                match event.phase {
                    TouchPhase::Started => {
                        self.trackers.insert(event.id, FlickTracker::new(res.dpi, t, tracker_position));
                    }
                    TouchPhase::Moved | TouchPhase::Stationary => {
                        if let Some(tracker) = self.trackers.get_mut(&event.id) {
                            tracker.push(t, tracker_position);
                        }
                    }
                    TouchPhase::Ended | TouchPhase::Cancelled => {
                        self.trackers.remove(&event.id);
                    }
                }
                // Handler's held mouse sample already uses logical pixels.
                // Native touch and mouse button events carry physical pixels.
                if event.id != button_to_id(MouseButton::Left) || event.phase != TouchPhase::Moved {
                    event.position /= dpi;
                }
                transform(&mut event);
                block_input::merge_event(&mut touches, &mut self.blocked_fingers, event);
            }
        }
        if has_blocks {
            let needs_geometry = touches.iter().any(|touch| !self.blocked_fingers.contains(&touch.id));
            let geometry = if needs_geometry { chart.block_touch_geometry(t as f64, res.aspect_ratio) } else { Vec::new() };
            block_input::filter_blocked(
                &mut touches,
                &mut self.blocked_fingers,
                |p| {
                    let x = if res.config.flip_x() { -p.x } else { p.x };
                    crate::core::touch_blocked_by_geometry(&geometry, Vector::new(x, -p.y))
                },
                |touch| {
                    self.trackers.remove(&touch.id);
                    let x = if res.config.flip_x() { -touch.position.x } else { touch.position.x };
                    let uv = vec2((x + 1.) * 0.5, (1. - touch.position.y * res.aspect_ratio) * 0.5);
                    self.blocked_touches.push((touch.id, uv));
                },
            );
            self.blocked_touches.sort_by_key(|(id, _)| *id);
        }
        // ── AI-Player hook ──────────────────────────────────────────────
        // When `hand_split` is ON the skeletal AI plays the chart, period
        // – it doesn't matter whether `autoplay` is ON or OFF. The AI
        // injects one Started touch per reachable upcoming note into the
        // live touches map; those touches then flow through the normal
        // judgement loop below, so the AI is graded with the same rules
        // as a human player.
        //
        // When `hand_split` is OFF the AI is *always* disabled – the user
        // explicitly opted out of the hand-assignment model, so there is
        // no per-note `hand` decision to play back.
        if res.config.hand_split {
            self.inject_ai_touches(t, spd, chart, res, &mut touches);
        }
        // Normalise `time` in place rather than rebuilding the Vec.
        for it in &mut touches {
            let time = it.time;
            it.time = if time.is_infinite() {
                f64::NEG_INFINITY
            } else {
                #[cfg(target_os = "windows")]
                {
                    time
                }
                #[cfg(not(target_os = "windows"))]
                {
                    t as f64 - (uptime - time) * spd as f64
                }
            };
        }
        // pos[line][touch]
        let mut pos = Vec::<Vec<Option<Point>>>::with_capacity(chart.lines.len());
        for id in 0..pos.capacity() {
            chart.lines[id].object.set_time(t);
            let inv = chart.lines[id].now_transform(res, &chart.lines).try_inverse().unwrap();
            pos.push(
                touches
                    .iter()
                    .map(|touch| {
                        let p = touch.position;
                        let p = inv.transform_point(&Point::new(p.x, -p.y));
                        fn ok(f: f32) -> bool {
                            matches!(f.classify(), FpCategory::Zero | FpCategory::Subnormal | FpCategory::Normal)
                        }
                        if ok(p.x) && ok(p.y) {
                            Some(p)
                        } else {
                            None
                        }
                    })
                    .collect(),
            );
        }
        let time_of = |touch: &Touch| {
            if touch.time.is_infinite() {
                t
            } else {
                touch.time as f32
            }
        };
        let mut judgements = Vec::new();
        // clicks & flicks
        for (id, touch) in touches.iter().enumerate() {
            let click = touch.phase == TouchPhase::Started;
            let flick =
                matches!(touch.phase, TouchPhase::Moved | TouchPhase::Stationary) && self.trackers.get_mut(&touch.id).map_or(false, |it| it.flicked);
            if !(click || flick) {
                continue;
            }
            let t = time_of(touch);
            // Best candidate: (line_id, note_id, abs_dt, signed_rel_time, is_tap_hold, manhattan)
            let mut best: Option<(usize, u32, f32, f32, bool, f32)> = None;
            let half_x_limit = if click { limits.click_half_x } else { limits.wide_half_x };
            let max_scan_dt = if click {
                limits.bad.max(limits.drag).max(limits.flick)
            } else {
                limits.flick
            };
            for (line_id, ((line, pos), (idx, st))) in chart.lines.iter_mut().zip(pos.iter()).zip(self.notes.iter_mut()).enumerate() {
                let Some(pos) = pos[id] else { continue; };
                for id in &idx[*st..] {
                    let note = &mut line.notes[*id as usize];
                    if !matches!(note.judge, JudgeStatus::NotJudged | JudgeStatus::PreJudge) {
                        continue;
                    }
                    if click {
                        if matches!(note.kind, NoteKind::Drag) && self.click_consumed_drags.contains(&(line_id, *id)) {
                            continue;
                        }
                    } else {
                        // Flick matching (`CheckFlick`) only considers unhit Flick notes.
                        if !matches!(note.kind, NoteKind::Flick) || !matches!(note.judge, JudgeStatus::NotJudged) {
                            continue;
                        }
                    }
                    // signed relative time: negative = Early (before note.time), positive = Late.
                    let rel = (t - note.time) / spd;
                    if -rel > max_scan_dt {
                        break;
                    }
                    let x = &mut note.object.translation.0;
                    x.set_time(t);
                    let dx = (x.now() - pos.x).abs();
                    if dx >= half_x_limit {
                        continue;
                    }
                    let abs_dt = rel.abs();
                    let in_time = match note.kind {
                        NoteKind::Click | NoteKind::Hold { .. } => {
                            if rel < 0.0 {
                                abs_dt < limits.effective_bad(dx)
                            } else {
                                // Late Good + 1-frame Late Bad / delayed Miss window.
                                abs_dt < limits.good + limits.frame_dt
                            }
                        }
                        NoteKind::Drag => abs_dt <= limits.drag,
                        NoteKind::Flick => abs_dt < limits.flick,
                    };
                    if !in_time {
                        continue;
                    }
                    let is_tap_hold = matches!(note.kind, NoteKind::Click | NoteKind::Hold { .. });
                    let manhattan = limits.weighted_manhattan(dx, pos.y);
                    let replaces = match best {
                        None => true,
                        Some((_, _, b_dt, _, b_tap_hold, b_man)) => {
                            if (abs_dt - b_dt).abs() <= TIE_TIME_WINDOW {
                                if is_tap_hold != b_tap_hold {
                                    is_tap_hold
                                } else {
                                    manhattan < b_man
                                }
                            } else {
                                abs_dt < b_dt
                            }
                        }
                    };
                    if replaces {
                        best = Some((line_id, *id, abs_dt, rel, is_tap_hold, manhattan));
                    }
                }
            }
            if let Some((line_id, id, dt, rel, _, _)) = best {
                let line = &mut chart.lines[line_id];
                if matches!(line.notes[id as usize].kind, NoteKind::Drag) {
                    // Yellow-note protection: consumes this TouchDown and marks the
                    // Drag so it can protect at most once without blocking Drag scoring.
                    self.click_consumed_drags.insert((line_id, id));
                    debug!("reject by drag");
                    continue;
                }
                if click {
                    let note = &mut line.notes[id as usize];
                    if matches!(note.kind, NoteKind::Flick) {
                        // Red-note protection: consumes TouchDown without marking Flick,
                        // so the same Flick can protect multiple times.
                        continue;
                    }
                    match note.kind {
                        NoteKind::Click => {
                            if dt < limits.good {
                                note.judge = JudgeStatus::Judged;
                                judgements.push((if dt < limits.perfect { Judgement::Perfect } else { Judgement::Good }, line_id, id, Some(t)));
                            } else if matches!(note.judge, JudgeStatus::NotJudged) {
                                note.judge = JudgeStatus::PreJudge;
                                judgements.push((Judgement::Bad, line_id, id, None));
                            }
                        }
                        NoteKind::Hold { .. } => {
                            if rel > 0.0 && dt >= limits.good {
                                // Late Good + 1-frame window triggers delayed Miss on Hold.
                                note.judge = JudgeStatus::Judged;
                                judgements.push((Judgement::Miss, line_id, id, None));
                            } else {
                                // Early Bad through Late Good: Hold never scores Bad (Early Bad -> Good).
                                let perfect = dt < limits.perfect;
                                play_sfx(&mut res.sfx_click, &res.config);
                                self.judgements.borrow_mut().push((t, line_id as _, id, Err(perfect)));
                                note.judge = JudgeStatus::Hold(perfect, t, t, false, f32::INFINITY);
                            }
                        }
                        _ => unreachable!(),
                    }
                } else {
                    // flick
                    line.notes[id as usize].judge = JudgeStatus::PreJudge;
                    if let Some(tracker) = self.trackers.get_mut(&touch.id) {
                        tracker.flicked = false;
                    }
                }
            }
        }
        for _ in 0..keys_down {
            // find the earliest not judged click / hold note
            if let Some((line_id, id)) = chart
                .lines
                .iter()
                .zip(self.notes.iter())
                .enumerate()
                .filter_map(|(line_id, (line, (idx, st)))| {
                    idx[*st..]
                        .iter()
                        .cloned()
                        .find(|id| {
                            let note = &line.notes[*id as usize];
                            matches!(note.judge, JudgeStatus::NotJudged) && matches!(note.kind, NoteKind::Click | NoteKind::Hold { .. })
                        })
                        .map(|id| (line_id, id))
                })
                .min_by_key(|(line_id, id)| chart.lines[*line_id].notes[*id as usize].time.not_nan())
            {
                let note = &mut chart.lines[line_id].notes[id as usize];
                let dt = (t - note.time).abs() / spd;
                if dt <= if matches!(note.kind, NoteKind::Click) { limits.bad } else { limits.good } {
                    match note.kind {
                        NoteKind::Click => {
                            note.judge = JudgeStatus::Judged;
                            judgements.push((
                                if dt <= limits.perfect {
                                    Judgement::Perfect
                                } else if dt <= limits.good {
                                    Judgement::Good
                                } else {
                                    Judgement::Bad
                                },
                                line_id,
                                id,
                                None,
                            ));
                        }
                        NoteKind::Hold { .. } => {
                            play_sfx(&mut res.sfx_click, &res.config);
                            self.judgements.borrow_mut().push((t, line_id as _, id, Err(dt <= limits.perfect)));
                            note.judge = JudgeStatus::Hold(dt <= limits.perfect, t, (t - note.time) / spd, false, f32::INFINITY);
                        }
                        _ => unreachable!(),
                    };
                }
            } else {
                break;
            }
        }
        for (line_id, ((line, pos), (idx, st))) in chart.lines.iter_mut().zip(pos.iter()).zip(self.notes.iter()).enumerate() {
            line.object.set_time(t);
            for id in &idx[*st..] {
                let note = &mut line.notes[*id as usize];
                if let NoteKind::Hold { end_time, .. } = &note.kind {
                    if let JudgeStatus::Hold(.., ref mut pre_judge, ref mut up_time) = note.judge {
                        if (*end_time - t) / spd <= limits.bad {
                            *pre_judge = true;
                            continue;
                        }
                        let x = &mut note.object.translation.0;
                        x.set_time(t);
                        let x = x.now();
                        if self.key_down_count == 0 && !pos.iter().any(|it| it.map_or(false, |it| (it.x - x).abs() < limits.click_half_x)) {
                            if t > *up_time + limits.hold_lift_grace() {
                                note.judge = JudgeStatus::Judged;
                                judgements.push((Judgement::Miss, line_id, *id, None));
                            } else if up_time.is_infinite() {
                                *up_time = t;
                            }
                        } else {
                            *up_time = f32::INFINITY;
                        }
                        continue;
                    }
                }
                if !matches!(note.judge, JudgeStatus::NotJudged) {
                    continue;
                }
                // process miss
                let dt = (t - note.time) / spd;
                let miss_limit = match note.kind {
                    NoteKind::Drag => limits.drag,
                    NoteKind::Flick => limits.flick,
                    NoteKind::Click | NoteKind::Hold { .. } => limits.good + limits.frame_dt,
                };
                if dt > miss_limit {
                    note.judge = JudgeStatus::Judged;
                    judgements.push((Judgement::Miss, line_id, *id, None));
                    continue;
                }
                if -dt > limits.bad.max(limits.drag).max(limits.flick) {
                    break;
                }
                if !matches!(note.kind, NoteKind::Drag) && (self.key_down_count == 0 || !matches!(note.kind, NoteKind::Flick)) {
                    continue;
                }
                let dt = dt.abs();
                let note_window = if matches!(note.kind, NoteKind::Drag) { limits.drag } else { limits.flick };
                if dt > note_window {
                    continue;
                }
                let x = &mut note.object.translation.0;
                x.set_time(t);
                let x = x.now();
                if self.key_down_count != 0
                    || pos.iter().any(|it| {
                    it.map_or(false, |it| {
                        let dx = (it.x - x).abs();
                        dx < limits.wide_half_x
                    })
                })
                {
                    note.judge = JudgeStatus::PreJudge;
                }
            }
        }
        // process pre-judge
        for (line_id, (line, (idx, st))) in chart.lines.iter_mut().zip(self.notes.iter()).enumerate() {
            line.object.set_time(t);
            for id in &idx[*st..] {
                let note = &mut line.notes[*id as usize];
                if let JudgeStatus::Hold(perfect, .., diff, true, _) = note.judge {
                    if let NoteKind::Hold { end_time, .. } = &note.kind {
                        if *end_time <= t {
                            note.judge = JudgeStatus::Judged;
                            judgements.push((if perfect { Judgement::Perfect } else { Judgement::Good }, line_id, *id, Some(diff)));
                            continue;
                        }
                    }
                }
                // TODO adjust
                let ghost_t = t + limits.good;
                if matches!(note.kind, NoteKind::Click) {
                    if ghost_t < note.time {
                        break;
                    }
                } else if t < note.time {
                    continue;
                }
                if matches!(note.judge, JudgeStatus::PreJudge) {
                    let diff = if let JudgeStatus::Hold(.., diff, _, _) = note.judge {
                        Some(diff)
                    } else {
                        None
                    };
                    note.judge = JudgeStatus::Judged;
                    if !matches!(note.kind, NoteKind::Click) {
                        judgements.push((Judgement::Perfect, line_id, *id, diff));
                    }
                }
            }
        }
        for (judgement, line_id, id, diff) in judgements {
            let line = &mut chart.lines[line_id];
            let note = &mut line.notes[id as usize];
            line.object.set_time(t);
            note.object.set_time(t);
            let line = &chart.lines[line_id];
            let note = &line.notes[id as usize];
            let line_tr = line.now_transform(res, &chart.lines);
            self.commit(
                t,
                judgement,
                line_id as _,
                id,
                if matches!(judgement, Judgement::Miss) {
                    0.25
                } else if matches!(note.kind, NoteKind::Drag | NoteKind::Flick) {
                    0.
                } else {
                    (diff.unwrap_or(t) - note.time) / spd
                },
            );
            if matches!(note.kind, NoteKind::Hold { .. }) {
                continue;
            }
            if match judgement {
                Judgement::Perfect => {
                    res.with_model(line_tr * note.object.now(res), |res| res.emit_at_origin(note.rotation(line), res.res_pack.info.fx_perfect()));
                    true
                }
                Judgement::Good => {
                    res.with_model(line_tr * note.object.now(res), |res| res.emit_at_origin(note.rotation(line), res.res_pack.info.fx_good()));
                    true
                }
                Judgement::Bad => {
                    if !matches!(note.kind, NoteKind::Hold { .. }) {
                        bad_notes.push(BadNote {
                            time: t,
                            kind: note.kind.clone(),
                            matrix: {
                                let mut mat = line_tr;
                                if !note.above {
                                    mat.append_nonuniform_scaling_mut(&Vector::new(1., -1.));
                                }
                                let incline_sin = line.incline.now_opt().map(|it| it.to_radians().sin()).unwrap_or_default();
                                mat *= note.now_transform(
                                    res,
                                    &mut line.ctrl_obj.borrow_mut(),
                                    (note.height - line.height.now()) / res.aspect_ratio * note.speed,
                                    incline_sin,
                                );
                                mat
                            },
                        });
                    }
                    false
                }
                _ => false,
            } {
                if let Some(sfx) = match note.kind {
                    NoteKind::Click => Some(&mut res.sfx_click),
                    NoteKind::Drag => Some(&mut res.sfx_drag),
                    NoteKind::Flick => Some(&mut res.sfx_flick),
                    _ => None,
                } {
                    play_sfx(sfx, &res.config);
                }
            }
        }
        for (line, (idx, st)) in chart.lines.iter().zip(self.notes.iter_mut()) {
            while idx
                .get(*st)
                .map_or(false, |id| matches!(line.notes[*id as usize].judge, JudgeStatus::Judged))
            {
                *st += 1;
            }
        }
        self.last_time = t / spd;
    }

    fn auto_play_update(&mut self, res: &mut Resource, chart: &mut Chart, skip_sfx: bool) {
        let t = res.time;
        //let spd = res.config.speed;
        let mut judgements = Vec::new();
        for (line_id, (line, (idx, st))) in chart.lines.iter_mut().zip(self.notes.iter_mut()).enumerate() {
            for id in &idx[*st..] {
                let note = &mut line.notes[*id as usize];
                if let JudgeStatus::Hold(..) = note.judge {
                    if let NoteKind::Hold { end_time, .. } = note.kind {
                        if t >= end_time {
                            note.judge = JudgeStatus::Judged;
                            judgements.push((line_id, *id));
                            continue;
                        }
                    }
                }
                if !matches!(note.judge, JudgeStatus::NotJudged) {
                    continue;
                }
                if note.time > t {
                    break;
                }
                note.judge = if matches!(note.kind, NoteKind::Hold { .. }) {
                    play_sfx(&mut res.sfx_click, &res.config);
                    self.judgements.borrow_mut().push((t, line_id as _, *id, Err(true)));
                    //println!("{}\t{}\t{}", t, note.time, t - note.time);
                    JudgeStatus::Hold(true, t, 0., true, f32::INFINITY)
                } else {
                    judgements.push((line_id, *id));
                    JudgeStatus::Judged
                };
            }
            while idx
                .get(*st)
                .map_or(false, |id| matches!(line.notes[*id as usize].judge, JudgeStatus::Judged))
            {
                *st += 1;
            }
        }
        for (line_id, id) in judgements.into_iter() {
            self.commit(t, Judgement::Perfect, line_id as _, id, 0.);
            let (note_transform, note_kind) = {
                let line = &mut chart.lines[line_id];
                let note = &mut line.notes[id as usize];
                let nt = if matches!(note.kind, NoteKind::Hold { .. }) { t } else { note.time };
                line.object.set_time(nt);
                note.object.set_time(nt);
                (note.object.now(res), note.kind.clone())
            };
            let line = &chart.lines[line_id];
            res.with_model(line.now_transform(res, &chart.lines) * note_transform, |res| {
                if !matches!(note_kind, NoteKind::Hold { .. }) {
                    res.emit_at_origin(line.notes[id as usize].rotation(line), res.res_pack.info.fx_perfect())
                }
            });
            if !skip_sfx {
                if let Some(sfx) = match note_kind {
                    NoteKind::Click => Some(&mut res.sfx_click),
                    NoteKind::Drag => Some(&mut res.sfx_drag),
                    NoteKind::Flick => Some(&mut res.sfx_flick),
                    _ => None,
                } {
                    play_sfx(sfx, &res.config);
                }
            }
        }
    }

    #[inline]
    pub fn result(&self) -> PlayResult {
        self.inner.result()
    }

    #[inline]
    pub fn combo(&self) -> u32 {
        self.inner.combo()
    }

    #[inline]
    pub fn counts(&self) -> [u32; 4] {
        self.inner.counts()
    }
}

struct Handler(Vec<Touch>, i32, u32);
impl Handler {
    fn finalize(&mut self) {
        if is_mouse_button_down(MouseButton::Left) {
            self.0.push(Touch {
                id: button_to_id(MouseButton::Left),
                phase: TouchPhase::Moved,
                position: mouse_position().into(),
                time: f64::NEG_INFINITY,
            });
        }
    }
}

fn button_to_id(button: MouseButton) -> u64 {
    u64::MAX
        - match button {
            MouseButton::Left => 0,
            MouseButton::Middle => 1,
            MouseButton::Right => 2,
            MouseButton::Unknown => 3,
        }
}

impl EventHandler for Handler {
    fn update(&mut self, _: &mut miniquad::Context) {}
    fn draw(&mut self, _: &mut miniquad::Context) {}
    fn touch_event(&mut self, _: &mut miniquad::Context, phase: miniquad::TouchPhase, id: u64, x: f32, y: f32, time: f64) {
        self.0.push(Touch {
            id,
            phase: phase.into(),
            position: vec2(x, y),
            time,
        });
    }

    fn mouse_button_down_event(&mut self, _ctx: &mut miniquad::Context, button: MouseButton, x: f32, y: f32) {
        self.0.push(Touch {
            id: button_to_id(button),
            phase: TouchPhase::Started,
            position: vec2(x, y),
            time: f64::NEG_INFINITY,
        });
    }

    fn mouse_button_up_event(&mut self, _ctx: &mut miniquad::Context, button: MouseButton, x: f32, y: f32) {
        self.0.push(Touch {
            id: button_to_id(button),
            phase: TouchPhase::Ended,
            position: vec2(x, y),
            time: f64::NEG_INFINITY,
        });
    }

    fn key_down_event(&mut self, _ctx: &mut miniquad::Context, _keycode: KeyCode, _keymods: miniquad::KeyMods, repeat: bool) {
        if !repeat {
            self.1 += 1;
            self.2 += 1;
        }
    }

    fn key_up_event(&mut self, _ctx: &mut miniquad::Context, _keycode: KeyCode, _keymods: miniquad::KeyMods) {
        self.1 -= 1;
    }
}

#[derive(Default)]
pub struct PlayResult {
    pub score: u32,
    pub accuracy: f64,
    pub max_combo: u32,
    pub num_of_notes: u32,
    pub counts: [u32; 4],
    pub early: u32,
    pub late: u32,
    pub std: f32,
}

pub fn icon_index(score: u32, full_combo: bool) -> usize {
    match (score, full_combo) {
        (x, _) if x < 700000 => 0,
        (x, _) if x < 820000 => 1,
        (x, _) if x < 880000 => 2,
        (x, _) if x < 920000 => 3,
        (x, _) if x < 960000 => 4,
        (1000000, _) => 7,
        (_, false) => 5,
        (_, true) => 6,
    }
}
