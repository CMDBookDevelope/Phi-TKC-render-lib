use super::{MSRenderTarget, Matrix, Point, NOTE_WIDTH_RATIO_BASE};
use crate::{
    config::Config,
    ext::{create_audio_manger, nalgebra_to_glm, SafeTexture},
    fs::FileSystem,
    info::{ChartFormat, ChartInfo},
    particle::{AtlasConfig, ColorCurve, Emitter, EmitterConfig},
};
use anyhow::{bail, Context, Result};
use macroquad::miniquad::{FilterMode, Texture, TextureWrap};
use macroquad::prelude::*;
use sasa::{AudioClip, AudioManager, Sfx};
use serde::Deserialize;
use std::{cell::RefCell, ops::DerefMut, path::Path, sync::atomic::AtomicU32};

/// Quads per `NoteBuffer` mesh chunk. Kept small so a partially filled chunk
/// still fits into (and can be merged within) a single macroquad draw call.
pub const MAX_SIZE: usize = 64;
/// Quads per macroquad draw call. This must stay *larger* than `MAX_SIZE`,
/// otherwise every chunk becomes its own draw call (and therefore its own
/// render pass restart), which is what used to happen when both were 64.
pub const DRAWCALL_QUADS: usize = 1024;
pub static DPI_VALUE: AtomicU32 = AtomicU32::new(250);

#[inline]
fn default_scale() -> f32 {
    1.
}

#[inline]
fn default_duration() -> f32 {
    0.5
}

#[inline]
fn default_perfect() -> u32 {
    0xe1ffec9f
}

#[inline]
fn default_good() -> u32 {
    0xebb4e1ff
}

#[inline]
fn default_perfect_line() -> u32 {
    0xfffeffa9
}

#[inline]
fn default_good_line() -> u32 {
    0xffa2eeff
}

#[inline]
fn default_tinted() -> bool {
    true
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResPackInfo {
    pub name: String,
    pub author: String,

    pub hit_fx: (u32, u32),
    #[serde(default = "default_duration")]
    pub hit_fx_duration: f32,
    #[serde(default = "default_scale")]
    pub hit_fx_scale: f32,
    #[serde(default)]
    pub hit_fx_rotate: bool,
    #[serde(default)]
    pub hide_particles: bool,
    #[serde(default = "default_tinted")]
    pub hit_fx_tinted: bool,

    pub hold_atlas: (u32, u32),
    #[serde(rename = "holdAtlasMH")]
    pub hold_atlas_mh: (u32, u32),

    #[serde(default)]
    pub hold_keep_head: bool,
    #[serde(default)]
    pub hold_repeat: bool,
    #[serde(default)]
    pub hold_compact: bool,

    #[serde(default = "default_perfect")]
    pub color_perfect: u32,
    #[serde(default = "default_good")]
    pub color_good: u32,

    #[serde(default = "default_perfect_line")]
    pub color_perfect_line: u32,
    #[serde(default = "default_good_line")]
    pub color_good_line: u32,

    #[serde(default)]
    pub description: String,
}

impl ResPackInfo {
    pub fn fx_perfect(&self) -> Color {
        if self.hit_fx_tinted {
            Color::from_hex(self.color_perfect)
        } else {
            WHITE
        }
    }

    pub fn fx_good(&self) -> Color {
        if self.hit_fx_tinted {
            Color::from_hex(self.color_good)
        } else {
            WHITE
        }
    }

    pub fn fx_perfect_line(&self) -> Color {
        if self.hit_fx_tinted {
            Color::from_hex(self.color_perfect_line)
        } else {
            WHITE
        }
    }

    pub fn fx_good_line(&self) -> Color {
        if self.hit_fx_tinted {
            Color::from_hex(self.color_good_line)
        } else {
            WHITE
        }
    }
}

pub struct NoteStyle {
    pub click: SafeTexture,
    pub hold: SafeTexture,
    pub flick: SafeTexture,
    pub drag: SafeTexture,
    pub hold_body: Option<SafeTexture>,
    pub hold_atlas: (u32, u32),
}

impl NoteStyle {
    pub fn verify(&self) -> Result<()> {
        if (self.hold_atlas.0 + self.hold_atlas.1) as f32 >= self.hold.height() {
            bail!("Invalid atlas");
        }
        Ok(())
    }

    #[inline]
    fn to_uv(&self, t: u32) -> f32 {
        t as f32 / self.hold.height()
    }

    pub fn hold_ratio(&self) -> f32 {
        self.hold.height() / self.hold.width()
    }

    pub fn hold_head_rect(&self) -> Rect {
        let sy = self.to_uv(self.hold_atlas.1);
        Rect::new(0., 1. - sy, 1., sy)
    }

    pub fn hold_body_rect(&self) -> Rect {
        let sy = self.to_uv(self.hold_atlas.0);
        let ey = 1. - self.to_uv(self.hold_atlas.1);
        Rect::new(0., sy, 1., ey - sy)
    }

    pub fn hold_tail_rect(&self) -> Rect {
        let ey = self.to_uv(self.hold_atlas.0);
        Rect::new(0., 0., 1., ey)
    }
}

pub struct ResourcePack {
    pub info: ResPackInfo,
    pub note_style: NoteStyle,
    pub note_style_mh: NoteStyle,
    pub sfx_click: AudioClip,
    pub sfx_drag: AudioClip,
    pub sfx_flick: AudioClip,
    pub ending: AudioClip,
    pub hit_fx: SafeTexture,
}

impl ResourcePack {
    pub async fn from_path<T: AsRef<Path>>(path: Option<T>) -> Result<Self> {
        Self::load(
            if let Some(path) = path {
                crate::fs::fs_from_file(path.as_ref())?
            } else {
                crate::fs::fs_from_assets(format!("respack{}", std::path::MAIN_SEPARATOR))?
            }
            .deref_mut(),
        )
        .await
    }

    pub async fn load(fs: &mut dyn FileSystem) -> Result<Self> {
        macro_rules! load_tex {
            ($path:literal) => {
                SafeTexture::from(image::load_from_memory(&fs.load_file($path).await.with_context(|| format!("Missing {}", $path))?)?)
                    .with_filter(FilterMode::Linear)
            };
        }
        let info: ResPackInfo = serde_yaml::from_str(&String::from_utf8(fs.load_file("info.yml").await.context("Missing info.yml")?)?)?;
        let mut note_style = NoteStyle {
            click: load_tex!("click.png"),
            hold: load_tex!("hold.png"),
            flick: load_tex!("flick.png"),
            drag: load_tex!("drag.png"),
            hold_body: None,
            hold_atlas: info.hold_atlas,
        };
        note_style.verify()?;
        let mut note_style_mh = NoteStyle {
            click: load_tex!("click_mh.png"),
            hold: load_tex!("hold_mh.png"),
            flick: load_tex!("flick_mh.png"),
            drag: load_tex!("drag_mh.png"),
            hold_body: None,
            hold_atlas: info.hold_atlas_mh,
        };
        note_style_mh.verify()?;
        if info.hold_repeat {
            fn get_body(style: &mut NoteStyle) {
                let pixels = style.hold.get_texture_data();
                let width = style.hold.width() as u16;
                let height = style.hold.height() as u16;
                let atlas = style.hold_atlas;
                let res = Texture2D::from_rgba8(
                    width,
                    height - atlas.0 as u16 - atlas.1 as u16,
                    &pixels.bytes[(atlas.0 as usize * width as usize * 4)..(pixels.bytes.len() - atlas.1 as usize * width as usize * 4)],
                );
                let context = unsafe { get_internal_gl() }.quad_context;
                res.raw_miniquad_texture_handle().set_wrap(context, TextureWrap::Repeat);
                style.hold_body = Some(res.into());
            }
            get_body(&mut note_style);
            get_body(&mut note_style_mh);
        }
        let hit_fx = image::load_from_memory(&fs.load_file("hit_fx.png").await.context("Missing hit_fx.png")?)?.into();

        macro_rules! load_clip {
            ($path:literal) => {
                if let Some(sfx) = fs.load_file($path).await.ok().map(|it| AudioClip::new(it)).transpose()? {
                    sfx
                } else {
                    AudioClip::new(load_file($path).await?)?
                }
            };
        }
        Ok(Self {
            info,
            note_style,
            note_style_mh,
            sfx_click: load_clip!("click.ogg"),
            sfx_drag: load_clip!("drag.ogg"),
            sfx_flick: load_clip!("flick.ogg"),
            ending: load_clip!("ending.mp3"),
            //ending: load_clip!("ending.ogg"),
            hit_fx,
        })
    }
}

pub struct ParticleEmitter {
    scale: f32,
    emitter: Emitter,
    emitter_square: Emitter,
    hide_particles: bool,
}

impl ParticleEmitter {
    pub fn new(res_pack: &ResourcePack, scale: f32, hide_particles: bool) -> Result<Self> {
        let colors_curve = {
            let start = WHITE;
            let mut mid = start;
            let mut end = start;
            mid.a *= 0.7;
            end.a = 0.;
            ColorCurve { start, mid, end }
        };
        let mut res = Self {
            scale: res_pack.info.hit_fx_scale,
            emitter: Emitter::new(EmitterConfig {
                local_coords: false,
                texture: Some(*res_pack.hit_fx),
                lifetime: res_pack.info.hit_fx_duration,
                lifetime_randomness: 0.0,
                initial_rotation_randomness: 0.0,
                initial_direction_spread: 0.0,
                initial_velocity: 0.0,
                atlas: Some(AtlasConfig::new(res_pack.info.hit_fx.0 as _, res_pack.info.hit_fx.1 as _, ..)),
                emitting: false,
                colors_curve,
                ..Default::default()
            }),
            emitter_square: Emitter::new(EmitterConfig {
                local_coords: false,
                lifetime: res_pack.info.hit_fx_duration,
                lifetime_randomness: 0.0,
                initial_direction_spread: 2. * std::f32::consts::PI,
                size_randomness: 0.3,
                emitting: false,
                initial_velocity: 2.5 * scale,
                initial_velocity_randomness: 1. / 10.,
                linear_accel: -6. / 1.,
                colors_curve,
                ..Default::default()
            }),
            hide_particles,
        };
        res.set_scale(scale);
        Ok(res)
    }

    pub fn emit_at(&mut self, pt: Vec2, rotation: f32, color: Color) {
        self.emitter.config.initial_rotation = rotation;
        self.emitter.config.base_color = color;
        self.emitter.emit(pt, 1);
        if !self.hide_particles {
            self.emitter_square.config.base_color = color;
            self.emitter_square.emit(pt, 4);
        }
    }

    pub fn draw(&mut self, dt: f32) {
        self.emitter.draw(vec2(0., 0.), dt);
        self.emitter_square.draw(vec2(0., 0.), dt);
    }

    pub(crate) fn draw_to_layer(&mut self, dt: f32) {
        self.emitter.draw_to_layer(Vec2::ZERO, dt);
        self.emitter_square.draw_to_layer(Vec2::ZERO, dt);
    }

    pub fn set_scale(&mut self, scale: f32) {
        self.emitter.config.size = self.scale * scale / 5.;
        self.emitter_square.config.size = self.scale * scale / 44.;
    }
}

#[derive(Default)]
pub struct NoteBuffer {
    buckets: Vec<NoteBucket>,
}

struct NoteBucket {
    key: (i8, i8, u32),
    vertices: Vec<Vertex>,
}

impl NoteBuffer {
    #[inline]
    fn bucket_mut(&mut self, key: (i8, i8, u32)) -> &mut Vec<Vertex> {
        let index = match self.buckets.binary_search_by_key(&key, |bucket| bucket.key) {
            Ok(index) => index,
            Err(index) => {
                self.buckets.insert(index, NoteBucket { key, vertices: Vec::new() });
                index
            }
        };
        &mut self.buckets[index].vertices
    }

    #[inline]
    pub fn push(&mut self, key: (i8, i8, u32), vertices: [Vertex; 4]) {
        self.bucket_mut(key).extend_from_slice(&vertices);
    }

    pub(crate) fn clear(&mut self) {
        for bucket in &mut self.buckets {
            bucket.vertices.clear();
        }
    }

    pub(crate) fn append(&mut self, other: &Self) {
        for bucket in &other.buckets {
            if !bucket.vertices.is_empty() {
                self.bucket_mut(bucket.key).extend_from_slice(&bucket.vertices);
            }
        }
    }

    pub fn draw_all(&mut self) {
        self.draw_selected(None);
    }

    pub(crate) fn draw_group(&mut self, group: i8) {
        self.draw_selected(Some(group));
    }

    fn draw_selected(&mut self, group: Option<i8>) {
        static INDICES: once_cell::sync::Lazy<Vec<u16>> = once_cell::sync::Lazy::new(|| {
            (0..DRAWCALL_QUADS as u16)
                .flat_map(|it| {
                    let i = it * 4;
                    [i, i + 1, i + 2, i, i + 2, i + 3]
                })
                .collect()
        });
        let mut gl = unsafe { get_internal_gl() };
        gl.flush();
        let gl = gl.quad_gl;
        gl.draw_mode(DrawMode::Triangles);
        for bucket in &mut self.buckets {
            if group.is_some_and(|group| bucket.key.0 != group) || bucket.vertices.is_empty() {
                continue;
            }
            let (_, _, tex_id) = bucket.key;
            let vertices = &mut bucket.vertices;
            gl.texture(Some(Texture2D::from_miniquad_texture(unsafe { Texture::from_raw_id(tex_id, miniquad::TextureFormat::RGBA8) })));
            for chunk in vertices.chunks(DRAWCALL_QUADS * 4) {
                gl.geometry(chunk, &INDICES[..chunk.len() / 4 * 6]);
            }
            vertices.clear();
        }
    }
}

pub struct Resource {
    pub time: f32,
    pub config: Config,
    pub audio: AudioManager,
    pub chart_format: ChartFormat,
    pub music: AudioClip,
    pub track_length: f32,
    pub sfx_click: Sfx,
    pub sfx_drag: Sfx,
    pub sfx_flick: Sfx,
    pub info: ChartInfo,
    pub aspect_ratio: f32,
    pub inv_aspect_ratio: f32, // 缓存的 aspect_ratio 倒数
    pub chart_ratio_inv: f32,  // 缓存的 chart_ratio 倒数
    pub dpi: u32,
    pub last_vp: (i32, i32, i32, i32),
    pub note_width: f32,
    pub loading_progress: f32,
    /// Rolling window of up to 10 recent frame delta times (seconds) for
    /// Challenge Mode `0.5 * avg_frame_dt` compensation.
    frame_dts: [f32; 10],
    frame_dt_len: usize,
    frame_dt_idx: usize,

    pub alpha: f32,
    pub judge_line_color: Color,

    pub camera: Camera2D,

    pub background: SafeTexture,
    pub illustration: SafeTexture,
    pub icons: [SafeTexture; 8],
    pub challenge_icons: [SafeTexture; 6],
    pub res_pack: ResourcePack,
    pub player: SafeTexture,
    pub icon_back: SafeTexture,
    pub icon_retry: SafeTexture,
    pub icon_resume: SafeTexture,
    pub icon_proceed: SafeTexture,

    pub emitter: ParticleEmitter,

    pub chart_target: Option<MSRenderTarget>,
    pub background_target: Option<MSRenderTarget>,
    pub hdr_scene_target: Option<MSRenderTarget>,
    pub hdr_block_target: Option<MSRenderTarget>,
    pub hdr_line_target: Option<MSRenderTarget>,
    pub hdr_hit_target: Option<MSRenderTarget>,
    pub hdr_judgment_zone_target: Option<MSRenderTarget>,
    pub hdr_hand_targets: [Option<MSRenderTarget>; 2],
    pub hdr_ui_target: Option<MSRenderTarget>,
    pub no_effect: bool,
    /// Refraction needs a resolved scene even when ordinary effects and MSAA are disabled.
    pub(crate) has_block_effect: bool,

    pub note_buffer: RefCell<NoteBuffer>,

    pub model_stack: Vec<Matrix>,
}

impl Resource {
    pub async fn load_icons() -> Result<[SafeTexture; 8]> {
        macro_rules! loads {
            ($($path:literal),*) => {
                [$(loads!(@detail $path)),*]
            };

            (@detail $path:literal) => {
                Texture2D::from_image(&load_image($path).await?).into()
            };
        }
        Ok(loads![
            "rank/F.png",
            "rank/C.png",
            "rank/B.png",
            "rank/A.png",
            "rank/S.png",
            "rank/V.png",
            "rank/FC.png",
            "rank/phi.png"
        ])
    }

    pub async fn load_challenge_icons() -> Result<[SafeTexture; 6]> {
        macro_rules! loads {
            ($($path:literal),*) => {
                [$(loads!(@detail $path)),*]
            };

            (@detail $path:literal) => {
                Texture2D::from_image(&load_image($path).await?).into()
            };
        }
        Ok(loads![
            "rank/white.png",
            "rank/green.png",
            "rank/blue.png",
            "rank/red.png",
            "rank/golden.png",
            "rank/rainbow.png"
        ])
    }

    pub async fn new(
        config: Config,
        info: ChartInfo,
        chart_format: ChartFormat,
        mut fs: Box<dyn FileSystem>,
        player: Option<SafeTexture>,
        background: SafeTexture,
        illustration: SafeTexture,
        has_no_effect: bool,
        has_block_effect: bool,
    ) -> Result<Self> {
        macro_rules! load_tex {
            ($path:literal) => {
                SafeTexture::from(Texture2D::from_image(&load_image($path).await?))
            };
        }
        let res_pack = ResourcePack::from_path(config.res_pack_path.as_ref())
            .await
            .context("Failed to load resource pack")?;
        let aspect_ratio = screen_width().max(1.) / screen_height().max(1.);
        let camera = Camera2D {
            target: vec2(0., 0.),
            zoom: vec2(1., -aspect_ratio),
            ..Default::default()
        };

        let mut audio = create_audio_manger(&config)?;
        let music = AudioClip::new(fs.load_file(&info.music).await?)?;
        let track_length = music.length();
        let buffer_size = Some(config.buffer_size as usize);
        let sfx_click = audio.create_sfx(res_pack.sfx_click.clone(), buffer_size)?;
        let sfx_drag = audio.create_sfx(res_pack.sfx_drag.clone(), buffer_size)?;
        let sfx_flick = audio.create_sfx(res_pack.sfx_flick.clone(), buffer_size)?;

        let inv_aspect_ratio = 1.0 / aspect_ratio;
        let chart_ratio_inv = 1.0 / config.chart_ratio;
        let note_width = config.note_scale * NOTE_WIDTH_RATIO_BASE;
        let note_scale = config.note_scale;

        let emitter = ParticleEmitter::new(&res_pack, note_scale, res_pack.info.hide_particles)?;

        let no_effect = config.disable_effect || has_no_effect;

        macroquad::window::gl_set_drawcall_buffer_capacity(DRAWCALL_QUADS * 4, DRAWCALL_QUADS * 6);
        Ok(Self {
            config,
            chart_format,
            info,
            aspect_ratio,
            inv_aspect_ratio,
            chart_ratio_inv,
            dpi: DPI_VALUE.load(std::sync::atomic::Ordering::Relaxed),
            last_vp: (0, 0, 0, 0),
            note_width,

            time: 0.,

            alpha: 1.,
            judge_line_color: res_pack.info.fx_perfect_line(),

            camera,

            background,
            illustration,
            icons: Self::load_icons().await?,
            challenge_icons: Self::load_challenge_icons().await?,
            res_pack,
            player: if let Some(player) = player { player } else { load_tex!("player.jpg") },
            icon_back: load_tex!("back.png"),
            icon_retry: load_tex!("retry.png"),
            icon_resume: load_tex!("resume.png"),
            icon_proceed: load_tex!("proceed.png"),

            emitter,

            audio,
            music,
            track_length,
            sfx_click,
            sfx_drag,
            sfx_flick,

            chart_target: None,
            background_target: None,
            hdr_scene_target: None,
            hdr_block_target: None,
            hdr_line_target: None,
            hdr_hit_target: None,
            hdr_judgment_zone_target: None,
            hdr_hand_targets: [None, None],
            hdr_ui_target: None,
            no_effect,
            has_block_effect,

            note_buffer: RefCell::new(NoteBuffer::default()),

            model_stack: vec![Matrix::identity()],
            loading_progress: 0.0,
            frame_dts: [0.0; 10],
            frame_dt_len: 0,
            frame_dt_idx: 0,
        })
    }

    pub fn record_frame_dt(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped = dt.clamp(1.0 / 1000.0, 0.1);
        self.frame_dts[self.frame_dt_idx] = clamped;
        self.frame_dt_idx = (self.frame_dt_idx + 1) % self.frame_dts.len();
        if self.frame_dt_len < self.frame_dts.len() {
            self.frame_dt_len += 1;
        }
    }

    pub fn reset_frame_dts(&mut self) {
        self.frame_dts = [0.0; 10];
        self.frame_dt_len = 0;
        self.frame_dt_idx = 0;
    }

    /// Average frame duration over the last up to 10 frames (defaults to 1/60s
    /// before the first frame is recorded).
    #[inline]
    pub fn avg_frame_dt(&self) -> f32 {
        if self.frame_dt_len == 0 {
            1.0 / 60.0
        } else {
            self.frame_dts[..self.frame_dt_len].iter().sum::<f32>() / self.frame_dt_len as f32
        }
    }

    pub fn emit_at_origin(&mut self, rotation: f32, color: Color) {
        if !self.config.particle || !self.config.hit_effect_enabled {
            return;
        }
        let pt = self.world_to_screen(Point::default());
        self.emitter.emit_at(
            vec2(if self.config.flip_x() { -pt.x } else { pt.x }, -pt.y),
            if self.res_pack.info.hit_fx_rotate { rotation.to_radians() } else { 0. },
            color,
        );
    }

    pub fn update_size(&mut self, vp: (i32, i32, i32, i32)) -> bool {
        let has_block_effect = self.has_block_effect && self.config.ui_block_area;
        let needs_chart_target = self.config.hdr_output || !self.no_effect || self.config.sample_count != 1 || has_block_effect;
        let needs_hdr_block_target = self.config.hdr_output && has_block_effect;
        if self.last_vp == vp
            && self.chart_target.is_some() == needs_chart_target
            && self.hdr_block_target.is_some() == needs_hdr_block_target
        {
            return false;
        }
        self.last_vp = vp;
        let (_x, _y, width, height) = vp;
        if width <= 0 || height <= 0 {
            return false;
        }
        if needs_chart_target {
            let size = (width as u32, height as u32);
            self.chart_target = Some(if self.config.hdr_output {
                MSRenderTarget::new_hdr(size, self.config.sample_count)
            } else if self.config.transparent_background {
                MSRenderTarget::new_rgba(size, self.config.sample_count)
            } else {
                MSRenderTarget::new(size, self.config.sample_count)
            });
        } else {
            self.chart_target = None;
        }
        if self.config.hdr_output {
            let size = (width as u32, height as u32);
            if self.background_target.as_ref().map(MSRenderTarget::dimensions) != Some(size) {
                self.background_target = Some(MSRenderTarget::new_hdr(size, 1));
            }
            if self.hdr_ui_target.as_ref().map(MSRenderTarget::dimensions) != Some(size) {
                self.hdr_ui_target = Some(MSRenderTarget::new_hdr(size, 1));
            }
            if self.hdr_scene_target.as_ref().map(MSRenderTarget::dimensions) != Some(size) {
                self.hdr_scene_target = Some(MSRenderTarget::new_hdr(size, 1));
                self.hdr_line_target = Some(MSRenderTarget::new_hdr(size, self.config.sample_count));
                self.hdr_hit_target = Some(MSRenderTarget::new_hdr(size, 1));
                self.hdr_hand_targets = if self.config.hand_split {
                    [Some(MSRenderTarget::new_hdr(size, 1)), Some(MSRenderTarget::new_hdr(size, 1))]
                } else {
                    [None, None]
                };
            }
            // Keep this independent of scene-target resizing: switching ba OFF
            // at the same viewport must drop the HDR layer, not retain old pixels.
            if !has_block_effect {
                self.hdr_block_target = None;
            } else if self.hdr_block_target.as_ref().map(MSRenderTarget::dimensions) != Some(size) {
                self.hdr_block_target = Some(MSRenderTarget::new_hdr(size, 1));
            }
            if !self.config.judgment_zone_display {
                self.hdr_judgment_zone_target = None;
            } else if self.hdr_judgment_zone_target.as_ref().map(MSRenderTarget::dimensions) != Some(size) {
                self.hdr_judgment_zone_target = Some(MSRenderTarget::new_hdr(size, self.config.sample_count));
            }
        } else {
            self.background_target = None;
            self.hdr_scene_target = None;
            self.hdr_block_target = None;
            self.hdr_ui_target = None;
            self.hdr_line_target = None;
            self.hdr_hit_target = None;
            self.hdr_judgment_zone_target = None;
            self.hdr_hand_targets = [None, None];
        }
        // The destination viewport is the only source of the canvas shape.
        // Legacy chart/config aspect fields must never crop the render target.
        self.aspect_ratio = width as f32 / height as f32;
        // 更新缓存的倒数和 chart_ratio 倒数，保持与 aspect_ratio 同步
        self.inv_aspect_ratio = 1.0 / self.aspect_ratio;
        self.chart_ratio_inv = 1.0 / self.config.chart_ratio;
        self.camera.viewport = Some(vp);
        self.camera.zoom.y = -self.aspect_ratio;

        true
    }

    /// Top of prpr's own model stack (screen space = model applied to world space).
    #[inline(always)]
    pub fn model(&self) -> Matrix {
        *self.model_stack.last().unwrap()
    }

    #[inline]
    pub fn world_to_screen(&self, pt: Point) -> Point {
        self.model_stack.last().unwrap().transform_point(&pt)
    }

    pub fn screen_to_world(&self, pt: Point) -> Point {
        self.model_stack.last().unwrap().try_inverse().unwrap().transform_point(&pt)
    }

    #[inline]
    pub fn with_model(&mut self, model: Matrix, f: impl FnOnce(&mut Self)) {
        let model = self.model_stack.last().unwrap() * model;
        self.model_stack.push(model);
        f(self);
        self.model_stack.pop();
    }

    #[inline]
    pub fn apply_model(&mut self, f: impl FnOnce(&mut Self)) {
        self.apply_model_of(&self.model_stack.last().unwrap().clone(), f);
    }

    #[inline]
    pub fn apply_model_of(&mut self, mat: &Matrix, f: impl FnOnce(&mut Self)) {
        unsafe { get_internal_gl() }.quad_gl.push_model_matrix(nalgebra_to_glm(mat));
        f(self);
        unsafe { get_internal_gl() }.quad_gl.pop_model_matrix();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn note_buckets_preserve_layer_texture_and_submission_order() {
        let mut reference = BTreeMap::<(i8, i8, u32), Vec<f32>>::new();
        let mut buffer = NoteBuffer::default();
        for round in 0..3 {
            buffer.clear();
            reference.clear();
            for chunk in 0..5 {
                let mut part = NoteBuffer::default();
                for note in 0..25 {
                    let key = ((chunk % 3) as i8, ((note * 7 + chunk) % 4) as i8, ((note * 11 + round) % 5) as u32);
                    let id = (chunk * 25 + note) as f32;
                    part.push(key, [Vertex::new(id, 0., 0., 0., 0., WHITE); 4]);
                    reference.entry(key).or_default().extend([id; 4]);
                }
                buffer.append(&part);
            }
            let actual: Vec<_> = buffer
                .buckets
                .iter()
                .filter(|bucket| !bucket.vertices.is_empty())
                .map(|bucket| {
                    (
                        bucket.key,
                        bucket
                            .vertices
                            .iter()
                            .map(|v| {
                                let (position, _, _): ([f32; 3], [f32; 2], [f32; 4]) = (*v).into();
                                position[0]
                            })
                            .collect::<Vec<_>>(),
                    )
                })
                .collect();
            assert_eq!(actual, reference.iter().map(|(key, values)| (*key, values.clone())).collect::<Vec<_>>());
        }
    }
}
