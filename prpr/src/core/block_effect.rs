//! Standard BlockAreaList gameplay material adapted from Phira-Pro/Phira-Pro.
//!
//! Sources are fixed to 3572792895ed4bff00b8cfe32860a74b5be70552,
//! prpr/src/core/block_shader.rs, block_shader_full.frag, and block_mask.rs.
//! BlockNoise1.png and PointNoise.png come from assets/blockarea at that commit.
//! Native red fill, edge, glow, refraction, disabled sparkle and Ready shine use
//! the resolved scene supplied by GameScene. Chart-time input stays in the draw
//! uniform because macroquad replaces _Time with its wall clock.
//! Touch/hover uses the native screen-space sprite mask, SDF and shine.
//! RPEN's custom material path remains in block_skin.rs.
use super::{BlockArea, BlockPhase, Vector};
use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation, PipelineParams, TextureWrap, UniformType};
use macroquad::prelude::*;
use std::cell::RefCell;

#[path = "block_effect_mask.rs"]
mod mask;
use crate::scene::game::block_touch::TouchMask;

/// One standard BA rectangle resolved using the existing chart model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Zone {
    pub center: Vector,
    pub half: Vector,
    pub angle: f32,
    pub invert: bool,
    pub active: bool,
    pub ready: bool,
    pub opacity: f32,
}

impl Zone {
    pub fn from_area(area: &BlockArea, time: f64, aspect: f32) -> Option<Self> {
        let phase = area.phase(time);
        if phase == BlockPhase::Hidden {
            return None;
        }
        let tr = area.transform(time, aspect);
        let half = tr.size.map(|v| v.abs() * 0.5);
        if half.x == 0. || half.y == 0. {
            return None;
        }
        let active = phase == BlockPhase::Active;
        Some(Self {
            center: tr.center,
            half,
            angle: tr.rotation.to_radians(),
            invert: area.is_subtract,
            active,
            ready: !active && time < area.enable_time && time >= area.enable_time - 0.5,
            opacity: if !active && !area.is_active(area.appear_time) {
                ((time - area.appear_time) / 0.5).clamp(0., 1.) as f32
            } else {
                1.
            },
        })
    }

    fn same_mask(&self, other: &Self) -> bool {
        self == other
    }
}

struct Effect {
    material: Material,
    hdr_composite: Option<Material>,
    masks: mask::Masks,
    mask: Texture2D,
    aux: Texture2D,
    white: Texture2D,
    displacement: Texture2D,
    spark: Texture2D,
    size: (u16, u16),
    uploaded: Option<u64>,
    uploaded_aux: Option<u64>,
    touch: Option<TouchMask>,
    touch_noise: Option<Texture2D>,
    had_hover: bool,
}

thread_local! {
    static EFFECT: RefCell<Option<Effect>> = RefCell::new(None);
}

fn tex(bytes: &[u8], wrap: TextureWrap) -> Texture2D {
    // Unity GLES asset UVs start at the bottom-left. Match Phira-Pro's upload.
    let source = image::load_from_memory(bytes).expect("native block texture").to_rgba8();
    let source = image::imageops::flip_vertical(&source);
    let texture = Texture2D::from_rgba8(source.width() as u16, source.height() as u16, source.as_raw());
    texture.set_filter(FilterMode::Nearest);
    texture
        .raw_miniquad_texture_handle()
        .set_wrap(unsafe { get_internal_gl() }.quad_context, wrap);
    texture
}

fn create() -> Effect {
    let blend = BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::OneMinusValue(BlendValue::SourceAlpha));
    // Vec4 slots keep the Vulkan std140 array stride identical to the CPU
    // uniform layout. Both shader stages declare this same block order.
    let mut uniforms = vec![("touch_settings".to_owned(), UniformType::Float4)];
    uniforms.extend((0..10).map(|i| (format!("touch_positions[{i}]"), UniformType::Float4)));
    uniforms.push(("chart_time".to_owned(), UniformType::Float1));
    uniforms.push(("touch_only".to_owned(), UniformType::Float1));
    uniforms.push(("touch_time".to_owned(), UniformType::Float1));
    let material = load_material(
        shader::VERTEX,
        shader::FRAGMENT,
        MaterialParams {
            pipeline_params: PipelineParams {
                color_blend: Some(blend),
                alpha_blend: Some(blend),
                ..Default::default()
            },
            uniforms,
            // Macroquad reserves image slots 0/1 for Texture/_ScreenTexture.
            // Custom slots 2..7 map to Vulkan sampler bindings 3..8.
            textures: ["uMasks", "uDisplaceTex", "uSparkTex", "uScene", "uAuxMasks", "uNoiseTex"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
        },
    )
    .expect("native block effect material");
    let displacement = tex(include_bytes!("../../assets/blockarea/BlockNoise1.png"), TextureWrap::Mirror);
    material.set_texture("uDisplaceTex", displacement);
    material.set_texture("uNoiseTex", displacement);
    let spark = tex(include_bytes!("../../assets/blockarea/PointNoise.png"), TextureWrap::Repeat);
    material.set_texture("uSparkTex", spark);
    let mask = Texture2D::from_rgba8(1, 1, &[0; 4]);
    let aux = Texture2D::from_rgba8(1, 1, &[0; 4]);
    Effect {
        material,
        hdr_composite: None,
        masks: mask::Masks::default(),
        mask,
        aux,
        white: Texture2D::from_rgba8(1, 1, &[255; 4]),
        displacement,
        spark,
        size: (0, 0),
        uploaded: None,
        uploaded_aux: None,
        touch: None,
        touch_noise: None,
        had_hover: false,
    }
}

/// Draw over the resolved chart. The scene texture supplies native refraction.
pub fn draw(zones: &[Zone], aspect: f32, viewport: (i32, i32, i32, i32), scene: Texture2D, time: f32, dst: (f32, f32, f32, f32)) {
    draw_with_touches(zones, aspect, viewport, scene, time, dst, None, false, false);
}

/// Live contacts use viewport-local bottom-left screen UV, before chart flips.
/// Simple mode keeps the sprite's red glow and skips the hover SDF noise.
/// Finish with `draw_touch_overlay` after RPEN's screen-compositing passes.
pub fn draw_with_touches(
    zones: &[Zone],
    aspect: f32,
    viewport: (i32, i32, i32, i32),
    scene: Texture2D,
    time: f32,
    dst: (f32, f32, f32, f32),
    touches: Option<&[(u64, Vec2)]>,
    simple: bool,
    touch_in_base: bool,
) {
    if viewport.2 <= 0 || viewport.3 <= 0 || std::env::var_os("PRPR_BLOCK_OFF").is_some() {
        return;
    }
    EFFECT.with(|slot| {
        let mut guard = slot.borrow_mut();
        if zones.is_empty() && touches.is_none_or(|touches| touches.is_empty())
            && !guard.as_ref().is_some_and(|effect| effect.had_hover || (touches.is_none() && effect.touch.is_some())) {
            return;
        }
        let effect = guard.get_or_insert_with(create);
        if touches.is_none() && effect.touch.take().is_some() {
            if effect.had_hover {
                for pixel in effect.masks.aux_rgba.chunks_exact_mut(4) {
                    pixel[3] = 0;
                }
                effect.masks.aux_revision = effect.masks.aux_revision.wrapping_add(1);
            }
            effect.had_hover = false;
            effect.material.set_texture("uNoiseTex", effect.white);
            if let Some(noise) = effect.touch_noise.take() {
                noise.delete();
            }
        }
        let previous_aux_revision = effect.masks.aux_revision;
        effect
            .masks
            .render_displaced(viewport.2 as usize, viewport.3 as usize, aspect, zones, time);
        // Animation uses real time so a release also fades while chart time is
        // paused. It remains independent of note particles and judgement.
        let contacts = touches.unwrap_or(&[]);
        if !contacts.is_empty() && effect.touch.is_none() {
            let noise = tex(include_bytes!("../../assets/blockarea/FD_Noise_00000.png"), TextureWrap::Mirror);
            effect.material.set_texture("uNoiseTex", noise);
            effect.touch_noise = Some(noise);
            effect.touch = Some(TouchMask::default());
        }
        let live_time = get_time() as f32;
        let changed = if let (Some(contacts), Some(touch)) = (touches, &mut effect.touch) {
            touch.update_fingers(contacts, live_time)
        } else { false };
        let hover = touches.is_some() && effect.touch.as_ref().is_some_and(TouchMask::visible);
        let geometry_changed = previous_aux_revision != effect.masks.aux_revision;
        if touches.is_some() && effect.touch.as_mut().is_some_and(|touch| {
            touch.update_aux(&mut effect.masks.aux_rgba, effect.masks.width, effect.masks.height,
                viewport.2 as f32 / viewport.3 as f32, changed, geometry_changed)
        }) {
            effect.masks.aux_revision = effect.masks.aux_revision.wrapping_add(1);
        }
        if touches.is_some() { effect.had_hover = hover; }
        let size = (effect.masks.width as u16, effect.masks.height as u16);
        let resized = effect.size != size;
        if resized {
            let mask = Texture2D::from_rgba8(size.0, size.1, &effect.masks.rgba);
            let aux = Texture2D::from_rgba8(size.0, size.1, &effect.masks.aux_rgba);
            mask.set_filter(FilterMode::Linear);
            aux.set_filter(FilterMode::Linear);
            let old_mask = std::mem::replace(&mut effect.mask, mask);
            let old_aux = std::mem::replace(&mut effect.aux, aux);
            old_mask.delete();
            old_aux.delete();
            effect.size = size;
        } else {
            if effect.uploaded != Some(effect.masks.revision) {
                effect
                    .mask
                    .raw_miniquad_texture_handle()
                    .update(unsafe { get_internal_gl() }.quad_context, &effect.masks.rgba);
            }
            if effect.uploaded_aux != Some(effect.masks.aux_revision) {
                effect
                    .aux
                    .raw_miniquad_texture_handle()
                    .update(unsafe { get_internal_gl() }.quad_context, &effect.masks.aux_rgba);
            }
        }
        effect.uploaded = Some(effect.masks.revision);
        effect.uploaded_aux = Some(effect.masks.aux_revision);
        effect.material.set_uniform("chart_time", time);
        effect.material.set_uniform("touch_only", if touch_in_base { 2_f32 } else { 0_f32 });
        // Drive live hover displacement, cellular SDF evolution and touch pulse
        // with real time (matching Phira-Pro's `shader_time()`), so touches
        // animate smoothly even while chart time pauses or slows down.
        let touch_clock = if touches.is_some() { live_time } else { time };
        effect.material.set_uniform("touch_time", touch_clock);
        let screen_aspect = viewport.2 as f32 / viewport.3 as f32;
        let shine = (0.63 + 0.37 * ((touch_clock * 43.).sin() * 0.5 + 0.5)) * 2.;
        effect
            .material
            .set_uniform("touch_settings", vec4(contacts.len().min(10) as f32, u8::from(simple) as f32, screen_aspect, shine));
        for (i, (_, position)) in contacts.iter().take(10).enumerate() {
            effect
                .material
                .set_uniform(&format!("touch_positions[{i}]"), vec4(position.x * screen_aspect, position.y, 0., 0.));
        }
        effect.material.set_texture("uMasks", effect.mask);
        effect.material.set_texture("uAuxMasks", effect.aux);
        effect.material.set_texture("uScene", scene);
        if let Some(noise) = effect.touch_noise {
            effect.material.set_texture("uNoiseTex", noise);
        }
        gl_use_material(effect.material);
        // A single quad retains the native UV interpolation for point noise.
        draw_texture_ex(
            effect.white,
            dst.0,
            dst.1,
            WHITE,
            DrawTextureParams {
                dest_size: Some(vec2(dst.2, dst.3)),
                ..Default::default()
            },
        );
        gl_use_default_material();
    });
}

/// Additive screen-space feedback above standard and RPEN BA materials.
/// Reuses this frame's hover upload without changing the custom skin protocol.
pub fn draw_touch_overlay(dst: (f32, f32, f32, f32)) {
    if std::env::var_os("PRPR_BLOCK_OFF").is_some() {
        return;
    }
    EFFECT.with(|slot| {
        let guard = slot.borrow();
        let Some(effect) = guard.as_ref().filter(|effect| effect.had_hover) else {
            return;
        };
        effect.material.set_uniform("touch_only", 1_f32);
        gl_use_material(effect.material);
        draw_texture_ex(
            effect.white,
            dst.0,
            dst.1,
            WHITE,
            DrawTextureParams {
                dest_size: Some(vec2(dst.2, dst.3)),
                ..Default::default()
            },
        );
        gl_use_default_material();
    });
}

/// Composite an HDR-mapped block layer whose active coverage stores straight
/// RGB with `alpha > 0` while disabled/Ready additive regions store RGB with
/// `alpha == 0`.
pub fn draw_hdr_composite(texture: Texture2D, dst: (f32, f32, f32, f32)) {
    EFFECT.with(|slot| {
        let mut guard = slot.borrow_mut();
        let effect = guard.get_or_insert_with(create);
        let material = *effect.hdr_composite.get_or_insert_with(|| {
            let blend = BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::OneMinusValue(BlendValue::SourceAlpha));
            load_material(
                shader::HDR_COMPOSITE_VERTEX,
                shader::HDR_COMPOSITE_FRAGMENT,
                MaterialParams {
                    pipeline_params: PipelineParams {
                        color_blend: Some(blend),
                        alpha_blend: Some(blend),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .expect("HDR block composite material")
        });
        gl_use_material(material);
        draw_texture_ex(
            texture,
            dst.0,
            dst.1,
            WHITE,
            DrawTextureParams {
                dest_size: Some(vec2(dst.2, dst.3)),
                ..Default::default()
            },
        );
        unsafe { get_internal_gl() }.flush();
        gl_use_default_material();
    });
}

/// Release cached GPU handles while the current graphics context is still alive.
pub(crate) fn clear() {
    EFFECT.with(|slot| {
        if let Some(mut effect) = slot.borrow_mut().take() {
            effect.material.delete();
            if let Some(mut hdr) = effect.hdr_composite.take() {
                hdr.delete();
            }
            effect.mask.delete();
            effect.aux.delete();
            effect.white.delete();
            effect.displacement.delete();
            effect.spark.delete();
            if let Some(noise) = effect.touch_noise.take() {
                noise.delete();
            }
        }
    });
}

mod shader {
    pub const HDR_COMPOSITE_VERTEX: &str = r#"#version 450 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec2 texcoord;
layout(location = 2) in uvec4 color0;

layout(set = 0, binding = 0) uniform Uniforms {
    mat4 Projection;
    mat4 Model;
    vec4 _Time;
};

layout(location = 0) out vec2 uv;
layout(location = 1) out vec4 color;

void main() {
    gl_Position = Projection * Model * vec4(position, 1.0);
    uv = texcoord;
    color = vec4(color0) / 255.0;
}"#;

    pub const HDR_COMPOSITE_FRAGMENT: &str = r#"#version 450 core
layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 color;

layout(set = 0, binding = 1) uniform sampler2D Texture;
layout(location = 0) out vec4 fragColor;

void main() {
    vec4 src = texture(Texture, uv);
    vec3 outRgb = src.a > 0.0 ? src.rgb * src.a : src.rgb;
    fragColor = vec4(outRgb, src.a) * color;
}"#;

    pub const VERTEX: &str = r#"#version 450 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec2 texcoord;
layout(location = 2) in uvec4 color0;

layout(set = 0, binding = 0) uniform Uniforms {
    mat4 Projection;
    mat4 Model;
    vec4 _Time;
    vec4 touch_settings;
    vec4 touch_positions[10];
    float chart_time;
    float touch_only;
    float touch_time;
};

layout(location = 0) out vec2 uv;
layout(location = 1) out vec4 color;

void main() {
    gl_Position = Projection * Model * vec4(position, 1.0);
    uv = texcoord;
    color = color0 / 255.0;
}"#;

    // Adapted from Phira-Pro/Phira-Pro at
    // 3572792895ed4bff00b8cfe32860a74b5be70552, block_shader_full.frag.
    // Vulkan GLSL retains the native red material and screen-space touch terms.
    pub const FRAGMENT: &str = r#"#version 450 core
layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 color;

layout(set = 0, binding = 0) uniform Uniforms {
    mat4 Projection;
    mat4 Model;
    vec4 _Time;
    vec4 touch_settings;
    vec4 touch_positions[10];
    float chart_time;
    float touch_only;
    float touch_time;
};

layout(set = 0, binding = 3) uniform sampler2D uMasks;
layout(set = 0, binding = 4) uniform sampler2D uDisplaceTex;
layout(set = 0, binding = 5) uniform sampler2D uSparkTex;
layout(set = 0, binding = 6) uniform sampler2D uScene;
layout(set = 0, binding = 7) uniform sampler2D uAuxMasks;
layout(set = 0, binding = 8) uniform sampler2D uNoiseTex;

layout(location = 0) out vec4 fragColor;

const vec3 EDGE_COLOR = vec3(1.0, 0.33018857, 0.33018857);
const float EDGE_OPACITY = 0.8;
const vec3 FILL_COLOR = vec3(0.7132075, 0.23549296, 0.23549296);
const float FILL_STRENGTH = 0.667;
const float FILL_OPACITY = 0.667;
const vec3 GLOW_COLOR = vec3(1.0, 0.17924517, 0.17924517);
const float GLOW_INTENSITY = 0.8;
const vec3 SPARK_TINT = vec3(1.0, 0.28490567, 0.28490567);
const float SPARK_MAP_OPACITY = 5.69;
const float SPARK_HUE_SHIFT = 0.2;
const float SPARK_DISPLACE_INTENSITY = 2.39;
const float DISPLACE_BLEND_INTENSITY = 0.411;
const float DISPLACE_SPEED = 1.5;
const float DISPLACE_STRENGTH = 0.15;
const vec2 DISPLACE_DIRECTION = vec2(1.0, 1.0);
const float BACKGROUND_PIXEL_SCALE = 6.0;

// Disabled layer (`BASE_COLORS` / `BASE_FLOATS` of the official shader).
const vec3 DISABLED_FILL_COLOR = vec3(0.497, 0.13766898, 0.13766898);
const float DISABLED_FILL_OPACITY = 0.4;
const vec3 DISABLED_SPARK_TINT = vec3(0.31132078, 0.077830195, 0.077830195);
const float DISABLED_SPARK_OPACITY = 3.5;
const float DISABLED_SPARK_INTENSITY = 2.29;
const float DISABLED_SPEED = 0.3;

// Compose and effect sampling use the native refined EffectRT grid.
vec2 basePixelUV(vec2 uvv, vec2 effectSize) {
    vec2 size = effectSize;
    return (floor(uvv * size) + 0.5) / size;
}

// BlockRender.Start samples the scene on a screen/6 pixel grid.
vec4 snapshotSample(vec2 uvv, vec2 screenSize) {
    vec2 size = max(floor(screenSize / 6.0), vec2(1.0));
    vec2 p = (floor(clamp(uvv, vec2(0.0), vec2(1.0)) * size) + 0.5) / size;
    return texture(uScene, p);
}

// The touch camera retains the native 1/8 grid in the auxiliary alpha channel.
float hoverSample(vec2 screenUV) {
    vec2 size = vec2(textureSize(uAuxMasks, 0)) * 0.5;
    return texture(uAuxMasks, (floor(screenUV * size) + 0.5) / size).a;
}

float touchShine(vec2 screenUV) {
    int count = int(touch_settings.x);
    if (count == 0) { return 0.0; }
    vec2 point = screenUV * vec2(touch_settings.z, 1.0);
    float distance = 1.0;
    for (int i = 0; i < count; i++) {
        float nextDistance = length(point - touch_positions[i].xy);
        float blend = max(0.47 - abs(distance - nextDistance), 0.0) / 0.47;
        distance = min(distance, nextDistance) - blend * blend * 0.47 * 0.25;
    }
    float falloff = 1.0 - smoothstep(0.0, 0.5, distance);
    return falloff > 0.0 ? pow(falloff, 0.41) * touch_settings.w : 0.0;
}

// Hash and interpolated moving cells follow the native hover SDF constants.
float touchHash(vec2 point) {
    vec3 p = fract(point.xyx * 0.103100002);
    p += dot(p, p.yxx + 33.3300018);
    return fract((p.x + p.y) * p.x);
}

vec2 touchDirection(float step) {
    return vec2(touchHash(vec2(step, 3.7)), touchHash(vec2(step, 9.1))) * 2.0 - 1.0;
}

vec3 touchColor(vec2 screenUV, vec2 screenSize, float hover) {
    if (touch_settings.y > 0.5) {
        return vec3(1.0, 0.0, 0.0) * smoothstep(0.0, 1.0, hover);
    }
    vec2 direction = normalize(vec2(1.0));
    float dt = touch_time / 20.0 * 2.9;
    vec2 displaceUV = screenUV * vec2(0.55, 0.3);
    vec2 a = displaceUV + direction * dt;
    vec2 b = displaceUV + vec2(-direction.y, direction.x) * dt;
    a = (floor(a * screenSize / 8.0) * 8.0 + 4.0) / screenSize;
    b = (floor(b * screenSize / 8.0) * 8.0 + 4.0) / screenSize;
    float displaceA = texture(uDisplaceTex, a).r - 0.5;
    float displaceB = texture(uDisplaceTex, b).r - 0.5;
    vec2 offset = direction * displaceA + vec2(-direction.y, direction.x) * displaceB;
    float displacedHover = hoverSample(screenUV + offset * 0.08);

    float evolution = touch_time * 60.0;
    float evolutionBlend = smoothstep(0.0, 1.0, fract(evolution));
    vec2 noiseDirection = mix(touchDirection(floor(evolution)), touchDirection(floor(evolution) + 1.0), evolutionBlend);
    vec2 noiseUV = screenUV * vec2(1.5, 1.46) + noiseDirection * 0.03;
    vec2 noise = texture(uNoiseTex, noiseUV).rg - 0.5;
    float noiseMask = smoothstep(0.48 - 1.0, 0.48 + 1.0, displacedHover);
    float cellPixels = screenSize.y * 0.11;
    vec2 grid = (screenUV + noise * 2.0 * cellPixels / screenSize) * screenSize / cellPixels;
    float movement = touch_time * 9.3;
    vec2 cell = floor(grid) + floor(movement);
    // Match Phira-Pro block_shader_full.frag cell point hashing verbatim.
    vec2 p0 = vec2(touchHash(cell), touchHash(cell.yx + 17.1700001));
    vec2 p1 = vec2(touchHash(cell.yx + 1.0), touchHash(cell + 18.1700001));
    vec2 point = mix(p0, p1, smoothstep(0.0, 1.0, fract(movement)));
    float sdf = smoothstep(0.34, 0.34 + 0.63, length(fract(grid) - point));
    vec3 noiseColor = clamp(sdf * vec3(1.0, 0.0, 0.0) + sdf, 0.0, 1.0);
    vec3 base = noiseMask * noiseColor;
    vec3 glow = smoothstep(0.0, 1.0, displacedHover) * vec3(1.0, 0.0, 0.0);
    vec3 low = 2.0 * base * glow;
    vec3 high = 1.0 - 2.0 * (1.0 - base) * (1.0 - glow);
    return clamp(mix(low, high, step(vec3(0.5), base)), 0.0, 1.0) + glow * 0.5;
}

// Phira-Pro DisabledBlock, composited beneath the active material.
vec4 disabledColor(vec2 fieldUV, float mask) {
    if (mask < 0.0001) { return vec4(0.0); }
    vec2 dir = normalize(DISPLACE_DIRECTION);
    float dt = (chart_time / 20.0) * DISABLED_SPEED;
    vec2 disabledUV = fieldUV * vec2(0.5, 0.2);
    float dA = texture(uDisplaceTex, disabledUV + dir * dt).x;
    float dB = texture(uDisplaceTex, disabledUV + vec2(-dir.y, dir.x) * dt).x;
    float avgD = (dA + dB) * 0.5;
    vec2 offset = dir * (dA - 0.5) + vec2(-dir.y, dir.x) * (dB - 0.5);
    float spark = texture(uSparkTex, fieldUV * vec2(3.0, 1.2) + offset * DISABLED_SPARK_INTENSITY).x;
    vec3 col = DISABLED_FILL_COLOR * DISABLED_FILL_OPACITY;
    col += avgD * spark * DISABLED_SPARK_TINT * DISABLED_SPARK_OPACITY;
    // Phira-Pro renders DisabledBlock with additive One/One blending. In this
    // single-pass One/OneMinusSrcAlpha pipeline, zero alpha reproduces exact
    // additive blending without occluding judge lines and notes underneath,
    // while active blocks still composite cleanly over disabled regions.
    return vec4(mask * col, 0.0);
}

vec4 fullActive(vec2 fieldUV, float time, vec2 screenSize, float fill, float edge, float glow) {
    vec2 sceneUV = fieldUV;
    vec2 displaceUV = fieldUV * vec2(0.8, 0.3);
    vec2 sparkUV = fieldUV * vec2(3.0, 1.2);

    // Reuse the exact fill/edge/glow samples that selected this layer in main.
    float edgePlusFill = edge + fill;
    float total = glow + edgePlusFill;
    if (total <= 0.0001) { discard; }

    float edgeA = edge * EDGE_OPACITY;
    float glowW = glow * (1.0 - edgePlusFill);
    float glowTerm = glowW * GLOW_INTENSITY;

    // --- displace: two mirrored samples snapped to `backgroundPixelScale` ---
    vec2 dir = normalize(DISPLACE_DIRECTION);
    float dt = (time / 20.0) * DISPLACE_SPEED;
    float scale = max(BACKGROUND_PIXEL_SCALE, 1.0);
    vec2 dispA = displaceUV + dir * dt;
    vec2 dispB = displaceUV + vec2(-dir.y, dir.x) * dt;
    vec2 snapA = (floor(dispA * screenSize / scale) * scale + scale * 0.5) / screenSize;
    vec2 snapB = (floor(dispB * screenSize / scale) * scale + scale * 0.5) / screenSize;
    float dA = texture(uDisplaceTex, snapA).x;
    float dB = texture(uDisplaceTex, snapB).x;
    float avgD = (dA + dB) * 0.5;
    vec2 off = dir * (dA - 0.5) + vec2(-dir.y, dir.x) * (dB - 0.5);

    vec2 scenePx = (floor(sceneUV * screenSize / scale) * scale + scale * 0.5) / screenSize;
    vec2 sceneUv = off * DISPLACE_STRENGTH + scenePx;
    vec2 sparkUv = off * SPARK_DISPLACE_INTENSITY + sparkUV;

    float sparkV = texture(uSparkTex, sparkUv).x;
    vec3 sparkCol = vec3(sparkV) * SPARK_TINT;
    vec3 sceneCol = snapshotSample(sceneUv, screenSize).xyz;

    vec3 sparkTerm = avgD * sparkCol;
    vec3 sparkScaled = sparkTerm * SPARK_MAP_OPACITY;

    // --- RGB -> HSV of the scene colour (official ActiveBlock hue shift) ---
    float pick = (sceneCol.y >= sceneCol.z) ? 1.0 : 0.0;
    vec2 t2 = pick * (sceneCol.yz + vec2(-sceneCol.z, -sceneCol.y)) + sceneCol.zy;
    vec2 t3 = pick * vec2(1.0, -1.0) + vec2(-1.0, 0.666666687);
    float pick2 = (sceneCol.x >= t2.x) ? 1.0 : 0.0;
    vec3 t7 = vec3(-t2.x, -t2.y, -t3.y);
    float t8x = sceneCol.x + t7.x;
    vec3 t8yzw = vec3(t2.y, t3.x, t2.x) + vec3(t7.y, t7.z, -sceneCol.x);
    vec3 t21 = pick2 * vec3(t8x, t8yzw.x, t8yzw.y) + vec3(t2.x, t2.y, t3.y);
    float t5x = pick2 * t8yzw.z + sceneCol.x;
    float mn = min(t21.y, t5x);
    float delta = t21.x - mn;
    float maxc = t5x - t21.y;
    float hue = sparkScaled.x * SPARK_HUE_SHIFT + abs(maxc / (delta * 6.0 + 1.00000001e-10) + t21.z);
    float sat = sparkScaled.y * SPARK_HUE_SHIFT + delta / (t21.x + 1.00000001e-10);
    float val = sparkScaled.z * SPARK_HUE_SHIFT + t21.x;

    // --- HSV -> RGB ---
    vec3 hsv = fract(vec3(hue) + vec3(1.0, 0.666666687, 0.333333343));
    hsv = hsv * 6.0 - 3.0;
    hsv = clamp(abs(hsv) - 1.0, 0.0, 1.0) - 1.0;
    vec3 c1 = vec3(sat) * hsv + 1.0;
    vec3 c2 = c1 * val;
    vec3 c3 = c2 * 2.0;
    vec3 c4 = sparkScaled * c3;
    vec3 c5 = (-val) * c1 + 1.0;
    c5 = c5 * 2.0;
    vec3 c6 = (-sparkTerm) * SPARK_MAP_OPACITY + 1.0;
    c6 = (-c5) * c6 + 1.0;
    vec3 sel = step(vec3(0.5), c2);
    vec3 sparkOut = clamp(sel * ((-c3) * sparkScaled + c6) + c4, 0.0, 1.0);

    // --- final compose ---
    vec3 fillBase = (-avgD) * DISPLACE_BLEND_INTENSITY + FILL_COLOR;
    vec3 fillCol = FILL_STRENGTH * (sparkOut - fillBase) + fillBase;
    vec3 edgeGlow = glowTerm * GLOW_COLOR + EDGE_COLOR * edgeA;
    vec3 outCol = fillCol * fill + edgeGlow;
    outCol *= 1.0 + touchShine(sceneUV + off * DISPLACE_STRENGTH);
    // The reference relies on GL clamping gl_FragColor to [0, 1]; without that,
    // fill + edge can exceed 1 and `1 - alpha` goes negative, which crushes the
    // destination to black.
    float outA = min(glowW * GLOW_INTENSITY + (fill * FILL_OPACITY + edgeA), 1.0);
    return vec4(outCol, outA);
}

void main() {
    vec2 effectSize = vec2(textureSize(uMasks, 0));
    vec2 screenSize = vec2(textureSize(uScene, 0));
    if (touch_only > 0.5 && touch_only < 1.5) {
        float hover = hoverSample(uv);
        if (hover <= 0.0001) { discard; }
        // Native hover contributes RGB with zero alpha over the resolved scene.
        fragColor = vec4(touchColor(uv, screenSize, hover), 0.0) * color;
        return;
    }
    vec2 pxUV = (floor(uv * effectSize) + 0.5) / effectSize;
    vec4 mask = texture(uMasks, basePixelUV(uv, effectSize));
    float edge = texture(uMasks, pxUV).g;
    float glow = texture(uMasks, uv).b;
    float activeMask = mask.r + edge + glow;

    // The inactive fill is the base layer: an active block (including its edge
    // and glow margin) is drawn *over* it instead of replacing it, so the
    // margin around an active area no longer punches a hole into the inactive
    // areas underneath.
    vec4 result = vec4(0.0);
    if (mask.a > 0.0001) {
        result = disabledColor(uv, mask.a);
    }
    if (activeMask > 0.0001) {
        vec4 act = fullActive(uv, chart_time, screenSize, mask.r, edge, glow);
        result = act + result * (1.0 - act.a);
    }
    // Native Ready is additive, using |ready Normal - ready Subtract| *
    // composed Disabled. ActiveBlock squares that contribution before shine.
    vec3 ready = texture(uAuxMasks, basePixelUV(uv, effectSize)).rgb;
    float readyMask = abs(ready.r - ready.g) * ready.b;
    float shine = (sin(chart_time * 37.9) * 0.5 + 1.0) * 0.12;
    result.rgb += vec3(readyMask * readyMask * shine);
    float hover = touch_only > 1.5 ? hoverSample(uv) : 0.0;
    if (hover > 0.0001) { result.rgb += touchColor(uv, screenSize, hover); }
    if (mask.a <= 0.0001 && result.a <= 0.0001 && readyMask <= 0.0001 && hover <= 0.0001) { discard; }
    fragColor = vec4(result.rgb, clamp(result.a, 0.0, 1.0)) * color;
}"#;
}

#[cfg(test)]
mod tests {
    use super::shader;

    #[test]
    fn disabled_layer_uses_zero_alpha_additive_and_full_touch_fx_tracks_live_time() {
        assert!(shader::FRAGMENT.contains("return vec4(mask * col, 0.0);"));
        assert!(shader::FRAGMENT.contains("if (mask.a <= 0.0001 && result.a <= 0.0001"));
        assert!(shader::FRAGMENT.contains("float dt = touch_time / 20.0 * 2.9;"));
        assert!(shader::FRAGMENT.contains("falloff > 0.0 ? pow(falloff, 0.41)"));
    }
}
