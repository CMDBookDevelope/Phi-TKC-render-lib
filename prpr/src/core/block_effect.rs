//! Standard BlockAreaList gameplay material adapted from Phira-Pro/Phira-Pro.
//!
//! Sources are fixed to 3572792895ed4bff00b8cfe32860a74b5be70552,
//! prpr/src/core/block_shader.rs, block_shader_full.frag, and block_mask.rs.
//! BlockNoise1.png and PointNoise.png come from assets/blockarea at that commit.
//! Native red fill, edge, glow, refraction, disabled sparkle and Ready shine use
//! the resolved scene supplied by GameScene. Chart-time input stays in the draw
//! uniform because macroquad replaces _Time with its wall clock.
//! Touch/hover SDF rendering needs live touch state and is omitted here.
//! RPEN's custom material path remains in block_skin.rs.
use super::{BlockArea, BlockPhase, Vector};
use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation, PipelineParams, TextureWrap, UniformType};
use macroquad::prelude::*;
use std::cell::RefCell;

#[path = "block_effect_mask.rs"]
mod mask;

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
    masks: mask::Masks,
    mask: Texture2D,
    aux: Texture2D,
    white: Texture2D,
    size: (u16, u16),
    uploaded: Option<u64>,
    uploaded_aux: Option<u64>,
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
    let material = load_material(
        shader::VERTEX,
        shader::FRAGMENT,
        MaterialParams {
            pipeline_params: PipelineParams {
                color_blend: Some(blend),
                alpha_blend: Some(blend),
                ..Default::default()
            },
            uniforms: vec![("chart_time".to_owned(), UniformType::Float1)],
            // Macroquad reserves image slots 0/1 for Texture/_ScreenTexture.
            // Custom slots 2..6 map to Vulkan sampler bindings 3..7.
            textures: ["uMasks", "uDisplaceTex", "uSparkTex", "uScene", "uAuxMasks"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
        },
    )
    .expect("native block effect material");
    material.set_texture("uDisplaceTex", tex(include_bytes!("../../assets/blockarea/BlockNoise1.png"), TextureWrap::Mirror));
    material.set_texture("uSparkTex", tex(include_bytes!("../../assets/blockarea/PointNoise.png"), TextureWrap::Repeat));
    let mask = Texture2D::from_rgba8(1, 1, &[0; 4]);
    let aux = Texture2D::from_rgba8(1, 1, &[0; 4]);
    Effect {
        material,
        masks: mask::Masks::default(),
        mask,
        aux,
        white: Texture2D::from_rgba8(1, 1, &[255; 4]),
        size: (0, 0),
        uploaded: None,
        uploaded_aux: None,
    }
}

/// Draw over the resolved chart. The scene texture supplies native refraction.
pub fn draw(zones: &[Zone], aspect: f32, viewport: (i32, i32, i32, i32), scene: Texture2D, time: f32, dst: (f32, f32, f32, f32)) {
    if zones.is_empty() || viewport.2 <= 0 || viewport.3 <= 0 || std::env::var_os("PRPR_BLOCK_OFF").is_some() {
        return;
    }
    EFFECT.with(|slot| {
        let mut guard = slot.borrow_mut();
        let effect = guard.get_or_insert_with(create);
        effect
            .masks
            .render_displaced(viewport.2 as usize, viewport.3 as usize, aspect, zones, time);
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
        effect.material.set_texture("uMasks", effect.mask);
        effect.material.set_texture("uAuxMasks", effect.aux);
        effect.material.set_texture("uScene", scene);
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

mod shader {
    pub const VERTEX: &str = r#"#version 450 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec2 texcoord;
layout(location = 2) in uvec4 color0;

layout(set = 0, binding = 0) uniform Uniforms {
    mat4 Projection;
    mat4 Model;
    vec4 _Time;
    float chart_time;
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
    // Vulkan GLSL uses the native red material with zero touch/hover inputs.
    pub const FRAGMENT: &str = r#"#version 450 core
layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 color;

layout(set = 0, binding = 0) uniform Uniforms {
    mat4 Projection;
    mat4 Model;
    vec4 _Time;
    float chart_time;
};

layout(set = 0, binding = 3) uniform sampler2D uMasks;
layout(set = 0, binding = 4) uniform sampler2D uDisplaceTex;
layout(set = 0, binding = 5) uniform sampler2D uSparkTex;
layout(set = 0, binding = 6) uniform sampler2D uScene;
layout(set = 0, binding = 7) uniform sampler2D uAuxMasks;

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
    // The exported native material sets result.w to one.
    return vec4(mask * col, 1.0);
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
    // The reference relies on GL clamping gl_FragColor to [0, 1]; without that,
    // fill + edge can exceed 1 and `1 - alpha` goes negative, which crushes the
    // destination to black.
    float outA = min(glowW * GLOW_INTENSITY + (fill * FILL_OPACITY + edgeA), 1.0);
    return vec4(outCol, outA);
}

void main() {
    vec2 effectSize = vec2(textureSize(uMasks, 0));
    vec2 screenSize = vec2(textureSize(uScene, 0));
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
    if (result.a <= 0.0001 && readyMask <= 0.0001) { discard; }
    fragColor = vec4(result.rgb, clamp(result.a, 0.0, 1.0)) * color;
}"#;
}
