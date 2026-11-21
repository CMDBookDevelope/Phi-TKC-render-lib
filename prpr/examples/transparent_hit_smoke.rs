//! Actual headless Vulkan RGBA8 coverage/compositing regression. Run with:
//! `env -u DISPLAY cargo run --locked -p prpr --example transparent_hit_smoke`
use macroquad::{miniquad::conf::RenderingBackend, prelude::*};
use prpr::{
    core::{MSRenderTarget, PremultipliedBlit},
    particle::{Emitter, EmitterConfig},
};

const SIZE: (u32, u32) = (128, 128);
const VIEWPORT: (i32, i32, i32, i32) = (16, 8, 96, 112);

fn camera(target: RenderTarget, viewport: Option<(i32, i32, i32, i32)>) {
    set_camera(&Camera2D {
        zoom: vec2(1., -1.),
        viewport,
        render_target: Some(target),
        ..Default::default()
    });
}

fn read(target: &MSRenderTarget) -> Vec<u8> {
    let mut gl = unsafe { get_internal_gl() };
    gl.flush();
    let mut bytes = vec![0; (SIZE.0 * SIZE.1 * 4) as usize];
    target
        .output()
        .texture
        .raw_miniquad_texture_handle()
        .read_pixels(gl.quad_context, &mut bytes);
    bytes
}

fn pixel(bytes: &[u8], x: usize, y: usize) -> [u8; 4] {
    bytes[(y * SIZE.0 as usize + x) * 4..][..4].try_into().unwrap()
}

fn near(actual: [u8; 4], expected: [u8; 4]) {
    assert!(actual.iter().zip(expected).all(|(&a, e)| a.abs_diff(e) <= 2), "RGBA {actual:?}, expected {expected:?}");
}

fn emitters() -> (Emitter, Emitter) {
    // A textured flash with a transparent hole, plus untextured square sparks:
    // the two GPU emitters used by ParticleEmitter. Neither depends on a note.
    let mut texels = vec![255; 8 * 8 * 4];
    for y in 0..8 {
        for x in 0..8 {
            texels[(y * 8 + x) * 4 + 3] = if (3..5).contains(&x) && (3..5).contains(&y) { 0 } else { 128 };
        }
    }
    let texture = Texture2D::from_rgba8(8, 8, &texels);
    texture.set_filter(FilterMode::Nearest);
    let config = EmitterConfig {
        emitting: false,
        initial_velocity: 0.,
        lifetime_randomness: 0.,
        ..Default::default()
    };
    let mut flash = Emitter::new(EmitterConfig {
        texture: Some(texture),
        size: 0.18,
        base_color: Color::new(1., 0.5, 0.25, 1.),
        ..config.clone()
    });
    flash.emit(vec2(-0.4, 0.), 1);
    let mut sparks = Emitter::new(EmitterConfig {
        size: 0.1,
        base_color: Color::new(0.25, 0.75, 1., 0.5),
        ..config
    });
    sparks.emit(vec2(0.5, 0.), 1);
    sparks.emit(Vec2::ZERO, 2); // Source-over alpha must accumulate to 0.75.
    sparks.emit(vec2(1., 0.6), 1); // Only the viewport, not notes, may clip hits.
    (flash, sparks)
}

fn draw_hits(flash: &mut Emitter, sparks: &mut Emitter, write_alpha: bool) {
    if write_alpha {
        flash.draw_to_layer(Vec2::ZERO, 0.);
        sparks.draw_to_layer(Vec2::ZERO, 0.);
    } else {
        flash.draw(Vec2::ZERO, 0.);
        sparks.draw(Vec2::ZERO, 0.);
    }
}

fn blit(blit: &PremultipliedBlit, source: &MSRenderTarget, destination: &MSRenderTarget, background: Color) {
    // Same resolved-target blit as SDR GameScene. Both source and destination
    // use the same read_pixels row convention.
    set_camera(&Camera2D {
        zoom: vec2(1., 1.),
        render_target: Some(destination.input()),
        ..Default::default()
    });
    clear_background(background);
    blit.draw(
        source.output().texture,
        -1.,
        -1.,
        WHITE,
        DrawTextureParams {
            dest_size: Some(vec2(2., 2.)),
            ..Default::default()
        },
    );
}

fn smoke(samples: u32, above_block: bool, blit_material: &PremultipliedBlit) -> Vec<u8> {
    let chart = MSRenderTarget::new_rgba(SIZE, samples);
    camera(chart.input(), None);
    clear_background(BLANK); // No note, line, HUD or background is drawn.
    let replay = MSRenderTarget::new_rgba(SIZE, 1);
    let destination = if above_block {
        // Block-area replay draws hits after the resolved scene blit.
        blit(blit_material, &chart, &replay, BLANK);
        replay.output()
    } else {
        // Ordinary SDR draws emitters into the resolved (not MSAA input) pass.
        unsafe { get_internal_gl() }.flush();
        chart.output()
    };
    camera(destination, Some(VIEWPORT));
    let (mut flash, mut sparks) = emitters();
    draw_hits(&mut flash, &mut sparks, true);
    let layer = if above_block { &replay } else { &chart };
    let bytes = read(layer);
    near(pixel(&bytes, 39, 64), [128, 64, 32, 128]);
    near(pixel(&bytes, 88, 64), [32, 96, 128, 128]);
    near(pixel(&bytes, 64, 64), [48, 144, 192, 192]);
    assert_eq!(pixel(&bytes, 45, 64), [0; 4], "flash texture hole must stay transparent");
    assert!(bytes.chunks_exact(4).filter(|p| p[3] > 0).count() > 200);
    for y in 0..128 {
        for x in 0..128 {
            if !(16..112).contains(&x) || !(8..120).contains(&y) {
                assert_eq!(pixel(&bytes, x, y), [0; 4], "outside viewport at {x},{y}");
            }
        }
    }
    let composite = MSRenderTarget::new_rgba(SIZE, 1);
    for (name, background, bg) in [("black", BLACK, 0u16), ("white", WHITE, 255)] {
        blit(blit_material, layer, &composite, background);
        let composited = read(&composite);
        for y in 0..128 {
            for x in 0..128 {
                let source = pixel(&bytes, x, y);
                let actual = pixel(&composited, x, y);
                let expected = [
                    (source[0] as u16 + bg * (255 - source[3] as u16) / 255).min(255) as u8,
                    (source[1] as u16 + bg * (255 - source[3] as u16) / 255).min(255) as u8,
                    (source[2] as u16 + bg * (255 - source[3] as u16) / 255).min(255) as u8,
                    255,
                ];
                near(actual, expected);
            }
        }
        println!("SDR RGBA8 {samples}x replay={above_block} {name} composite: PASS");
    }
    println!(
        "SDR RGBA8 {samples}x replay={above_block}: flash={:?}, spark={:?}, overlap={:?}; blank/hole/viewport PASS",
        pixel(&bytes, 39, 64),
        pixel(&bytes, 88, 64),
        pixel(&bytes, 64, 64)
    );
    bytes
}

fn main() {
    let mut conf = Conf {
        headless: true,
        window_width: 128,
        window_height: 128,
        ..Default::default()
    };
    conf.platform.rendering_backend = RenderingBackend::Vulkan;
    macroquad::Window::from_config(conf, async move {
        let blit_material = PremultipliedBlit::new().unwrap();
        let mut reference = None;
        for samples in [1, 4] {
            for above_block in [false, true] {
                let bytes = smoke(samples, above_block, &blit_material);
                if let Some(reference) = &reference {
                    assert_eq!(&bytes, reference);
                } else {
                    reference = Some(bytes);
                }
            }
        }
        let legacy = MSRenderTarget::new_rgba(SIZE, 1);
        camera(legacy.input(), Some(VIEWPORT));
        clear_background(BLANK);
        let (mut flash, mut sparks) = emitters();
        draw_hits(&mut flash, &mut sparks, false);
        let bytes = read(&legacy);
        assert!(pixel(&bytes, 88, 64)[2] > 0);
        assert_eq!(pixel(&bytes, 88, 64)[3], 0, "reproduce old RGB-without-alpha failure");
        println!("Legacy blank-background bug reproduced: {:?}", pixel(&bytes, 88, 64));
        for background in [BLACK, WHITE] {
            let mut legacy_bytes = None;
            for write_alpha in [false, true] {
                camera(legacy.input(), Some(VIEWPORT));
                clear_background(background);
                let (mut flash, mut sparks) = emitters();
                draw_hits(&mut flash, &mut sparks, write_alpha);
                let bytes = read(&legacy);
                if let Some(reference) = &legacy_bytes {
                    assert_eq!(&bytes, reference);
                } else {
                    legacy_bytes = Some(bytes);
                }
            }
        }
        println!("Opaque SDR legacy/layer draw: byte-identical on black and white; PASS");
        std::process::exit(0);
    });
}
