//! Adapted from Phira-Pro/Phira-Pro commit
//! 3572792895ed4bff00b8cfe32860a74b5be70552, prpr/src/core/block_mask.rs.
//! CPU equivalent of the native mask, EdgeMask and GlowMask passes.
//! Bit rows keep the nine-tap dilation inexpensive without any offscreen FBOs.
use super::Zone;
use once_cell::sync::Lazy;
use std::collections::HashMap;

#[cfg(any(target_os = "windows", target_os = "ios"))]
static MASK_WORKERS: Lazy<Option<rayon::ThreadPool>> = Lazy::new(|| {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(2));
    (threads > 1)
        .then(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|n| format!("block-mask-{n}"))
                .build()
                .ok()
        })
        .flatten()
});

// Row ownership is disjoint. Workers read only the completed Compose plane;
// every GL call, texture upload and input evaluation stays on the main thread.
fn warp_rows(rgba: &mut [u8], active: &mut [u64], width: usize, stride: usize, apply: impl Fn((usize, (&mut [u8], &mut [u64]))) + Sync + Send) {
    #[cfg(any(target_os = "windows", target_os = "ios"))]
    if rgba.len() >= 400_000 {
        if let Some(pool) = &*MASK_WORKERS {
            use rayon::prelude::*;
            pool.install(|| {
                rgba.par_chunks_exact_mut(width * 4)
                    .zip(active.par_chunks_exact_mut(stride))
                    .enumerate()
                    .for_each(&apply)
            });
            return;
        }
    }
    rgba.chunks_exact_mut(width * 4)
        .zip(active.chunks_exact_mut(stride))
        .enumerate()
        .for_each(apply);
}

fn prefix_rows(plane: &mut [u8], diff: &[i32], width: usize, curve: Option<(&[u8; 256], i32)>) {
    let apply = |(dst, counts): (&mut [u8], &[i32])| {
        let mut sum = 0_i32;
        if let Some((curve, end)) = curve {
            for (pixel, count) in dst.iter_mut().zip(counts) {
                sum += count;
                *pixel = curve[sum.clamp(0, end) as usize];
            }
        } else {
            for (pixel, count) in dst.iter_mut().zip(counts) {
                sum += count;
                *pixel = sum.clamp(0, 255) as u8;
            }
        }
    };
    #[cfg(any(target_os = "windows", target_os = "ios"))]
    if plane.len() >= 100_000 {
        if let Some(pool) = &*MASK_WORKERS {
            use rayon::prelude::*;
            pool.install(|| plane.par_chunks_exact_mut(width).zip(diff.par_chunks_exact(width + 1)).for_each(&apply));
            return;
        }
    }
    plane.chunks_exact_mut(width).zip(diff.chunks_exact(width + 1)).for_each(apply);
}

static DISPLACE: Lazy<image::RgbImage> = Lazy::new(|| {
    let source = image::load_from_memory(include_bytes!("../../assets/blockarea/BlockNoise1.png"))
        .unwrap()
        .to_rgb8();
    image::imageops::flip_vertical(&source)
});

#[derive(Default)]
pub(super) struct Masks {
    pub rgba: Vec<u8>,
    /// Ready-only normal R, postprocessed subtract G, disabled compose B, zero A.
    pub aux_rgba: Vec<u8>,
    pub raw_disabled_green: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub revision: u64,
    pub aux_revision: u64,
    active: Vec<u64>,
    ping: Vec<u64>,
    pong: Vec<u64>,
    last_dim: (usize, usize, f32),
    last_zones: Vec<Zone>,
    last_time: Option<f32>,
    layers: [Vec<u8>; 6],
    ready_green: Vec<u8>,
    gray_ping: Vec<u8>,
    gray_pong: Vec<u8>,
    gray_horizontal: Vec<u8>,
    warp_x: Vec<(f32, usize, usize)>,
    warp_y: Vec<(f32, usize)>,
    enabled_compose: Vec<u8>,
    uniform_compose: Option<u8>,
    base_rgba: Vec<u8>,
    coverage_diff: [Vec<i32>; 8],
    blend_steps: HashMap<u32, Option<u8>>,
    source_bounds: Option<(usize, usize, usize, usize)>,
    group_index: HashMap<[u32; 5], usize>,
    groups: Vec<(Zone, [i32; 8])>,
}

impl Masks {
    pub fn render_displaced(&mut self, width: usize, height: usize, aspect: f32, zones: &[Zone], time: f32) {
        // Refine Compose to the existing EffectRT grid: half-sized boundary
        // cells without larger effect textures, more shader work or narrower
        // edge/glow rings. Native geometry and displacement math stay intact.
        let (bw, bh) = ((width / 8).max(1) * 2, (height / 8).max(1) * 2);
        let (ew, eh) = (bw, bh);
        let same_zones = self.last_zones.len() == zones.len() && self.last_zones.iter().zip(zones).all(|(a, b)| a.same_mask(b));
        if self.last_dim == (ew, eh, aspect) && same_zones && (self.last_time == Some(time) || self.uniform_compose.is_some()) {
            return;
        }
        if self.last_dim != (ew, eh, aspect) || !same_zones {
            self.last_dim = (ew, eh, aspect);
            self.last_zones.clear();
            self.last_zones.extend_from_slice(zones);
            for layer in &mut self.layers {
                layer.resize(bw * bh, 0);
                layer.fill(0);
            }
            self.raw_disabled_green.resize(bw * bh, 0);
            self.raw_disabled_green.fill(0);
            self.ready_green.resize(bw * bh, 0);
            self.ready_green.fill(0);
            if self.blend_steps.len() > 512 {
                self.blend_steps.clear();
            }
            let mut used = [false; 8];
            let mut additive = [true; 8];
            let mut same_opacity = [true; 8];
            let mut first_opacity = [None; 8];
            for z in zones {
                for (channel, opacity) in contributions(z).into_iter().flatten() {
                    used[channel] = true;
                    if let Some(first) = first_opacity[channel] {
                        same_opacity[channel] &= first == opacity.to_bits();
                    } else {
                        first_opacity[channel] = Some(opacity.to_bits());
                    }
                    let step = *self.blend_steps.entry(opacity.to_bits()).or_insert_with(|| blend_step(opacity));
                    additive[channel] &= step.is_some();
                }
            }
            // Identical opacities need only a count and their reachable R8
            // sequence, including .1's half-integer rounding. Mixed opacities
            // use weighted sums only when every possible R8 input was proven.
            let fast: [bool; 8] = std::array::from_fn(|c| used[c] && (same_opacity[c] || additive[c]));
            let mut curves = [[0_u8; 256]; 8];
            let mut curve_end = [0; 8];
            for c in 0..8 {
                if !used[c] || !same_opacity[c] {
                    continue;
                }
                let opacity = f32::from_bits(first_opacity[c].unwrap());
                for n in 1..256 {
                    let value = unorm(curves[c][n - 1] as f32 / 255. + opacity);
                    if value == curves[c][n - 1] {
                        break;
                    }
                    curves[c][n] = value;
                    curve_end[c] = n;
                    if value == 255 {
                        break;
                    }
                }
            }
            for channel in 0..8 {
                if fast[channel] {
                    self.coverage_diff[channel].resize((bw + 1) * bh, 0);
                    self.coverage_diff[channel].fill(0);
                }
            }
            self.group_index.clear();
            self.groups.clear();
            // The six official cameras capture enabled N/S, disabled N/S
            // (including ready), and ready-only N/S. BlockSprite blends
            // SrcAlpha, One; each subtract sprite has alpha .1.
            for z in zones {
                let mut weights = [0_i32; 8];
                let mut slow = false;
                for (channel, opacity) in contributions(z).into_iter().flatten() {
                    if fast[channel] {
                        weights[channel] += if same_opacity[channel] {
                            1
                        } else {
                            self.blend_steps[&opacity.to_bits()].unwrap() as i32
                        };
                    } else {
                        slow = true;
                    }
                }
                if weights != [0; 8] {
                    let key = geometry_key(z);
                    let group = *self.group_index.entry(key).or_insert_with(|| {
                        self.groups.push((z.clone(), [0; 8]));
                        self.groups.len() - 1
                    });
                    for c in 0..8 {
                        self.groups[group].1[c] += weights[c];
                    }
                }
                if !slow {
                    continue;
                }
                let write = |y: usize, first: usize, last: usize| {
                    for (channel, opacity) in contributions(z).into_iter().flatten() {
                        if !fast[channel] {
                            // Half-integer blends can round differently depending
                            // on the previous R8 value. Preserve source ordering.
                            let plane = match channel {
                                6 => &mut self.raw_disabled_green,
                                7 => &mut self.ready_green,
                                _ => &mut self.layers[channel],
                            };
                            for pixel in &mut plane[y * bw + first..y * bw + last] {
                                *pixel = unorm(*pixel as f32 / 255. + opacity);
                            }
                        }
                    }
                };
                raster_rows(bw, bh, aspect, z, write);
            }
            // Merge equal poses before visiting their rows. Source order is
            // irrelevant only for the proven integer/count channels above.
            for (z, weights) in &self.groups {
                let write = |y: usize, first: usize, last: usize| {
                    for c in 0..8 {
                        if weights[c] == 0 {
                            continue;
                        }
                        self.coverage_diff[c][y * (bw + 1) + first] += weights[c];
                        self.coverage_diff[c][y * (bw + 1) + last] -= weights[c];
                    }
                };
                raster_rows(bw, bh, aspect, z, write);
            }
            // Prefix sums make heavily overlapping active rectangles cost
            // O(rectangles * rows + pixels), rather than O(sum of their areas).
            // Retain the exact R8 quantization of every native additive blend.
            for channel in 0..8 {
                if !fast[channel] {
                    continue;
                }
                let plane = match channel {
                    6 => &mut self.raw_disabled_green,
                    7 => &mut self.ready_green,
                    _ => &mut self.layers[channel],
                };
                prefix_rows(plane, &self.coverage_diff[channel], bw, same_opacity[channel].then_some((&curves[channel], curve_end[channel] as i32)));
            }
            self.enabled_compose.resize(bw * bh, 0);
            self.base_rgba.resize(bw * bh * 4, 0);
            self.base_rgba.fill(0);
            self.aux_rgba.resize(bw * bh * 4, 0);
            self.aux_rgba.fill(0);
            let mut bounds = (bw, bh, 0, 0);
            let has_disabled = used[2] || used[3] || used[6];
            let has_ready_subtract = used[5] || used[7];
            // R8 samples in the native [.09,.12) window are exactly bytes
            // 23..=30. This independent byte loop can vectorize; no floating
            // conversion or per-pixel support reduction blocks it.
            for ((dst, &normal), &subtract) in self.enabled_compose.iter_mut().zip(&self.layers[0]).zip(&self.layers[1]) {
                *dst = normal.abs_diff(if (23..=30).contains(&subtract) { 255 } else { 0 });
            }
            for (y, row) in self.enabled_compose.chunks_exact(bw).enumerate() {
                if let Some(first) = row.iter().position(|&p| p != 0) {
                    let last = row.iter().rposition(|&p| p != 0).unwrap();
                    bounds.0 = bounds.0.min(first);
                    bounds.1 = bounds.1.min(y);
                    bounds.2 = bounds.2.max(last + 1);
                    bounds.3 = y + 1;
                }
            }
            // Active-only frames don't sample Disabled/Ready masks. Avoid
            // rewriting their already-zero RGBA planes on the common path.
            if has_disabled || used[4] || has_ready_subtract {
                for i in 0..bw * bh {
                    let disabled = if !has_disabled || (self.layers[2][i] == 0 && self.layers[3][i] == 0 && self.raw_disabled_green[i] == 0) {
                        0
                    } else {
                        let (sr, sg) = subtract_disabled(self.layers[3][i], self.raw_disabled_green[i]);
                        unorm((sr * sg - self.layers[2][i] as f32 / 255.).abs())
                    };
                    let ready_s = if !has_ready_subtract || self.ready_green[i] == 0 {
                        0
                    } else {
                        unorm(subtract_disabled(self.layers[5][i], self.ready_green[i]).1)
                    };
                    self.base_rgba[i * 4 + 3] = disabled;
                    self.aux_rgba[i * 4..i * 4 + 3].copy_from_slice(&[self.layers[4][i], ready_s, disabled]);
                }
            }
            self.source_bounds = (bounds.0 < bounds.2 && bounds.1 < bounds.3).then_some(bounds);
            self.uniform_compose = self
                .enabled_compose
                .first()
                .copied()
                .filter(|v| self.enabled_compose.iter().all(|p| p == v));
            self.aux_revision = self.aux_revision.wrapping_add(1);
        }
        self.render_effect(bw, bh, time);
    }

    fn render_effect(&mut self, bw: usize, bh: usize, time: f32) {
        let (ew, eh) = (bw, bh);
        self.width = ew;
        self.height = eh;
        // Only Compose/Edge/Glow evolve with noise time. Ready/Disabled camera
        // channels stay unchanged until geometry/phase/opacity changes.
        self.rgba.clone_from(&self.base_rgba);
        let stride = ew.div_ceil(64);
        self.active.resize(stride * eh, 0);
        self.active.fill(0);
        // Both native displacement samples share their Y coordinate. Compute
        // mirrored texture indices per row/column, rather than running four
        // floating-point remainders and image lookups for every mask pixel.
        let texture = &*DISPLACE;
        let pixels = texture.as_raw();
        let texture_stride = texture.width() as usize * 3;
        let d = 0.70703125_f32;
        let dt = d * (time / 20. * 2.59);
        self.warp_x.clear();
        self.warp_y.clear();
        if self.uniform_compose.is_none() {
            self.warp_x.extend((0..bw).map(|x| {
                let u = (x as f32 + 0.5) / bw as f32;
                (u, noise_index(dt + u * 2.13, texture.width()) as usize * 3, noise_index(-dt + u * 2.13, texture.width()) as usize * 3)
            }));
            self.warp_y.extend((0..bh).map(|y| {
                let v = (y as f32 + 0.5) / bh as f32;
                (v, noise_index(dt + v * 1.02, texture.height()) as usize * texture_stride)
            }));
        }
        static CENTERED_NOISE: Lazy<[f32; 256]> = Lazy::new(|| std::array::from_fn(|value| medium(medium(value as f32 / 255.) - 0.5)));
        let centered = &*CENTERED_NOISE;
        // Both centered noise channels lie in [-.5,.5]. The native normalized
        // direction therefore displaces UV by at most .070704 per axis. A
        // conservative .072 envelope skips empty pixels with identical samples.
        let pad_x = (bw as f32 * 0.072).ceil() as usize + 1;
        let pad_y = (bh as f32 * 0.072).ceil() as usize + 1;
        let (x0, y0, x1, y1) = self
            .source_bounds
            .map(|(x0, y0, x1, y1)| (x0.saturating_sub(pad_x), y0.saturating_sub(pad_y), (x1 + pad_x).min(bw), (y1 + pad_y).min(bh)))
            .unwrap_or((0, 0, 0, 0));
        let uniform = self.uniform_compose;
        let warp_x = &self.warp_x;
        let warp_y = &self.warp_y;
        let compose = &self.enabled_compose;
        warp_rows(&mut self.rgba, &mut self.active, bw, stride, |(y, (rgba, active))| {
            if y < y0 || y >= y1 {
                return;
            }
            for x in x0..x1 {
                let mask = if let Some(value) = uniform {
                    value
                } else {
                    let (u, xa, xb) = warp_x[x];
                    let (v, row) = warp_y[y];
                    let a = centered[pixels[row + xa] as usize];
                    let b = centered[pixels[row + xb] as usize];
                    let duv = [(d * a + b * -d) * 0.1 + u, (d * a + b * d) * 0.1 + v];
                    // The clamped values are nonnegative; integer truncation
                    // already computes floor. Avoid two scalar floor calls
                    // per pixel without changing point-sampled texel indices.
                    let sx = (duv[0] * bw as f32).clamp(0., (bw - 1) as f32) as usize;
                    let sy = (duv[1] * bh as f32).clamp(0., (bh - 1) as f32) as usize;
                    compose[sy * bw + sx]
                };
                rgba[x * 4] = mask;
                if mask != 0 {
                    active[x / 64] |= 1 << (x % 64);
                }
            }
        });
        self.render_rings();
        self.last_time = Some(time);
        self.revision = self.revision.wrapping_add(1);
    }

    fn render_rings(&mut self) {
        let (width, height) = (self.width, self.height);
        if self.rgba.chunks_exact(4).any(|p| p[0] != 0 && p[0] != 255) {
            self.render_gray_rings();
            return;
        }
        let stride = width.div_ceil(64);
        self.ping.clone_from(&self.active);
        self.pong.resize(self.active.len(), 0);
        for (pass, weight) in glow_weights().into_iter().enumerate() {
            if weight < 0.01 {
                break;
            }
            dilate(&self.ping, &mut self.pong, width, height);
            for y in 0..height {
                for word in 0..stride {
                    let i = y * stride + word;
                    let mut ring = self.pong[i] & !self.ping[i];
                    while ring != 0 {
                        let bit = ring.trailing_zeros() as usize;
                        let x = word * 64 + bit;
                        if x < width {
                            let dst = (y * width + x) * 4;
                            if pass == 0 {
                                self.rgba[dst + 1] = 255;
                            }
                            self.rgba[dst + 2] = unorm(weight);
                        }
                        ring &= ring - 1;
                    }
                }
            }
            std::mem::swap(&mut self.ping, &mut self.pong);
        }
    }

    fn render_gray_rings(&mut self) {
        let (w, h) = (self.width, self.height);
        self.gray_ping.resize(w * h, 0);
        self.gray_pong.resize(w * h, 0);
        self.gray_horizontal.resize(w * h, 0);
        for (i, p) in self.rgba.chunks_exact(4).enumerate() {
            self.gray_ping[i] = p[0];
        }
        for (pass, weight) in glow_weights().into_iter().enumerate() {
            if weight < 0.01 {
                break;
            }
            // A 3x3 maximum is exactly two separable maxima. Keep R8 values
            // throughout; this reduces nine reads per pixel to six and lets
            // the contiguous horizontal pass vectorize on desktop and ARM.
            for (src, dst) in self.gray_ping.chunks_exact(w).zip(self.gray_horizontal.chunks_exact_mut(w)) {
                dst[0] = src[0].max(src[1.min(w - 1)]);
                if w > 2 {
                    for (out, triple) in dst[1..w - 1].iter_mut().zip(src.windows(3)) {
                        *out = triple[0].max(triple[1]).max(triple[2]);
                    }
                }
                dst[w - 1] = src[w - 1].max(src[w.saturating_sub(2)]);
            }
            for y in 0..h {
                let above = y.saturating_sub(1) * w;
                let below = (y + 1).min(h - 1) * w;
                for x in 0..w {
                    let i = y * w + x;
                    let maximum = self.gray_horizontal[above + x]
                        .max(self.gray_horizontal[i])
                        .max(self.gray_horizontal[below + x]);
                    self.gray_pong[i] = maximum;
                    let delta = maximum - self.gray_ping[i];
                    if pass == 0 {
                        self.rgba[i * 4 + 1] = delta;
                    }
                    // No change to the quantized glow when this pass adds zero.
                    if delta == 0 || self.rgba[i * 4] == 255 {
                        continue;
                    }
                    let outside = 1. - self.rgba[i * 4] as f32 / 255.;
                    self.rgba[i * 4 + 2] = unorm(weight * (outside * (delta as f32 / 255.)) + self.rgba[i * 4 + 2] as f32 / 255.);
                }
            }
            std::mem::swap(&mut self.gray_ping, &mut self.gray_pong);
        }
    }
}

fn glow_weights() -> [f32; 6] {
    static WEIGHTS: Lazy<[f32; 6]> = Lazy::new(|| {
        let sum: f32 = (1..=6).map(|k| (k as f32).powf(2.65)).sum();
        std::array::from_fn(|pass| ((6 - pass) as f32).powf(2.65) / sum)
    });
    *WEIGHTS
}

fn unorm(v: f32) -> u8 {
    let scaled = v.clamp(0., 1.) * 255.;
    let whole = scaled as u8;
    // Nonnegative R8 round-to-nearest, preserving exact half ties without a
    // scalar roundf call or the precision loss of adding .5 before truncation.
    whole + u8::from(scaled - whole as f32 >= 0.5)
}

fn subtract_disabled(red: u8, green: u8) -> (f32, f32) {
    // Red affects this shader only through the enabled threshold's 0/1
    // result. All possible RG8 inputs therefore fit an exact 1 KiB table.
    // Preserve the two native intermediate roundings, including green's use
    // of the unquantized red expression before its own R8 conversion.
    static TABLE: Lazy<[[[u8; 2]; 256]; 2]> = Lazy::new(|| {
        std::array::from_fn(|enabled| {
            std::array::from_fn(|green| {
                let g = green as f32 / 255.;
                let t = ((g - 0.2) * -10.).clamp(0., 1.);
                let r = enabled as f32 + t * t * (3. - 2. * t);
                [unorm(r), unorm(g * r * 10.)]
            })
        })
    });
    let [r, g] = TABLE[usize::from((23..=30).contains(&red))][green as usize];
    (r as f32 / 255., g as f32 / 255.)
}

fn medium(value: f32) -> f32 {
    // The normalized noise/direction intermediates are zero or normal f16
    // numbers. Round ten fraction bits with ties-to-even; no heap or new dep.
    let bits = value.to_bits();
    f32::from_bits((bits + 0xfff + ((bits >> 13) & 1)) & !0x1fff)
}

fn noise_index(v: f32, size: u32) -> u32 {
    let v = v.rem_euclid(2.);
    let v = if v > 1. { 2. - v } else { v };
    (v * size as f32).floor().clamp(0., (size - 1) as f32) as u32
}

fn geometry_key(zone: &Zone) -> [u32; 5] {
    [
        zone.center.x.to_bits(),
        zone.center.y.to_bits(),
        zone.half.x.to_bits(),
        zone.half.y.to_bits(),
        zone.angle.to_bits(),
    ]
}

fn contributions(z: &Zone) -> [Option<(usize, f32)>; 4] {
    let layer = if z.active { usize::from(z.invert) } else { 2 + usize::from(z.invert) };
    let opacity = if z.invert { 0.1 } else { z.opacity };
    [
        Some((layer, opacity)),
        (z.invert && !z.active).then_some((6, 0.1 * z.opacity)),
        z.ready.then_some((4 + usize::from(z.invert), opacity)),
        (z.ready && z.invert).then_some((7, 0.1 * z.opacity)),
    ]
}

fn blend_step(opacity: f32) -> Option<u8> {
    let step = unorm(opacity);
    (0..=255_u8)
        .all(|previous| unorm(previous as f32 / 255. + opacity) == previous.saturating_add(step))
        .then_some(step)
}

pub(super) fn raster_rows(width: usize, height: usize, aspect: f32, zone: &Zone, mut write: impl FnMut(usize, usize, usize)) {
    if zone.half.x <= 0. || zone.half.y <= 0. {
        return;
    }
    let (s, c) = zone.angle.sin_cos();
    let y_half = s.abs() * zone.half.x + c.abs() * zone.half.y;
    let start = (((zone.center.y - y_half) * aspect + 1.) * height as f32 * 0.5 - 0.5)
        .ceil()
        .clamp(0., height as f32) as usize;
    let end = ((((zone.center.y + y_half) * aspect + 1.) * height as f32 * 0.5 - 0.5).floor() + 1.).clamp(0., height as f32) as usize;
    for y in start..end {
        let dy = ((y as f32 + 0.5) * 2. / height as f32 - 1.) / aspect - zone.center.y;
        let (mut lo, mut hi) = (-1.0_f32, 1.0_f32);
        for (a, b, half) in [(c, s * dy, zone.half.x), (-s, c * dy, zone.half.y)] {
            if a.abs() < 1e-7 {
                if b.abs() > half {
                    hi = lo - 1.;
                    break;
                }
            } else {
                let a0 = (-half - b) / a + zone.center.x;
                let a1 = (half - b) / a + zone.center.x;
                lo = lo.max(a0.min(a1));
                hi = hi.min(a0.max(a1));
            }
        }
        if lo > hi {
            continue;
        }
        let first = ((lo + 1.) * width as f32 * 0.5 - 0.5).ceil().clamp(0., width as f32) as usize;
        let last = (((hi + 1.) * width as f32 * 0.5 - 0.5).floor() + 1.).clamp(0., width as f32) as usize;
        write(y, first, last);
    }
}

fn dilate(source: &[u64], dest: &mut [u64], width: usize, height: usize) {
    let stride = width.div_ceil(64);
    let last_mask = u64::MAX >> ((64 - width % 64) % 64);
    for y in 0..height {
        for x in 0..stride {
            let mut value = 0;
            for row in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                let idx = row * stride + x;
                let mid = source[idx];
                let left = if x > 0 { source[idx - 1] >> 63 } else { 0 };
                let right = if x + 1 < stride { source[idx + 1] << 63 } else { 0 };
                value |= mid | (mid << 1) | left | (mid >> 1) | right;
            }
            dest[y * stride + x] = if x + 1 == stride { value & last_mask } else { value };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Vector;

    fn zone(active: bool, invert: bool) -> Zone {
        Zone {
            center: Vector::new(0., 0.),
            half: Vector::new(0.5, 0.5),
            angle: 0.,
            invert,
            active,
            ready: false,
            opacity: 1.,
        }
    }

    #[test]
    fn native_subtract_window_excludes_two_overlapping_subtract_sprites() {
        let mut masks = Masks::default();
        let z = zone(true, true);
        masks.render_displaced(320, 192, 5. / 3., &[z], 1.);
        assert!(masks.rgba.chunks_exact(4).any(|p| p[0] == 255));
        masks.render_displaced(320, 192, 5. / 3., &[z, z], 1.);
        assert!(masks.rgba.chunks_exact(4).all(|p| p[..3] == [0; 3]));
    }

    #[test]
    fn ready_retains_disabled_coverage_and_fractional_fade() {
        let mut masks = Masks::default();
        let mut z = zone(false, false);
        z.ready = true;
        z.opacity = 0.5;
        masks.render_displaced(320, 192, 5. / 3., &[z], 1.);
        assert!(masks.rgba.chunks_exact(4).any(|p| p[3] == 128));
        assert!(masks.aux_rgba.chunks_exact(4).any(|p| p[..3] == [128, 0, 128]));
        assert!(masks.rgba.chunks_exact(4).all(|p| p[..3] == [0; 3]));
    }

    #[test]
    fn refined_grid_cache_handles_pause_resize_and_backwards_seek() {
        let mut masks = Masks::default();
        let zones = [zone(true, false)];
        masks.render_displaced(320, 192, 5. / 3., &zones, 1.);
        assert_eq!((masks.width, masks.height), (80, 48));
        let pixels = masks.rgba.clone();
        let revision = masks.revision;
        masks.render_displaced(320, 192, 5. / 3., &zones, 1.);
        assert_eq!(masks.revision, revision);
        masks.render_displaced(320, 192, 5. / 3., &zones, 0.);
        masks.render_displaced(320, 192, 5. / 3., &zones, 1.);
        assert_eq!(masks.rgba, pixels);
        masks.render_displaced(192, 320, 3. / 5., &zones, 1.);
        assert_eq!((masks.width, masks.height), (48, 80));
        assert!(masks.revision > revision);
    }

    #[test]
    fn active_and_disabled_layers_survive_overlapping_geometry() {
        let mut masks = Masks::default();
        masks.render_displaced(320, 192, 5. / 3., &[zone(true, false), zone(false, false)], 1.);
        assert!(masks.rgba.chunks_exact(4).any(|p| p[0] != 0 && p[3] != 0));
    }

    #[test]
    fn half_precision_and_mirrored_noise_addressing_are_stable() {
        assert_eq!(medium(0.70710677), 0.70703125);
        assert_eq!(noise_index(-0.25, 16), 4);
        assert_eq!(noise_index(1.25, 16), 12);
        assert_eq!(noise_index(2.25, 16), 4);
    }
}
