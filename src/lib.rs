//! Grey-scale random walk on a 2D image or 3D volume, for the browser.
//!
//! Same physics as `src/greywalk/fastwalk.py`: a walker at voxel i tries a
//! neighbour j and moves with probability p_ij = 2 p_i p_j / (p_i + p_j),
//! otherwise it waits. Edges mirror (as pytrax does) so any uploaded data
//! works, and displacement is tracked unwrapped.
//!
//! The volume is stored as one byte per voxel. Jump probability is a 256-entry
//! lookup on the grey value, so there is no second array and changing the
//! mapping is instant.
//!
//! No wasm-bindgen: plain C exports, JS reads the buffers out of wasm memory.

use std::cell::RefCell;
use std::io::Cursor;

// ponytail: 64M voxels (64 MB here, ~3x that while a 16-bit TIFF is decoding).
// Bigger volumes are refused; downsample on load if that ever matters.
const MAX_VOXELS: usize = 64 << 20;

#[derive(Default)]
struct Sim {
    dims: [i32; 3],
    grey: Vec<u8>,
    lut: Vec<f32>,
    hist: Vec<u32>,
    /// Glow and RGBA frame for the slice being viewed, sized to its plane (see `plane`).
    glow: Vec<f32>,
    frame: Vec<u8>,
    /// The axis the slice is cut across: 0 gives a y-z plane, 1 an x-z plane, 2 an x-y plane.
    axis: usize,
    slice: i32,
    depth: i32,
    /// Unwrapped walker positions, where they started, and their RNG streams.
    pos: Vec<[i32; 3]>,
    start: Vec<[i32; 3]>,
    rng: Vec<u64>,
    /// Walker positions inside the volume as flat xyz f32, for the 3D view.
    pts: Vec<f32>,
    t: f64,
    norm: f32,
    /// Mean openness over the whole volume (the porosity of the phase walked through), and the
    /// fraction of voxels that are open at all (where walkers can be). Set by `set_map`.
    eps_mean: f64,
    eps_open: f64,
    /// Flat [t, mean dx^2, mean dy^2, mean dz^2] records.
    rec: Vec<f64>,
    every: u32,
    calls: u32,
    /// Bursts: clouds of walkers released at one point, for the picture. They take the same steps
    /// as the measuring walkers but are kept apart from them, since the measurement needs walkers
    /// spread evenly over the whole volume from the start. See `Burst`.
    bursts: Vec<Burst>,
    /// What the slice view shows: each burst's concentration on the slice, scaled to its own
    /// peak and faded with age, the brightest burst winning.
    shown: Vec<f32>,
    /// How much of the slice is open near each pixel (the open voxels, blurred as the bursts are),
    /// so a burst's concentration can be measured per unit of open space. Empty when stale.
    open_blur: Vec<f32>,
    scratch: Vec<f32>,
}

/// One burst of walkers released at a voxel. `field` is its concentration on the viewed slice,
/// blurred a little and smoothed over frames, with `peak` its largest value.
struct Burst {
    pos: Vec<[i32; 3]>,
    rng: Vec<u64>,
    pts: Vec<f32>,
    age: u32,
    life: u32,
    field: Vec<f32>,
    peak: f32,
    /// The part of the slice the burst covers, [u0, v0, u1, v1], where its contours are traced.
    bbox: [i32; 4],
}

impl Burst {
    /// 1 until the last fifth of its life, then down to 0.
    fn fade(&self) -> f32 {
        let f = self.age as f32 / self.life.max(1) as f32;
        ((1.0 - f) / 0.2).clamp(0.0, 1.0)
    }
}

fn splitmix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[inline(always)]
fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    // xorshift64*: the multiply scrambles the weak low bits of plain xorshift.
    s.wrapping_mul(0x2545F4914F6CDD1D)
}

#[inline(always)]
fn mirror(v: i32, n: i32) -> i32 {
    let m = v.rem_euclid(2 * n);
    if m >= n { 2 * n - 1 - m } else { m }
}

/// Separable Gaussian blur of `src` into `dst` over the box [u0, v0, u1, v1] of a pw x ph plane,
/// reading only inside the box (outside it the source is taken as zero). `tmp` is scratch.
fn blur(src: &[f32], tmp: &mut [f32], dst: &mut [f32], pw: i32, _ph: i32, kern: &[f32], bx: [i32; 4]) {
    let rad = (kern.len() / 2) as i32;
    let [u0, v0, u1, v1] = bx;
    for v in v0..=v1 {
        for u in u0..=u1 {
            let mut acc = 0.0;
            for (t, &kw) in kern.iter().enumerate() {
                let uu = u + t as i32 - rad;
                if uu >= u0 && uu <= u1 {
                    acc += kw * src[(v * pw + uu) as usize];
                }
            }
            tmp[(v * pw + u) as usize] = acc;
        }
    }
    for v in v0..=v1 {
        for u in u0..=u1 {
            let mut acc = 0.0;
            for (t, &kw) in kern.iter().enumerate() {
                let vv = v + t as i32 - rad;
                if vv >= v0 && vv <= v1 {
                    acc += kw * tmp[(vv * pw + u) as usize];
                }
            }
            dst[(v * pw + u) as usize] = acc;
        }
    }
}

impl Sim {
    fn nd(&self) -> usize {
        if self.dims[2] > 1 { 3 } else { 2 }
    }

    /// The volume axes running across (u) and down (v) the viewed slice.
    fn plane(&self) -> (usize, usize) {
        match self.axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        }
    }

    fn plane_size(&self) -> (i32, i32) {
        let (u, v) = self.plane();
        (self.dims[u], self.dims[v])
    }

    fn set_volume(&mut self, w: i32, h: i32, d: i32) -> *mut u8 {
        if w <= 0 || h <= 0 || d <= 0 || (w as usize) * (h as usize) * (d as usize) > MAX_VOXELS {
            return std::ptr::null_mut();
        }
        let px = (w * h) as usize;
        *self = Sim {
            dims: [w, h, d],
            grey: vec![0; px * d as usize],
            lut: vec![0.0; 256],
            glow: vec![0.0; px],
            frame: vec![0; 4 * px],
            axis: 2,
            slice: d / 2,
            depth: if d > 1 { 2 } else { 0 },
            ..Sim::default()
        };
        self.grey.as_mut_ptr()
    }

    /// Multi-page TIFF (8 or 16-bit grey) -> volume, stretched to 0..255.
    /// Returns 0 ok, 1 unreadable, 2 too big, 3 unsupported pixel type.
    fn load_tiff(&mut self, bytes: &[u8]) -> i32 {
        use tiff::decoder::{Decoder, DecodingResult, Limits};
        let Ok(dec) = Decoder::new(Cursor::new(bytes)) else { return 1 };
        let mut dec = dec.with_limits(Limits::unlimited());
        let mut vox: Vec<u16> = Vec::new();
        let (mut w, mut h, mut d) = (0u32, 0u32, 0i32);
        loop {
            let Ok((pw, ph)) = dec.dimensions() else { return 1 };
            if d == 0 {
                (w, h) = (pw, ph);
            } else if (pw, ph) != (w, h) {
                return 1;
            }
            let px = w as usize * h as usize;
            if px == 0 {
                return 1;
            }
            if vox.len() + px > MAX_VOXELS {
                return 2;
            }
            // Multi-channel pages: keep the first channel.
            match dec.read_image() {
                Ok(DecodingResult::U8(v)) if v.len() >= px => {
                    vox.extend(v.iter().step_by(v.len() / px).take(px).map(|&x| x as u16))
                }
                Ok(DecodingResult::U16(v)) if v.len() >= px => {
                    vox.extend(v.iter().step_by(v.len() / px).take(px))
                }
                Ok(_) => return 3,
                Err(_) => return 1,
            }
            d += 1;
            if !dec.more_images() {
                break;
            }
            if dec.next_image().is_err() {
                return 1;
            }
        }
        let lo = *vox.iter().min().unwrap() as u32;
        let span = (*vox.iter().max().unwrap() as u32 - lo).max(1);
        if self.set_volume(w as i32, h as i32, d).is_null() {
            return 2;
        }
        for (g, &v) in self.grey.iter_mut().zip(&vox) {
            *g = ((v as u32 - lo) * 255 / span) as u8;
        }
        0
    }

    /// Demo volume: soft-edged ellipsoids, flattened in z so that going
    /// through the stack is slower than going along it.
    fn demo(&mut self, n: i32, seed: u64) {
        self.set_volume(n, n, n);
        self.grey.fill(20);
        let mut s = splitmix(seed) | 1;
        let mut rnd = |lo: f32, hi: f32| lo + (hi - lo) * ((xorshift(&mut s) >> 40) as f32 / 16777216.0);
        let nf = n as f32;
        for _ in 0..700 {
            let c = [rnd(0.0, nf), rnd(0.0, nf), rnd(0.0, nf)];
            let rxy = rnd(0.06, 0.14) * nf;
            let r = [rxy, rxy, 0.45 * rxy];
            let lo = |k: usize| ((c[k] - r[k]).floor() as i32).max(0);
            let hi = |k: usize| ((c[k] + r[k]).ceil() as i32).min(n - 1);
            for z in lo(2)..=hi(2) {
                for y in lo(1)..=hi(1) {
                    for x in lo(0)..=hi(0) {
                        let q = [x, y, z];
                        let dist = (0..3).map(|k| ((q[k] as f32 - c[k]) / r[k]).powi(2)).sum::<f32>().sqrt();
                        // Solid inside 0.6 of the radius, fading to nothing at the edge.
                        let v = (235.0 * ((1.0 - dist) / 0.4).clamp(0.0, 1.0)) as u8;
                        let g = &mut self.grey[((z * n + y) * n + x) as usize];
                        *g = (*g).max(v);
                    }
                }
            }
        }
    }

    fn histogram(&mut self) -> *const u32 {
        if self.hist.is_empty() {
            self.hist = vec![0; 256];
            for &g in &self.grey {
                self.hist[g as usize] += 1;
            }
        }
        self.hist.as_ptr()
    }

    /// Grey -> porosity -> jump probability. Dark = pore unless `invert`.
    /// Returns the mean porosity.
    fn set_map(&mut self, lo: f32, hi: f32, alpha: f32, invert: bool) -> f32 {
        self.histogram();
        let span = (hi - lo).max(1.0);
        let (mut sum, mut open) = (0.0f64, 0.0f64);
        for g in 0..256 {
            let mut e = ((hi - g as f32) / span).clamp(0.0, 1.0);
            if invert {
                e = 1.0 - e;
            }
            sum += e as f64 * self.hist[g] as f64;
            if e > 0.0 {
                open += self.hist[g] as f64;
            }
            self.lut[g] = e.powf(alpha);
        }
        let n = self.grey.len().max(1) as f64;
        (self.eps_mean, self.eps_open) = (sum / n, open / n);
        self.open_blur.clear();
        self.eps_mean as f32
    }

    /// Tortuosity factor along axis k, as in D_eff = D eps / tau.
    ///
    /// Walkers spread evenly over every open voxel, however open, so the slope of their mean
    /// squared displacement gives the effective diffusivity per open voxel:
    /// D_eff / D = nd * slope * eps_open. Dividing the porosity by that gives the tortuosity factor,
    /// tau = eps_mean / (nd * slope * eps_open). On a black-and-white map the two porosities are the
    /// same and this is the plain 1 / (nd * slope); on a grey map, leaving them out would fold the
    /// part-open voxels' missing pore volume into tau. Infinite when the walkers make no headway.
    fn tau(&self, k: usize) -> f64 {
        let s = self.slope(k);
        if s <= 0.0 || self.eps_open <= 0.0 {
            return f64::INFINITY;
        }
        self.eps_mean / (self.nd() as f64 * s * self.eps_open)
    }

    /// Which slice to show: the axis it is cut across, its position on that axis, and how many
    /// slices either side light up. A 2D image only has the x-y plane.
    fn set_view(&mut self, axis: usize, slice: i32, depth: i32) {
        let axis = if self.dims[2] > 1 { axis.min(2) } else { 2 };
        if axis != self.axis {
            self.axis = axis;
            let (pw, ph) = self.plane_size();
            let px = (pw * ph) as usize;
            self.glow = vec![0.0; px];
            self.frame = vec![0; 4 * px];
        }
        for b in &mut self.bursts {
            b.peak = 0.0;
        }
        self.slice = slice.clamp(0, (self.dims[axis] - 1).max(0));
        self.depth = depth.max(0);
        self.open_blur.clear();
    }

    /// Starts the measurement again from now: time and the displacement records go back to zero.
    fn clear_records(&mut self) {
        self.t = 0.0;
        self.rec.clear();
        self.rec.extend([0.0; 4]);
        self.every = 1;
        self.calls = 0;
    }

    /// Whether enough of the volume is open to place walkers in. Starts are found by trying
    /// random voxels, so under 0.01 % open would take forever, and there is nothing to measure.
    fn enough_open(&mut self) -> bool {
        let n = self.grey.len();
        if n == 0 {
            return false;
        }
        self.histogram();
        let open: u64 = (0..256).filter(|&g| self.lut[g] > 0.0).map(|g| self.hist[g] as u64).sum();
        open * 10_000 >= n as u64
    }

    fn p_at(&self, q: [i32; 3]) -> f32 {
        let [w, h, _] = self.dims;
        self.lut[self.grey[((q[2] * h + q[1]) * w + q[0]) as usize] as usize]
    }

    /// A uniformly random open voxel, drawn from one walker's stream.
    fn random_open(&self, s: &mut u64) -> [i32; 3] {
        let [w, h, _] = self.dims;
        let n = self.grey.len();
        loop {
            let i = (xorshift(s) >> 11) as usize % n;
            let p = [i as i32 % w, (i as i32 / w) % h, i as i32 / (w * h)];
            if self.p_at(p) > 0.0 {
                return p;
            }
        }
    }

    /// After the grey map changes: keep every walker where it is and measure afresh from there.
    /// The symmetric jump rule leaves walkers spread evenly over the open voxels, so a cloud that
    /// has been running is already settled for the new map, as long as the open voxels are the same.
    /// A walker left in a voxel that is now closed could never move and would drag the slope
    /// down, so it is moved to a random open voxel. Returns how many walkers there are (0 if
    /// next to nothing is open now).
    fn rebase(&mut self) -> usize {
        self.clear_records();
        self.glow.fill(0.0);
        if self.pos.is_empty() || !self.enough_open() {
            return 0;
        }
        let dims = self.dims;
        for k in 0..self.pos.len() {
            let q = self.pos[k];
            let here = [mirror(q[0], dims[0]), mirror(q[1], dims[1]), mirror(q[2], dims[2])];
            let q = if self.p_at(here) > 0.0 {
                q
            } else {
                let mut s = self.rng[k];
                let p = self.random_open(&mut s);
                self.rng[k] = s;
                self.pts[3 * k..3 * k + 3].copy_from_slice(&p.map(|v| v as f32));
                p
            };
            self.pos[k] = q;
            self.start[k] = q;
        }
        self.pos.len()
    }

    /// Place walkers uniformly at random on the open voxels, so from the first step the
    /// measurement averages over the whole volume rather than one neighbourhood.
    /// Returns how many were placed (0 if next to nothing is open).
    fn reset(&mut self, nw: usize, seed: u64) -> usize {
        self.pos.clear();
        self.start.clear();
        self.rng.clear();
        self.pts.clear();
        self.glow.fill(0.0);
        self.clear_records();
        if !self.enough_open() {
            return 0;
        }
        for k in 0..nw {
            // One independent stream per walker (see fastwalk.py on why).
            let mut s = splitmix((seed << 32) + k as u64) | 1;
            let q = self.random_open(&mut s);
            self.pos.push(q);
            self.start.push(q);
            self.rng.push(s);
            self.pts.extend(q.map(|v| v as f32));
        }
        nw
    }

    fn step(&mut self, n: u32, fade: f32) {
        let nw = self.pos.len();
        if nw == 0 || n == 0 {
            return;
        }
        for g in &mut self.glow {
            *g *= fade;
        }
        let dims = self.dims;
        let w = dims[0] as usize;
        let stride = [1isize, w as isize, (w * dims[1] as usize) as isize];
        let nd = self.nd();
        let ndirs = 2 * nd as u64;
        let (ax, (ua, va)) = (self.axis, self.plane());
        let pw = dims[ua] as usize;
        let mut sq = [0.0f64; 3];
        for k in 0..nw {
            let (mut q, mut s) = (self.pos[k], self.rng[k]);
            let mut m = [mirror(q[0], dims[0]), mirror(q[1], dims[1]), mirror(q[2], dims[2])];
            let mut i = (0..3).map(|a| m[a] as isize * stride[a]).sum::<isize>();
            let mut pi = self.lut[self.grey[i as usize] as usize];
            for _ in 0..n {
                let r = xorshift(&mut s);
                let dir = ((r >> 32) * ndirs >> 32) as usize; // top 32 bits -> 0..ndirs
                let (a, sign) = (dir >> 1, if dir & 1 == 0 { 1 } else { -1 });
                let nq = q[a] + sign;
                let nm = mirror(nq, dims[a]);
                let j = i + (nm - m[a]) as isize * stride[a];
                let pj = self.lut[self.grey[j as usize] as usize];
                if pi > 0.0 && pj > 0.0 {
                    let u = ((r >> 8) & 0xFFFFFF) as f32 / 16777216.0;
                    if u < 2.0 * pi * pj / (pi + pj) {
                        q[a] = nq;
                        m[a] = nm;
                        i = j;
                        pi = pj;
                    }
                }
                if (m[ax] - self.slice).abs() <= self.depth {
                    self.glow[m[va] as usize * pw + m[ua] as usize] += 1.0;
                }
            }
            self.pos[k] = q;
            self.rng[k] = s;
            for a in 0..3 {
                self.pts[3 * k + a] = m[a] as f32;
                let dq = (q[a] - self.start[k][a]) as f64;
                sq[a] += dq * dq;
            }
        }
        self.t += n as f64;
        // Scales the glow so its slice-wide mean is ~1 whatever the settings.
        let slab = ((2 * self.depth + 1) as f32 / dims[ax] as f32).min(1.0);
        self.norm = (1.0 - fade).max(0.02) * self.glow.len() as f32 / (nw as f32 * n as f32 * slab);
        self.calls += 1;
        if self.calls % self.every == 0 {
            self.rec.extend([self.t, sq[0] / nw as f64, sq[1] / nw as f64, sq[2] / nw as f64]);
            if self.rec.len() >= 4 * 1024 {
                // Long runs: keep every other record and record half as often.
                self.rec = self.rec.chunks(4).step_by(2).flatten().copied().collect();
                self.every *= 2;
            }
        }
    }

    /// Least-squares slope (with intercept) of squared displacement along
    /// axis k over the second half of the run. Free diffusion gives 1 / nd.
    fn slope(&self, k: usize) -> f64 {
        let pts: Vec<(f64, f64)> = self.rec.chunks(4).map(|r| (r[0], r[1 + k.min(2)])).collect();
        let pts = &pts[pts.len() / 2..];
        if pts.len() < 2 {
            return 0.0;
        }
        let n = pts.len() as f64;
        let mt = pts.iter().map(|p| p.0).sum::<f64>() / n;
        let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
        let num: f64 = pts.iter().map(|p| (p.0 - mt) * (p.1 - my)).sum();
        let den: f64 = pts.iter().map(|p| (p.0 - mt) * (p.0 - mt)).sum();
        if den > 0.0 { num / den } else { 0.0 }
    }

    /// The open voxel nearest `q`, looking further out until one is found or `max_r` is reached.
    fn nearest_open(&self, q: [i32; 3], max_r: i32) -> Option<[i32; 3]> {
        let mut r = 4;
        loop {
            if let Some(p) = self.open_within(q, r) {
                return Some(p);
            }
            if r >= max_r {
                return None;
            }
            r = (2 * r).min(max_r);
        }
    }

    /// The open voxel nearest `q` within r voxels along each axis, if any.
    fn open_within(&self, q: [i32; 3], r: i32) -> Option<[i32; 3]> {
        let d = self.dims;
        let rz = if self.nd() == 3 { r } else { 0 };
        let mut best = None;
        let mut bd = i32::MAX;
        for dz in -rz..=rz {
            for dy in -r..=r {
                for dx in -r..=r {
                    let p = [q[0] + dx, q[1] + dy, q[2] + dz];
                    if (0..3).any(|k| p[k] < 0 || p[k] >= d[k]) {
                        continue;
                    }
                    let dd = dx * dx + dy * dy + dz * dz;
                    if dd < bd && self.p_at(p) > 0.3 {
                        bd = dd;
                        best = Some(p);
                    }
                }
            }
        }
        best
    }

    /// Release a burst of `n` walkers at voxel q (or the nearest open voxel). Its life is the
    /// number of steps for the cloud to spread to about a quarter of the smallest side across, in
    /// open space. At most three bursts are kept; a fourth replaces the oldest.
    /// Returns its life in steps, or 0 if there is nothing open near q.
    fn burst(&mut self, q: [i32; 3], n: usize, seed: u64, centre: bool) -> u32 {
        if self.grey.is_empty() {
            return 0;
        }
        let side_max = *self.dims.iter().max().unwrap();
        let q = [0, 1, 2].map(|k| q[k].clamp(0, self.dims[k] - 1));
        // A click looks a little way round for open space; the default burst at the centre further.
        let Some(at) = self.nearest_open(q, if centre { side_max } else { 8 }) else { return 0 };
        let nd = self.nd();
        let side = (0..nd).map(|k| self.dims[k]).min().unwrap() as f64;
        // Per-axis spread sigma^2 = t / nd in open space; the outer contour sits near 2 sigma.
        let reach = if nd == 3 { 0.3 } else { 0.26 } * side;
        let life = (nd as f64 * (reach / 2.0).powi(2)).max(50.0) as u32;
        let (pw, ph) = self.plane_size();
        let b = Burst {
            pos: vec![at; n],
            rng: (0..n).map(|k| splitmix((seed << 32) + k as u64) | 1).collect(),
            pts: at.iter().map(|&v| v as f32).cycle().take(3 * n).collect(),
            age: 0,
            life,
            field: vec![0.0; (pw * ph) as usize],
            peak: 0.0,
            bbox: [0, 0, 0, 0],
        };
        if self.bursts.len() >= 3 {
            self.bursts.remove(0);
        }
        self.bursts.push(b);
        life
    }

    /// Move every burst's walkers n steps, by the same rule as the measuring walkers, drop the
    /// bursts that have run their life, and update what the slice shows.
    fn burst_step(&mut self, n: u32) {
        let dims = self.dims;
        let w = dims[0] as isize;
        let stride = [1isize, w, w * dims[1] as isize];
        let ndirs = 2 * self.nd() as u64;
        let (grey, lut) = (&self.grey, &self.lut);
        let idx = |m: [i32; 3]| (0..3).map(|a| m[a] as isize * stride[a]).sum::<isize>();
        for b in &mut self.bursts {
            for k in 0..b.pos.len() {
                let (mut m, mut s) = (b.pos[k], b.rng[k]);
                let mut i = idx(m);
                let mut pi = lut[grey[i as usize] as usize];
                for _ in 0..n {
                    let r = xorshift(&mut s);
                    let dir = ((r >> 32) * ndirs >> 32) as usize;
                    let (a, sign) = (dir >> 1, if dir & 1 == 0 { 1 } else { -1 });
                    let nm = mirror(m[a] + sign, dims[a]);
                    let j = i + (nm - m[a]) as isize * stride[a];
                    let pj = lut[grey[j as usize] as usize];
                    if pi > 0.0 && pj > 0.0 {
                        let u = ((r >> 8) & 0xFFFFFF) as f32 / 16777216.0;
                        if u < 2.0 * pi * pj / (pi + pj) {
                            m[a] = nm;
                            i = j;
                            pi = pj;
                        }
                    }
                }
                b.pos[k] = m;
                b.rng[k] = s;
                for a in 0..3 {
                    b.pts[3 * k + a] = m[a] as f32;
                }
            }
            b.age += n;
        }
        self.bursts.retain(|b| b.age < b.life);
        self.burst_fields();
    }

    /// Each burst's concentration on the slice: its walkers within `depth` slices counted per
    /// pixel, blurred, and blended with the last frame so the picture moves smoothly.
    fn burst_fields(&mut self) {
        let (ua, va) = self.plane();
        let (pw, ph) = self.plane_size();
        let px = (pw * ph) as usize;
        // In a volume a burst is counted over at least four slices either side, or too few of
        // its walkers are near the slice to draw it smoothly.
        let depth = if self.nd() == 3 { self.depth.max(4) } else { self.depth };
        let (ax, slice) = (self.axis, self.slice);
        let side = pw.min(ph) as f32;
        let sigma = if self.nd() == 3 { 2.4 } else { (side / 160.0).max(1.5) };
        let rad = (3.0 * sigma).ceil() as i32;
        let kern: Vec<f32> = (-rad..=rad).map(|d| (-(d * d) as f32 / (2.0 * sigma * sigma)).exp()).collect();
        let mut count = vec![0.0f32; px];
        let mut tmp = vec![0.0f32; px];
        if self.open_blur.len() != px {
            // The open fraction over the same slab the walkers are counted in.
            let [w, h, _] = self.dims;
            let stride = [1usize, w as usize, (w * h) as usize];
            let (s0, s1) = ((slice - depth).max(0), (slice + depth).min(self.dims[ax] - 1));
            for (i, c) in count.iter_mut().enumerate() {
                let at = (i % pw as usize) * stride[ua] + (i / pw as usize) * stride[va];
                let open = (s0..=s1).filter(|&k| self.lut[self.grey[at + k as usize * stride[ax]] as usize] > 0.0).count();
                *c = open as f32 / (s1 - s0 + 1) as f32;
            }
            let mut ob = vec![0.0f32; px];
            blur(&count, &mut tmp, &mut ob, pw, ph, &kern, [0, 0, pw - 1, ph - 1]);
            self.open_blur = ob;
        }
        self.shown.resize(px, 0.0);
        self.shown.fill(0.0);
        for b in &mut self.bursts {
            if b.field.len() != px {
                b.field = vec![0.0; px];
            }
            count.fill(0.0);
            let (mut u0, mut v0, mut u1, mut v1) = (pw, ph, -1, -1);
            for m in &b.pos {
                if (m[ax] - slice).abs() > depth {
                    continue;
                }
                let (u, v) = (m[ua], m[va]);
                count[(v * pw + u) as usize] += 1.0;
                (u0, v0, u1, v1) = (u0.min(u), v0.min(v), u1.max(u), v1.max(v));
            }
            if u1 < 0 {
                // None of its walkers are near the slice: let the old picture fade away.
                for f in &mut b.field {
                    *f *= 0.8;
                }
                b.peak *= 0.8;
                continue;
            }
            let (u0, v0) = ((u0 - rad).max(0), (v0 - rad).max(0));
            let (u1, v1) = ((u1 + rad).min(pw - 1), (v1 + rad).min(ph - 1));
            // Blurred count over the covered box, per unit of open space nearby, so the contours
            // run smoothly past grains instead of tracing each one.
            let mut fresh = vec![0.0f32; 0];
            std::mem::swap(&mut fresh, &mut self.scratch);
            fresh.resize(px, 0.0);
            blur(&count, &mut tmp, &mut fresh, pw, ph, &kern, [u0, v0, u1, v1]);
            // Blend with last frame, mostly old, over the union of the old and new boxes.
            let old = b.bbox;
            let (bu0, bv0, bu1, bv1) = if b.peak > 0.0 {
                (u0.min(old[0]), v0.min(old[1]), u1.max(old[2]), v1.max(old[3]))
            } else {
                (u0, v0, u1, v1)
            };
            let mut peak = 0.0f32;
            for v in bv0..=bv1 {
                for u in bu0..=bu1 {
                    let i = (v * pw + u) as usize;
                    let inside = u >= u0 && u <= u1 && v >= v0 && v <= v1;
                    let acc = if inside { fresh[i] / self.open_blur[i].max(0.35) } else { 0.0 };
                    // Pixels the burst has only just reached have no last frame to blend with.
                    let was = b.peak > 0.0 && u >= old[0] && u <= old[2] && v >= old[1] && v <= old[3];
                    let f = if was { 0.65 * b.field[i] + 0.35 * acc } else { acc };
                    b.field[i] = f;
                    peak = peak.max(f);
                }
            }
            self.scratch = fresh;
            b.peak = peak;
            b.bbox = [bu0, bv0, bu1, bv1];
        }
        for b in &self.bursts {
            if b.peak <= 0.0 {
                continue;
            }
            let (fade, inv) = (b.fade(), 1.0 / b.peak);
            let [u0, v0, u1, v1] = b.bbox;
            for v in v0..=v1 {
                for u in u0..=u1 {
                    let i = (v * pw + u) as usize;
                    let c = b.field[i] * inv * fade;
                    if c > self.shown[i] {
                        self.shown[i] = c;
                    }
                }
            }
        }
    }

    /// RGBA frame of the current slice: dimmed image (mode 0) or probability
    /// map (mode 1), plus the glow of walkers within `depth` slices of it.
    /// With mode bit 2 set the glow is the bursts' concentration instead (see `burst_fields`).
    fn render(&mut self, mode: i32) -> *const u8 {
        let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
        let [w, h, _] = self.dims;
        let (ua, va) = self.plane();
        let pw = self.dims[ua] as usize;
        let stride = [1usize, w as usize, (w * h) as usize];
        let base0 = self.slice as usize * stride[self.axis];
        let bursts = mode & 2 != 0 && self.shown.len() == self.frame.len() / 4;
        for (i, out) in self.frame.chunks_exact_mut(4).enumerate() {
            let g = self.grey[base0 + (i % pw) * stride[ua] + (i / pw) * stride[va]] as usize;
            let base = 0.35 * if mode & 1 == 0 { g as f32 / 255.0 } else { self.lut[g] };
            let t = if bursts {
                // Concentration only shows in the open part of a voxel.
                0.92 * self.shown[i].powf(0.8) * self.lut[g].sqrt()
            } else {
                let v = self.glow[i] * self.norm * 0.6;
                v / (1.0 + v)
            };
            // Glow ramps blue -> cyan -> white, added on top of the grey base.
            out[0] = to8(base + (2.5 * t - 1.2).max(0.0));
            out[1] = to8(base + (1.8 * t - 0.25).max(0.0));
            out[2] = to8(base + 3.0 * t);
            out[3] = 255;
        }
        self.frame.as_ptr()
    }
}

thread_local! {
    static SIM: RefCell<Sim> = RefCell::new(Sim::default());
    static FILE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[no_mangle]
pub extern "C" fn set_volume(w: i32, h: i32, d: i32) -> *mut u8 {
    SIM.with(|s| s.borrow_mut().set_volume(w, h, d))
}
/// Room for an uploaded file; JS copies the bytes in, then calls `load_tiff`.
#[no_mangle]
pub extern "C" fn alloc(len: u32) -> *mut u8 {
    FILE.with(|f| {
        *f.borrow_mut() = vec![0; len as usize];
        f.borrow_mut().as_mut_ptr()
    })
}
#[no_mangle]
pub extern "C" fn load_tiff() -> i32 {
    let bytes = FILE.with(|f| std::mem::take(&mut *f.borrow_mut()));
    SIM.with(|s| s.borrow_mut().load_tiff(&bytes))
}
#[no_mangle]
pub extern "C" fn demo(n: i32, seed: u32) {
    SIM.with(|s| s.borrow_mut().demo(n.clamp(8, 256), seed as u64))
}
#[no_mangle]
pub extern "C" fn dim(k: u32) -> i32 {
    SIM.with(|s| s.borrow().dims[k.min(2) as usize])
}
#[no_mangle]
pub extern "C" fn histogram() -> *const u32 {
    SIM.with(|s| s.borrow_mut().histogram())
}
#[no_mangle]
pub extern "C" fn set_map(lo: f32, hi: f32, alpha: f32, invert: i32) -> f32 {
    SIM.with(|s| s.borrow_mut().set_map(lo, hi, alpha, invert != 0))
}
#[no_mangle]
pub extern "C" fn set_view(axis: u32, slice: i32, depth: i32) {
    SIM.with(|s| s.borrow_mut().set_view(axis as usize, slice, depth))
}
/// Width (k = 0) or height (k = 1) of the viewed slice, in voxels.
#[no_mangle]
pub extern "C" fn plane_dim(k: u32) -> i32 {
    SIM.with(|s| {
        let (pw, ph) = s.borrow().plane_size();
        if k == 0 { pw } else { ph }
    })
}
#[no_mangle]
pub extern "C" fn reset(nw: u32, seed: u32) -> u32 {
    SIM.with(|s| s.borrow_mut().reset(nw as usize, seed as u64) as u32)
}
/// Keep the walkers where they are and start measuring again from here; see `Sim::rebase`.
#[no_mangle]
pub extern "C" fn rebase() -> u32 {
    SIM.with(|s| s.borrow_mut().rebase() as u32)
}
#[no_mangle]
pub extern "C" fn step(n: u32, fade: f32) {
    SIM.with(|s| s.borrow_mut().step(n, fade))
}
#[no_mangle]
pub extern "C" fn render(mode: i32) -> *const u8 {
    SIM.with(|s| s.borrow_mut().render(mode))
}
#[no_mangle]
pub extern "C" fn slope(k: u32) -> f64 {
    SIM.with(|s| s.borrow().slope(k as usize))
}
/// Tortuosity factor along axis k; see `Sim::tau`.
#[no_mangle]
pub extern "C" fn tau(k: u32) -> f64 {
    SIM.with(|s| s.borrow().tau(k as usize))
}
#[no_mangle]
pub extern "C" fn rec_ptr() -> *const f64 {
    SIM.with(|s| s.borrow().rec.as_ptr())
}
#[no_mangle]
pub extern "C" fn rec_len() -> u32 {
    SIM.with(|s| (s.borrow().rec.len() / 4) as u32)
}
#[no_mangle]
pub extern "C" fn pts_ptr() -> *const f32 {
    SIM.with(|s| s.borrow().pts.as_ptr())
}
/// Release a burst of n walkers at voxel (x, y, z), or near it; `centre` looks much further for
/// open space. Returns its life in steps, 0 if nothing is open there.
#[no_mangle]
pub extern "C" fn burst(x: i32, y: i32, z: i32, n: u32, seed: u32, centre: i32) -> u32 {
    SIM.with(|s| s.borrow_mut().burst([x, y, z], n as usize, seed as u64, centre != 0))
}
#[no_mangle]
pub extern "C" fn burst_step(n: u32) {
    SIM.with(|s| s.borrow_mut().burst_step(n))
}
#[no_mangle]
pub extern "C" fn burst_count() -> u32 {
    SIM.with(|s| s.borrow().bursts.len() as u32)
}
/// Burst b's walkers as flat xyz f32, its walker count, how faded it is, and its life left.
#[no_mangle]
pub extern "C" fn burst_pts(b: u32) -> *const f32 {
    SIM.with(|s| s.borrow().bursts.get(b as usize).map_or(std::ptr::null(), |b| b.pts.as_ptr()))
}
#[no_mangle]
pub extern "C" fn burst_len(b: u32) -> u32 {
    SIM.with(|s| s.borrow().bursts.get(b as usize).map_or(0, |b| b.pos.len() as u32))
}
#[no_mangle]
pub extern "C" fn burst_fade(b: u32) -> f32 {
    SIM.with(|s| s.borrow().bursts.get(b as usize).map_or(0.0, |b| b.fade()))
}
/// Burst b's concentration on the slice (plane-sized f32), its peak, and the box it covers.
#[no_mangle]
pub extern "C" fn burst_field(b: u32) -> *const f32 {
    SIM.with(|s| s.borrow().bursts.get(b as usize).map_or(std::ptr::null(), |b| b.field.as_ptr()))
}
#[no_mangle]
pub extern "C" fn burst_peak(b: u32) -> f32 {
    SIM.with(|s| s.borrow().bursts.get(b as usize).map_or(0.0, |b| b.peak))
}
#[no_mangle]
pub extern "C" fn burst_box(b: u32, k: u32) -> i32 {
    SIM.with(|s| s.borrow().bursts.get(b as usize).map_or(0, |b| b.bbox[k.min(3) as usize]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A burst in open space keeps all its walkers, spreads by t / nd per axis, and its contours'
    /// field peaks near where it was released.
    #[test]
    fn burst_spreads_like_free_diffusion() {
        let mut sim = Sim::default();
        sim.set_volume(256, 256, 1);
        sim.grey.fill(0);
        sim.set_map(40.0, 200.0, 1.0, false);
        let life = sim.burst([128, 128, 0], 20000, 3, false);
        assert!(life > 0);
        let n = 400;
        sim.burst_step(n);
        let b = &sim.bursts[0];
        assert_eq!(b.pos.len(), 20000);
        for k in 0..2 {
            let var = b.pos.iter().map(|m| ((m[k] - 128) as f64).powi(2)).sum::<f64>() / 20000.0;
            let want = n as f64 / 2.0;
            assert!((var / want - 1.0).abs() < 0.05, "axis {k}: {var} vs {want}");
        }
        let (pw, _) = sim.plane_size();
        let (i, _) = b.field.iter().enumerate().fold((0, 0.0f32), |a, (i, &f)| if f > a.1 { (i, f) } else { a });
        let (u, v) = ((i as i32) % pw, (i as i32) / pw);
        assert!((u - 128).abs() <= 3 && (v - 128).abs() <= 3, "peak at {u}, {v}");
    }

    /// A burst asked for inside solid starts at the nearest open voxel, and one with nothing open
    /// nearby is refused.
    #[test]
    fn burst_starts_in_open_space() {
        let mut sim = Sim::default();
        sim.set_volume(64, 64, 1);
        sim.grey.fill(255);
        for x in 40..64 {
            for y in 0..64 {
                sim.grey[y * 64 + x] = 0;
            }
        }
        sim.set_map(40.0, 200.0, 1.0, false);
        assert!(sim.burst([36, 20, 0], 100, 1, false) > 0);
        assert_eq!(sim.bursts[0].pos[0], [40, 20, 0]);
        assert_eq!(sim.burst([5, 5, 0], 100, 1, false), 0);
        // The default burst looks across the image.
        assert!(sim.burst([5, 5, 0], 100, 1, true) > 0);
    }

    /// D/D0 per axis for a volume whose grey value indexes straight into `p`.
    fn run(dims: [i32; 3], p: &[f32], fill: impl Fn(i32) -> u8) -> [f64; 3] {
        let mut s = Sim::default();
        s.set_volume(dims[0], dims[1], dims[2]);
        for i in 0..s.grey.len() {
            s.grey[i] = fill(i as i32 % dims[0]);
        }
        s.lut[..p.len()].copy_from_slice(p);
        // The fitted slope has a relative error of about sqrt(6 / walkers),
        // so 40k walkers gives ~1.2 % and the 4 % tolerance is about 3 sigma.
        assert_eq!(s.reset(40_000, 1), 40_000);
        for _ in 0..200 {
            s.step(100, 0.9);
        }
        let nd = s.nd() as f64;
        [0, 1, 2].map(|k| nd * s.slope(k))
    }

    fn close(got: f64, want: f64) {
        eprintln!("got {got:.4}, want {want}");
        assert!((got / want - 1.0).abs() < 0.04, "got {got}, want {want}");
    }

    #[test]
    fn uniform_2d_slope_equals_p() {
        let d = run([64, 64, 1], &[0.5], |_| 0);
        close(d[0], 0.5);
        close(d[1], 0.5);
        assert_eq!(d[2], 0.0);
    }

    #[test]
    fn layers_3d_match_series_and_parallel() {
        // Bands 8 voxels wide along x, p = 1 and 0.25, half-bands at the edges
        // so the mirror keeps the period. Per 16 links across: 7 at 1, 7 at
        // 0.25, 2 at the harmonic mean 0.4 -> 16 / (7 + 28 + 5) = 0.4.
        // Along the bands (y and z): arithmetic mean = 0.625.
        let d = run([64, 32, 32], &[1.0, 0.25], |x| (((x + 4) / 8) % 2) as u8);
        close(d[0], 0.4);
        close(d[1], 0.625);
        close(d[2], 0.625);
    }

    #[test]
    fn half_open_everywhere_gives_bruggeman() {
        // Every voxel half open, with Bruggeman's exponent: each one is a small porous medium with
        // D_eff / D = 0.5^1.5, so the whole is too, and tau = eps / (D_eff / D) = 0.5^-0.5.
        let mut s = Sim::default();
        s.set_volume(64, 64, 1);
        s.grey.fill(128);
        let eps = s.set_map(0.0, 256.0, 1.5, false);
        assert!((eps - 0.5).abs() < 1e-6);
        assert_eq!(s.reset(40_000, 1), 40_000);
        for _ in 0..200 {
            s.step(100, 0.9);
        }
        close(s.tau(0), 0.5f64.powf(-0.5));
        close(s.tau(1), 0.5f64.powf(-0.5));
    }

    /// Bands 8 voxels wide along x, grey 20 (dark) and 230 (bright), with mirrored half-bands at the
    /// edges so every band is whole, segmented at one threshold.
    fn channels(invert: bool) -> Sim {
        let mut s = Sim::default();
        s.set_volume(64, 64, 1);
        for i in 0..s.grey.len() {
            let y = (i / 64) as i32;
            s.grey[i] = if ((y + 4) / 8) % 2 == 0 { 20 } else { 230 };
        }
        let eps = s.set_map(127.0, 128.0, 1.5, invert);
        assert!((eps - 0.5).abs() < 0.02, "half the volume is each phase, got {eps}");
        assert!(s.lut.iter().all(|&p| p == 0.0 || p == 1.0), "one threshold gives a black-and-white map");
        assert_eq!(s.reset(20_000, 2), 20_000);
        for _ in 0..200 {
            s.step(100, 0.9);
        }
        s
    }

    #[test]
    fn binary_channels_are_straight_along_and_closed_across() {
        // Straight channels along x: free diffusion along them, nothing across.
        let s = channels(false);
        close(s.tau(0), 1.0);
        assert!(s.tau(1) > 50.0, "across the channels tau should be huge, got {}", s.tau(1));
    }

    #[test]
    fn the_other_phase_is_walked_when_inverted() {
        // The bright bands are channels too, so walking the bright phase gives the same answer.
        let s = channels(true);
        for q in &s.start {
            let y = mirror(q[1], 64);
            assert!(((y + 4) / 8) % 2 == 1, "walker started in the dark phase at {q:?}");
        }
        close(s.tau(0), 1.0);
        assert!(s.tau(1) > 50.0);
    }

    #[test]
    fn rebase_measures_only_the_new_map() {
        // Run with every voxel half open, then open them fully and start the line again.
        // Without a fresh start the fit would mix the two and land between 0.5 and 1.
        let mut s = Sim::default();
        s.set_volume(64, 64, 1);
        s.lut[0] = 0.5;
        assert_eq!(s.reset(40_000, 1), 40_000);
        for _ in 0..100 {
            s.step(100, 0.9);
        }
        let before = s.pos.clone();
        s.lut[0] = 1.0;
        assert_eq!(s.rebase(), 40_000);
        assert_eq!(s.pos, before, "walkers stay where they were");
        assert_eq!(s.rec, vec![0.0; 4], "the line starts again");
        for _ in 0..100 {
            s.step(100, 0.9);
        }
        close(2.0 * s.slope(0), 1.0);
        close(2.0 * s.slope(1), 1.0);
    }

    #[test]
    fn rebase_moves_walkers_out_of_closed_voxels() {
        // Left half grey 0, right half grey 1. Close the right half: everyone there must move left.
        let mut s = Sim::default();
        s.set_volume(32, 32, 1);
        for i in 0..s.grey.len() {
            s.grey[i] = ((i % 32) >= 16) as u8;
        }
        s.lut[0] = 1.0;
        s.lut[1] = 1.0;
        assert_eq!(s.reset(2_000, 3), 2_000);
        s.step(50, 0.9);
        s.lut[1] = 0.0;
        assert_eq!(s.rebase(), 2_000);
        for (k, q) in s.pos.iter().enumerate() {
            assert!(mirror(q[0], 32) < 16, "walker {k} left in a closed voxel at {q:?}");
            assert_eq!(*q, s.start[k]);
        }
    }

    #[test]
    fn slices_cut_across_each_axis() {
        // A 4 x 3 x 2 volume whose grey value encodes its own position.
        let mut s = Sim::default();
        s.set_volume(4, 3, 2);
        for z in 0..2 {
            for y in 0..3 {
                for x in 0..4 {
                    s.grey[(z * 3 + y) * 4 + x] = (100 * z + 10 * y + x) as u8;
                }
            }
        }
        s.lut.fill(1.0);
        let grey_at = |s: &mut Sim, i: usize| {
            s.glow.fill(0.0);
            s.render(0); // fills `frame`
            s.frame[4 * i]
        };
        let want = |g: f32| (0.35 * g / 255.0 * 255.0) as u8;
        // y-z plane at x = 3: across is y, down is z.
        s.set_view(0, 3, 0);
        assert_eq!(s.plane_size(), (3, 2));
        assert_eq!(grey_at(&mut s, 3 + 2), want(100.0 + 20.0 + 3.0)); // y = 2, z = 1
        // x-z plane at y = 1: across is x, down is z.
        s.set_view(1, 1, 0);
        assert_eq!(s.plane_size(), (4, 2));
        assert_eq!(grey_at(&mut s, 4 + 2), want(100.0 + 10.0 + 2.0)); // x = 2, z = 1
        // Walkers light the plane they are in.
        assert_eq!(s.reset(50, 1), 50);
        s.set_view(1, 1, 0);
        s.step(20, 1.0);
        assert!(s.glow.iter().sum::<f32>() > 0.0);
        assert_eq!(s.glow.len(), 8);
    }

    #[test]
    fn tiff_stack_loads_as_volume() {
        use tiff::encoder::{colortype::Gray16, TiffEncoder};
        let mut file = Cursor::new(Vec::new());
        let mut enc = TiffEncoder::new(&mut file).unwrap();
        enc.write_image::<Gray16>(3, 2, &[1000, 1000, 1000, 1000, 1000, 1000]).unwrap();
        enc.write_image::<Gray16>(3, 2, &[1000, 3000, 5000, 5000, 5000, 5000]).unwrap();
        let mut s = Sim::default();
        assert_eq!(s.load_tiff(file.get_ref()), 0);
        assert_eq!(s.dims, [3, 2, 2]);
        assert_eq!(s.grey[..8], [0, 0, 0, 0, 0, 0, 0, 127]);
        assert_eq!(s.load_tiff(b"not a tiff"), 1);
    }

    /// The check against pytrax (see reference/vs_pytrax.py, which runs it). Not part of the
    /// normal suite: it walks a raw 8-bit volume named by GTRAX_RAW (dims in GTRAX_DIMS as
    /// "w,h,d"; 0 is pore, 255 solid) and writes the displacement records to GTRAX_OUT.
    #[test]
    #[ignore]
    fn walk_raw_volume() {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} not set"));
        let d: Vec<i32> = var("GTRAX_DIMS").split(',').map(|v| v.parse().unwrap()).collect();
        let num = |k: &str| var(k).parse::<u32>().unwrap();
        let (nw, nt, seed) = (num("GTRAX_WALKERS"), num("GTRAX_STEPS"), num("GTRAX_SEED"));
        let bytes = std::fs::read(var("GTRAX_RAW")).unwrap();
        let mut s = Sim::default();
        s.set_volume(d[0], d[1], d[2]);
        assert_eq!(bytes.len(), s.grey.len());
        s.grey.copy_from_slice(&bytes);
        s.hist.clear();
        s.set_map(0.0, 255.0, 1.0, false);
        assert_eq!(s.reset(nw as usize, seed as u64), nw as usize);
        let chunk = 10;
        for _ in 0..nt / chunk {
            s.step(chunk, 0.9);
        }
        let taus: Vec<String> = (0..s.nd()).map(|k| format!("{}", s.tau(k))).collect();
        let recs: Vec<String> = s.rec.chunks(4).map(|r| format!("[{},{},{},{}]", r[0], r[1], r[2], r[3])).collect();
        let json = format!("{{\"tau\":[{}],\"rec\":[{}]}}", taus.join(","), recs.join(","));
        std::fs::write(var("GTRAX_OUT"), json).unwrap();
    }
}
