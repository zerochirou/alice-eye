use image::imageops::FilterType;
use image::ImageFormat;
use std::time::{Duration, Instant};

const THUMB_W: u32 = 64;
const THUMB_H: u32 = 36;

/// Lightweight frame-differencing gate to avoid sending static/empty frames to AI inference.
pub struct MotionGate {
    threshold: f32,
    heartbeat: Duration,
    prev_luma: Option<Vec<u8>>,
    last_forwarded: Instant,
}

impl MotionGate {
    pub fn new(threshold: f32, heartbeat_s: f64) -> Self {
        Self {
            threshold: threshold.clamp(0.0, 1.0),
            heartbeat: Duration::from_secs_f64(heartbeat_s.max(0.0)),
            prev_luma: None,
            last_forwarded: Instant::now() - Duration::from_secs_f64(heartbeat_s.max(1.0)),
        }
    }

    /// Returns `(should_forward, diff_score)`.
    pub fn evaluate_jpeg(&mut self, jpeg_bytes: &[u8]) -> (bool, f32) {
        if self.threshold <= 0.0 {
            return (true, 1.0);
        }

        let Ok(img) = image::load_from_memory_with_format(jpeg_bytes, ImageFormat::Jpeg) else {
            return (true, 1.0);
        };
        let gray = img
            .resize_exact(THUMB_W, THUMB_H, FilterType::Nearest)
            .to_luma8()
            .into_raw();

        let score = match &self.prev_luma {
            Some(prev) => mean_abs_diff(prev, &gray),
            None => 1.0,
        };
        self.prev_luma = Some(gray);

        let heartbeat_due =
            !self.heartbeat.is_zero() && self.last_forwarded.elapsed() >= self.heartbeat;
        let forward = score >= self.threshold || heartbeat_due;
        if forward {
            self.last_forwarded = Instant::now();
        }
        (forward, score)
    }
}

pub fn mean_abs_diff(a: &[u8], b: &[u8]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 1.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    (sum as f32) / ((a.len() as f32) * 255.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};
    use std::io::Cursor;

    fn encode_solid_jpeg(val: u8) -> Vec<u8> {
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(64, 36, Rgb([val, val, val]));
        let mut out = Cursor::new(Vec::new());
        img.write_to(&mut out, ImageFormat::Jpeg).unwrap();
        out.into_inner()
    }

    #[test]
    fn suppresses_static_frames_and_passes_changed_frames() {
        let mut gate = MotionGate::new(0.05, 60.0);
        let dark = encode_solid_jpeg(20);
        let bright = encode_solid_jpeg(220);

        let (fwd1, _) = gate.evaluate_jpeg(&dark);
        assert!(fwd1, "first frame should always forward");

        let (fwd2, score2) = gate.evaluate_jpeg(&dark);
        assert!(!fwd2, "identical frame should be gated (score={score2})");

        let (fwd3, score3) = gate.evaluate_jpeg(&bright);
        assert!(fwd3, "changed frame should forward (score={score3})");
        assert!(score3 > 0.5);
    }
}
