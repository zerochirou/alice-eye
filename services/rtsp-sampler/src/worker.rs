use crate::config::CameraSpec;
use crate::jpeg_pipe::JpegPipeReader;
use crate::motion::MotionGate;
use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::process::Command;
use tokio::sync::{watch, Semaphore};
use tracing::{debug, info, warn};

#[derive(Clone)]
pub struct WorkerOptions {
    pub api_url: String,
    pub sample_fps_override: Option<f64>,
    pub motion_threshold: f32,
    pub heartbeat_s: f64,
    pub dry_run: bool,
    pub record_attendance: bool,
}

#[derive(Debug, Deserialize)]
struct VerifySummary {
    faces_detected: usize,
    matched_count: usize,
    attendance_recorded: usize,
}

pub async fn run_camera_worker(
    spec: CameraSpec,
    client: reqwest::Client,
    in_flight: Arc<Semaphore>,
    opts: WorkerOptions,
    mut shutdown: watch::Receiver<bool>,
) {
    let fps = spec.sample_fps(opts.sample_fps_override);
    let mut backoff_s = 1u64;
    let mut gate = MotionGate::new(opts.motion_threshold, opts.heartbeat_s);

    info!(camera_id = %spec.id, name = %spec.name, endpoint = %spec.endpoint, fps, "starting RTSP/video sampler");

    while !*shutdown.borrow() {
        let mut cmd = Command::new("ffmpeg");
        cmd.arg("-nostdin").arg("-loglevel").arg("error");
        if spec.endpoint.starts_with("rtsp://") || spec.endpoint.starts_with("rtsps://") {
            cmd.arg("-rtsp_transport").arg("tcp");
        }
        cmd.args(["-hwaccel", "auto", "-i", &spec.endpoint])
            .arg("-vf")
            .arg(format!("fps={fps:.3}"))
            .args(["-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) => {
                warn!(camera_id = %spec.id, error = %err, "failed to spawn ffmpeg");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(backoff_s)) => {}
                    _ = shutdown.changed() => break,
                }
                backoff_s = (backoff_s * 2).min(15);
                continue;
            }
        };

        let Some(stdout) = child.stdout.take() else {
            warn!(camera_id = %spec.id, "ffmpeg stdout unavailable");
            break;
        };
        let mut reader = JpegPipeReader::new(stdout);
        backoff_s = 1;

        loop {
            let next = tokio::select! {
                _ = shutdown.changed() => {
                    let _ = child.kill().await;
                    return;
                }
                res = reader.next_frame() => res,
            };

            match next {
                Ok(Some(jpeg)) => {
                    let (forward, diff) = gate.evaluate_jpeg(&jpeg);
                    if !forward {
                        debug!(camera_id = %spec.id, diff, "static frame skipped by motion gate");
                        continue;
                    }
                    if opts.dry_run {
                        info!(camera_id = %spec.id, bytes = jpeg.len(), diff, "[dry-run] sampled frame");
                        continue;
                    }
                    let Ok(permit) = in_flight.clone().try_acquire_owned() else {
                        warn!(camera_id = %spec.id, "dropping frame: inference API backpressure");
                        continue;
                    };
                    let c = client.clone();
                    let url = format!("{}/api/v1/verify", opts.api_url.trim_end_matches('/'));
                    let cam_id = spec.id.clone();
                    let record_att = opts.record_attendance;
                    tokio::spawn(async move {
                        let _permit = permit;
                        forward_frame(&c, &url, &cam_id, record_att, jpeg).await;
                    });
                }
                Ok(None) => {
                    warn!(camera_id = %spec.id, "ffmpeg stream ended; reconnecting");
                    break;
                }
                Err(err) => {
                    warn!(camera_id = %spec.id, error = %err, "stream read error; reconnecting");
                    break;
                }
            }
        }

        let _ = child.kill().await;
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(backoff_s)) => {}
            _ = shutdown.changed() => break,
        }
        backoff_s = (backoff_s * 2).min(15);
    }
}

async fn forward_frame(
    client: &reqwest::Client,
    endpoint_url: &str,
    camera_id: &str,
    record_attendance: bool,
    jpeg: Vec<u8>,
) {
    let part = match Part::bytes(jpeg)
        .file_name("frame.jpg")
        .mime_str("image/jpeg")
    {
        Ok(p) => p,
        Err(err) => {
            warn!(camera_id, error = %err, "invalid mime part");
            return;
        }
    };
    let form = Form::new()
        .text("camera_id", camera_id.to_string())
        .text(
            "record_attendance",
            if record_attendance { "true" } else { "false" },
        )
        .part("file", part);

    match client.post(endpoint_url).multipart(form).send().await {
        Ok(resp) if resp.status().is_success() => {
            if let Ok(summary) = resp.json::<VerifySummary>().await {
                if summary.faces_detected > 0 {
                    info!(
                        camera_id,
                        faces = summary.faces_detected,
                        matched = summary.matched_count,
                        recorded = summary.attendance_recorded,
                        "verified frame"
                    );
                }
            }
        }
        Ok(resp) => {
            warn!(camera_id, status = %resp.status(), "inference API returned non-2xx");
        }
        Err(err) => {
            warn!(camera_id, error = %err, "failed to reach inference API");
        }
    }
}
