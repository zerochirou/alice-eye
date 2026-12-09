mod config;
mod jpeg_pipe;
mod motion;
mod worker;

use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{watch, Semaphore};
use tracing::info;
use tracing_subscriber::EnvFilter;

use crate::config::load_enabled_cameras;
use crate::worker::{run_camera_worker, WorkerOptions};

#[derive(Debug, Parser)]
#[command(
    name = "alice-rtsp-sampler",
    about = "Lightweight parallel RTSP frame sampler with motion gating for alice-eye"
)]
struct Args {
    /// Path to TOML fleet config (same [[instruments]] format as Python runtime).
    #[arg(long, default_value = "../../configs/cameras.example.toml")]
    config: PathBuf,

    /// Base URL of the alice-eye FastAPI inference server.
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    api_url: String,

    /// Override sampling FPS for all cameras (otherwise derived from 1 / poll_interval_s).
    #[arg(long)]
    sample_fps: Option<f64>,

    /// Mean absolute grayscale delta [0.0..1.0] required to forward a frame (0 disables gating).
    #[arg(long, default_value_t = 0.02)]
    motion_threshold: f32,

    /// Maximum seconds between forwarded frames even when a scene is static (0 disables).
    #[arg(long, default_value_t = 15.0)]
    heartbeat_s: f64,

    /// Maximum concurrent HTTP requests to the inference API across all streams.
    #[arg(long, default_value_t = 8)]
    max_in_flight: usize,

    /// Sample and motion-gate frames without calling the inference API.
    #[arg(long)]
    dry_run: bool,

    /// Disable attendance_logs persistence on the API side.
    #[arg(long)]
    no_record: bool,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let cameras = match load_enabled_cameras(&args.config) {
        Ok(cams) => cams,
        Err(err) => {
            eprintln!("Error: {err}");
            std::process::exit(1);
        }
    };

    if cameras.is_empty() {
        eprintln!("No enabled camera entries found in {}", args.config.display());
        std::process::exit(1);
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("reqwest client");

    let in_flight = Arc::new(Semaphore::new(args.max_in_flight.max(1)));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let opts = WorkerOptions {
        api_url: args.api_url,
        sample_fps_override: args.sample_fps,
        motion_threshold: args.motion_threshold,
        heartbeat_s: args.heartbeat_s,
        dry_run: args.dry_run,
        record_attendance: !args.no_record,
    };

    info!(
        streams = cameras.len(),
        max_in_flight = args.max_in_flight,
        motion_threshold = opts.motion_threshold,
        "alice-rtsp-sampler started"
    );

    let mut handles = Vec::with_capacity(cameras.len());
    for spec in cameras {
        handles.push(tokio::spawn(run_camera_worker(
            spec,
            client.clone(),
            in_flight.clone(),
            opts.clone(),
            shutdown_rx.clone(),
        )));
    }

    let _ = tokio::signal::ctrl_c().await;
    info!("shutdown signal received; stopping workers");
    let _ = shutdown_tx.send(true);
    for handle in handles {
        let _ = handle.await;
    }
}
