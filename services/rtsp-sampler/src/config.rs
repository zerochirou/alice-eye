use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct FleetConfig {
    #[serde(default)]
    pub instruments: Vec<CameraSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CameraSpec {
    pub id: String,
    pub name: String,
    #[serde(default = "default_kind")]
    pub kind: String,
    pub endpoint: String,
    #[serde(default = "default_poll_interval")]
    pub poll_interval_s: f64,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

fn default_kind() -> String {
    "camera".to_string()
}

fn default_poll_interval() -> f64 {
    0.5
}

fn default_enabled() -> bool {
    true
}

impl CameraSpec {
    pub fn sample_fps(&self, override_fps: Option<f64>) -> f64 {
        let fps = override_fps.unwrap_or_else(|| {
            if self.poll_interval_s > 0.0 {
                1.0 / self.poll_interval_s
            } else {
                2.0
            }
        });
        fps.clamp(0.1, 30.0)
    }
}

pub fn load_enabled_cameras(path: &Path) -> Result<Vec<CameraSpec>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|err| format!("Failed to read config {}: {err}", path.display()))?;
    let fleet: FleetConfig = toml::from_str(&raw)
        .map_err(|err| format!("Failed to parse TOML {}: {err}", path.display()))?;
    Ok(fleet
        .instruments
        .into_iter()
        .filter(|spec| spec.enabled && spec.kind == "camera")
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_instruments_toml_and_filters_cameras() {
        let raw = r#"
[[instruments]]
id = "cam-1"
name = "Lobby"
kind = "camera"
endpoint = "rtsp://127.0.0.1/1"
poll_interval_s = 0.5
enabled = true

[[instruments]]
id = "sensor-1"
name = "Temp"
kind = "sensor"
endpoint = "sim://temp"
enabled = true

[[instruments]]
id = "cam-disabled"
name = "Off"
kind = "camera"
endpoint = "rtsp://127.0.0.1/2"
enabled = false
"#;
        let fleet: FleetConfig = toml::from_str(raw).expect("valid toml");
        let cams: Vec<_> = fleet
            .instruments
            .into_iter()
            .filter(|s| s.enabled && s.kind == "camera")
            .collect();
        assert_eq!(cams.len(), 1);
        assert_eq!(cams[0].id, "cam-1");
        assert!((cams[0].sample_fps(None) - 2.0).abs() < 1e-6);
    }
}
