use tokio::io::{AsyncRead, AsyncReadExt};

const MAX_BUFFER_BYTES: usize = 8 * 1024 * 1024; // 8 MiB safety cap

/// Reads a stream of concatenated MJPEG frames (SOI 0xFF 0xD8 .. EOI 0xFF 0xD9).
pub struct JpegPipeReader<R> {
    reader: R,
    buf: Vec<u8>,
}

impl<R: AsyncRead + Unpin> JpegPipeReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            buf: Vec::with_capacity(128 * 1024),
        }
    }

    pub async fn next_frame(&mut self) -> std::io::Result<Option<Vec<u8>>> {
        let mut chunk = [0u8; 32 * 1024];
        loop {
            if let Some(frame) = extract_next_jpeg(&mut self.buf) {
                return Ok(Some(frame));
            }

            if self.buf.len() > MAX_BUFFER_BYTES {
                // Discard stale bytes if a corrupted stream lacks EOI markers.
                let keep_from = self.buf.len().saturating_sub(4096);
                self.buf.drain(..keep_from);
            }

            let n = self.reader.read(&mut chunk).await?;
            if n == 0 {
                return Ok(None);
            }
            self.buf.extend_from_slice(&chunk[..n]);
        }
    }
}

fn find_marker(haystack: &[u8], marker: [u8; 2]) -> Option<usize> {
    haystack.windows(2).position(|w| w == marker)
}

pub fn extract_next_jpeg(buf: &mut Vec<u8>) -> Option<Vec<u8>> {
    let soi = find_marker(buf, [0xFF, 0xD8])?;
    if soi > 0 {
        buf.drain(..soi);
    }
    let eoi_rel = find_marker(&buf[2..], [0xFF, 0xD9])?;
    let end = 2 + eoi_rel + 2;
    let frame = buf[..end].to_vec();
    buf.drain(..end);
    Some(frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[tokio::test]
    async fn extracts_multiple_jpegs_across_arbitrary_boundaries() {
        let mut stream = vec![0x00, 0x11]; // leading garbage
        stream.extend_from_slice(&[0xFF, 0xD8, 0x01, 0x02, 0xFF, 0xD9]);
        stream.extend_from_slice(&[0xFF, 0xD8, 0xAA, 0xBB, 0xCC, 0xFF, 0xD9]);

        let mut reader = JpegPipeReader::new(Cursor::new(stream));
        let f1 = reader.next_frame().await.unwrap().unwrap();
        let f2 = reader.next_frame().await.unwrap().unwrap();
        let f3 = reader.next_frame().await.unwrap();

        assert_eq!(f1, vec![0xFF, 0xD8, 0x01, 0x02, 0xFF, 0xD9]);
        assert_eq!(f2, vec![0xFF, 0xD8, 0xAA, 0xBB, 0xCC, 0xFF, 0xD9]);
        assert!(f3.is_none());
    }
}
