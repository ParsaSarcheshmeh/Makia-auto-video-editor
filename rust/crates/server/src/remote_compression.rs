//! Server-owned, lossy MP4 presets for the scoped mobile render path.

use serde::Deserialize;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CompressionPreset {
    Balanced,
    Compact,
}

impl CompressionPreset {
    /// Apply after rotation/padding and before changing timestamps. Both
    /// dimensions are capped, aspect ratio is preserved to the nearest even
    /// output dimensions, and files that already fit are not upscaled.
    pub(crate) const fn video_filter(self) -> &'static str {
        match self {
            Self::Balanced => "scale=w='min(1920,iw)':h='min(1920,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
            Self::Compact => "scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
        }
    }

    pub(crate) const fn crf(self) -> &'static str {
        match self {
            Self::Balanced => "22",
            Self::Compact => "28",
        }
    }

    pub(crate) const fn audio_bitrate(self) -> &'static str {
        match self {
            Self::Balanced => "128k",
            Self::Compact => "96k",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CompressionPreset;

    #[test]
    fn accepts_exactly_the_two_named_presets() {
        for (wire, expected) in [(r#""balanced""#, CompressionPreset::Balanced), (r#""compact""#, CompressionPreset::Compact)] {
            assert_eq!(serde_json::from_str::<CompressionPreset>(wire).unwrap(), expected);
        }
        for wire in
            [r#""lossless""#, r#""COMPACT""#, r#""-filter_script""#, r#"{"compact":{"crf":0}}"#, r#"{"path":"/tmp/clip.mp4"}"#, "0", "null"]
        {
            assert!(serde_json::from_str::<CompressionPreset>(wire).is_err(), "{wire}");
        }
    }

    #[test]
    fn mobile_preset_arguments_are_bounded_and_fixed() {
        let balanced = CompressionPreset::Balanced;
        let compact = CompressionPreset::Compact;
        assert!(balanced.video_filter().contains("min(1920,iw)"));
        assert!(balanced.video_filter().contains("min(1920,ih)"));
        assert!(compact.video_filter().contains("min(1280,iw)"));
        assert!(compact.video_filter().contains("min(1280,ih)"));
        for preset in [balanced, compact] {
            assert!(preset.video_filter().ends_with("force_original_aspect_ratio=decrease:force_divisible_by=2"));
        }
        assert_eq!((balanced.crf(), balanced.audio_bitrate()), ("22", "128k"));
        assert_eq!((compact.crf(), compact.audio_bitrate()), ("28", "96k"));
    }
}
