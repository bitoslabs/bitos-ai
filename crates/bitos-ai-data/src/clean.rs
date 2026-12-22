//! Text cleaning, HTML/noise stripping, quality filters, and EN/TH/Lao language ID (T-05.3).

/// Coarse script-based language classification for multilingual corpus filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    English,
    Thai,
    Lao,
    Mixed,
    Other,
}

/// Detect dominant language across English/Latin, Thai (`U+0E00..=U+0E7F`), and Lao (`U+0E80..=U+0EFF`).
#[must_use]
pub fn detect_language(text: &str) -> Language {
    let mut latin = 0usize;
    let mut thai = 0usize;
    let mut lao = 0usize;
    let mut other_alpha = 0usize;

    for ch in text.chars() {
        if ('\u{0E00}'..='\u{0E7F}').contains(&ch) {
            thai += 1;
        } else if ('\u{0E80}'..='\u{0EFF}').contains(&ch) {
            lao += 1;
        } else if ch.is_ascii_alphabetic() || ('\u{00C0}'..='\u{024F}').contains(&ch) {
            latin += 1;
        } else if ch.is_alphabetic() {
            other_alpha += 1;
        }
    }

    let total = latin + thai + lao + other_alpha;
    if total == 0 {
        return Language::Other;
    }

    let is_dominant = |count: usize| count * 100 >= total * 60;
    if is_dominant(thai) {
        Language::Thai
    } else if is_dominant(lao) {
        Language::Lao
    } else if is_dominant(latin) {
        Language::English
    } else if is_dominant(latin + thai + lao) {
        Language::Mixed
    } else {
        Language::Other
    }
}

/// Strip HTML tags, decode common entities, remove control noise, and normalize whitespace.
#[must_use]
pub fn strip_html_and_normalize(input: &str) -> String {
    let mut no_tags = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut idx = 0usize;
    while idx < chars.len() {
        if chars[idx] == '<' {
            let mut end = None;
            for (offset, &candidate) in chars.iter().enumerate().skip(idx + 1) {
                if candidate == '>' {
                    end = Some(offset);
                    break;
                }
                if candidate == '<' {
                    break;
                }
            }
            let looks_like_tag = end.is_some_and(|end_idx| {
                chars
                    .get(idx + 1)
                    .is_some_and(|c| c.is_ascii_alphabetic() || matches!(c, '/' | '!' | '?'))
                    && end_idx > idx + 1
            });
            if looks_like_tag {
                no_tags.push(' ');
                idx = end.unwrap_or(idx) + 1;
                continue;
            }
        }
        no_tags.push(chars[idx]);
        idx += 1;
    }

    let decoded = no_tags
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&nbsp;", " ");

    // Collapse runs of whitespace and drop non-whitespace ASCII control characters.
    let mut cleaned = String::with_capacity(decoded.len());
    let mut prev_space = true;
    for ch in decoded.chars() {
        if ch.is_control() && ch != '\n' && ch != '\t' {
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(ch);
            prev_space = false;
        }
    }

    cleaned.trim().to_owned()
}

/// Quality filter bounds and language allowlist for [`TextCleaner`].
#[derive(Debug, Clone)]
pub struct QualityFilterConfig {
    pub min_chars: usize,
    pub max_chars: usize,
    pub min_alpha_ratio: f32,
    pub allowed_languages: Vec<Language>,
}

impl Default for QualityFilterConfig {
    fn default() -> Self {
        Self {
            min_chars: 20,
            max_chars: 100_000,
            min_alpha_ratio: 0.4,
            allowed_languages: vec![
                Language::English,
                Language::Thai,
                Language::Lao,
                Language::Mixed,
            ],
        }
    }
}

/// Kept/filtered summary report emitted by [`TextCleaner`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CleaningStats {
    pub total_seen: usize,
    pub kept: usize,
    pub dropped_length: usize,
    pub dropped_low_alpha: usize,
    pub dropped_language: usize,
}

/// Configurable corpus cleaning and quality filtering stage.
#[derive(Debug, Clone)]
pub struct TextCleaner {
    config: QualityFilterConfig,
}

impl TextCleaner {
    /// Create a new [`TextCleaner`] from `config`.
    #[must_use]
    pub const fn new(config: QualityFilterConfig) -> Self {
        Self { config }
    }

    /// Clean and filter a stream of documents, returning kept texts and [`CleaningStats`].
    #[must_use]
    pub fn clean_corpus<I>(&self, docs: I) -> (Vec<String>, CleaningStats)
    where
        I: IntoIterator<Item = String>,
    {
        let mut kept = Vec::new();
        let mut stats = CleaningStats::default();

        for raw in docs {
            stats.total_seen += 1;
            let cleaned = strip_html_and_normalize(&raw);
            let char_count = cleaned.chars().count();

            if char_count < self.config.min_chars || char_count > self.config.max_chars {
                stats.dropped_length += 1;
                continue;
            }

            let alpha_count = cleaned
                .chars()
                .filter(|c| {
                    c.is_alphabetic()
                        || ('\u{0E00}'..='\u{0E7F}').contains(c)
                        || ('\u{0E80}'..='\u{0EFF}').contains(c)
                })
                .count();
            let alpha_ratio = (alpha_count as f32) / (char_count as f32);
            if alpha_ratio < self.config.min_alpha_ratio {
                stats.dropped_low_alpha += 1;
                continue;
            }

            let lang = detect_language(&cleaned);
            if !self.config.allowed_languages.is_empty()
                && !self.config.allowed_languages.contains(&lang)
            {
                stats.dropped_language += 1;
                continue;
            }

            stats.kept += 1;
            kept.push(cleaned);
        }

        (kept, stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_english_thai_lao_and_strips_html() {
        assert_eq!(
            detect_language("BitOS Intelligence native Rust AI"),
            Language::English
        );
        assert_eq!(
            detect_language("สวัสดีครับ ปัญญาประดิษฐ์แบบกระจายศูนย์"),
            Language::Thai
        );
        assert_eq!(
            detect_language("ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດແບບກະຈາຍສູນ"),
            Language::Lao
        );

        let cleaned = strip_html_and_normalize("<p>Hello &amp; <b>ສະບາຍດີ</b>   world!</p>");
        assert_eq!(cleaned, "Hello & ສະບາຍດີ world!");
    }

    #[test]
    fn cleaner_filters_noise_and_reports_exact_stats() {
        let cleaner = TextCleaner::new(QualityFilterConfig::default());
        let docs = vec![
            "<p>BitOS Intelligence builds open local-first Rust AI systems.</p>".to_owned(),
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດແບບກະຈາຍສູນສຳລັບທຸກຄົນ".to_owned(),
            "short".to_owned(), // dropped_length
            "1234567890 !@#$%^&*() 9876543210 === --- +++".to_owned(), // dropped_low_alpha
        ];

        let (kept, stats) = cleaner.clean_corpus(docs);
        assert_eq!(stats.total_seen, 4);
        assert_eq!(stats.kept, 2);
        assert_eq!(stats.dropped_length, 1);
        assert_eq!(stats.dropped_low_alpha, 1);
        assert_eq!(kept.len(), 2);
    }
}
