//! Lossless UTF-8 script-aware pre-tokenizer (T-03.1).
//!
//! Splits raw UTF-8 text into zero-copy `&str` chunks before BPE merging.
//! Explicitly handles:
//! - English / Latin scripts (with GPT-style single leading space attachment)
//! - Thai script (`U+0E00..=U+0E7F`) keeping combining vowels & tone marks intact
//! - Lao script (`U+0E80..=U+0EFF`) keeping combining vowels & tone marks intact
//! - Numbers (grouped in chunks of up to 3 digits for arithmetic generalization)
//! - Code punctuation & operators (separated from identifiers)
//! - Horizontal whitespace & newlines (`\r\n`, `\n`)
//! - Emoji & other Unicode symbols
//!
//! **Lossless invariant:** `pre_tokenize(text).concat() == text` for every valid UTF-8 input.

/// Script / lexical category used by [`PreTokenizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Category {
    Latin,
    Thai,
    Lao,
    OtherAlpha,
    AsciiDigit,
    Newline,
    Whitespace,
    Punctuation,
    Symbol,
}

#[inline]
fn is_thai(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

#[inline]
fn is_lao(ch: char) -> bool {
    ('\u{0E80}'..='\u{0EFF}').contains(&ch)
}

#[inline]
fn classify(ch: char) -> Category {
    if ch == '\n' || ch == '\r' {
        Category::Newline
    } else if ch.is_whitespace() {
        Category::Whitespace
    } else if ch.is_ascii_digit() {
        Category::AsciiDigit
    } else if is_thai(ch) {
        Category::Thai
    } else if is_lao(ch) {
        Category::Lao
    } else if ch.is_ascii_alphabetic() || ('\u{00C0}'..='\u{024F}').contains(&ch) {
        Category::Latin
    } else if ch.is_alphabetic() {
        Category::OtherAlpha
    } else if ch.is_ascii_punctuation() {
        Category::Punctuation
    } else {
        Category::Symbol
    }
}

/// Zero-copy multilingual UTF-8 pre-tokenizer.
#[derive(Debug, Default, Clone, Copy)]
pub struct PreTokenizer;

impl PreTokenizer {
    /// Maximum ASCII digits grouped into a single numeric token (Llama-3 / GPT-4o style).
    pub const MAX_DIGIT_CHUNK: usize = 3;

    /// Create a new [`PreTokenizer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Split `text` into zero-copy `&str` chunks whose concatenation equals `text` byte-for-byte.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut chunks = Vec::new();
        let mut iter = text.char_indices().peekable();

        while let Some((start, ch)) = iter.next() {
            let cat = classify(ch);
            match cat {
                Category::Newline => {
                    let mut end = start + ch.len_utf8();
                    if ch == '\r'
                        && let Some(&(next_idx, '\n')) = iter.peek()
                    {
                        iter.next();
                        end = next_idx + 1;
                    }
                    chunks.push(&text[start..end]);
                }
                Category::Whitespace => {
                    // Attach a single leading space to a following Latin word (GPT-style)
                    // only if it is a single ASCII space `' '` followed immediately by Latin.
                    if ch == ' '
                        && let Some(&(_, next_ch)) = iter.peek()
                        && classify(next_ch) == Category::Latin
                    {
                        let mut end = start + 1;
                        while let Some(&(idx, c)) = iter.peek() {
                            if classify(c) == Category::Latin || c == '\'' {
                                iter.next();
                                end = idx + c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        chunks.push(&text[start..end]);
                        continue;
                    }

                    // Otherwise group contiguous horizontal whitespace (preserves code indentation).
                    let mut end = start + ch.len_utf8();
                    while let Some(&(idx, c)) = iter.peek() {
                        if classify(c) == Category::Whitespace {
                            iter.next();
                            end = idx + c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..end]);
                }
                Category::Latin => {
                    let mut end = start + ch.len_utf8();
                    while let Some(&(idx, c)) = iter.peek() {
                        if classify(c) == Category::Latin || c == '\'' {
                            iter.next();
                            end = idx + c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..end]);
                }
                Category::Thai | Category::Lao | Category::OtherAlpha => {
                    // Keep contiguous script runs (including combining vowels/tone marks) intact.
                    let mut end = start + ch.len_utf8();
                    while let Some(&(idx, c)) = iter.peek() {
                        if classify(c) == cat {
                            iter.next();
                            end = idx + c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..end]);
                }
                Category::AsciiDigit => {
                    let mut end = start + ch.len_utf8();
                    let mut count = 1usize;
                    while count < Self::MAX_DIGIT_CHUNK {
                        if let Some(&(idx, c)) = iter.peek()
                            && classify(c) == Category::AsciiDigit
                        {
                            iter.next();
                            end = idx + c.len_utf8();
                            count += 1;
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..end]);
                }
                Category::Punctuation => {
                    // Keep each code punctuation character cleanly separated from identifiers.
                    let end = start + ch.len_utf8();
                    chunks.push(&text[start..end]);
                }
                Category::Symbol => {
                    // Group contiguous non-ASCII symbols/emoji (e.g. ZWJ emoji sequences).
                    let mut end = start + ch.len_utf8();
                    while let Some(&(idx, c)) = iter.peek() {
                        if classify(c) == Category::Symbol {
                            iter.next();
                            end = idx + c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..end]);
                }
            }
        }

        chunks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_concatenation_across_en_th_lao_code_and_emoji() {
        let pt = PreTokenizer::new();
        let samples = [
            "",
            "Hello, BitOS Intelligence! It's 2026.",
            "สวัสดีครับ ปัญญาประดิษฐ์แบบกระจายศูนย์ 🇹🇭",
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດ ໐໑໒໓໔໕໖໗໘໙ 🇱🇦",
            "ສະບາຍດີสวัสดีHello1234567",
            "fn main() -> Result<()> {\r\n    println!(\"ສະບາຍດີ / สวัสดี 🚀👨‍👩‍👧‍👦\");\n}",
            "    indented\t\tcode   with   spaces",
        ];

        for sample in samples {
            let chunks = pt.split(sample);
            let rejoined: String = chunks.concat();
            assert_eq!(
                rejoined, sample,
                "lossless invariant failed for: {sample:?}"
            );
        }
    }

    #[test]
    fn segments_lao_thai_latin_digits_and_code_cleanly() {
        let pt = PreTokenizer::new();

        // Adjacent Lao and Thai scripts stay distinct without breaking combining tone marks.
        assert_eq!(pt.split("ສະບາຍດີสวัสดี"), vec!["ສະບາຍດີ", "สวัสดี"]);

        // Digits chunked into groups of at most 3.
        assert_eq!(pt.split("1234567"), vec!["123", "456", "7"]);

        // Code identifiers separated from punctuation.
        assert_eq!(
            pt.split("fn add(x: f32)"),
            vec!["fn", " add", "(", "x", ":", " f", "32", ")"]
        );

        // CRLF preserved as a single newline chunk.
        assert_eq!(pt.split("a\r\nb\nc"), vec!["a", "\r\n", "b", "\n", "c"]);
    }
}
