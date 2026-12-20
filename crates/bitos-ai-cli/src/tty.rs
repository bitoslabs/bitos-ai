//! UTF-8-aware raw-mode terminal line editor for interactive chat.
//!
//! macOS tty line editing is byte-oriented: pressing Backspace while typing a
//! multi-byte Thai/Lao character removes only the last UTF-8 byte and corrupts
//! the line. This editor switches the terminal out of canonical mode while
//! reading a line, edits by Unicode scalar, supports cursor movement/editing
//! keys, and lets Up/Down arrows browse previously submitted input lines.

use std::fmt;
use std::io::{self, IsTerminal, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(unix)]
use anyhow::Context;
use anyhow::{Result, bail};
use unicode_width::UnicodeWidthStr;

/// Submitted input history with Up/Down browsing state.
#[derive(Default)]
struct InputHistory {
    entries: Vec<String>,
    cursor: Option<usize>,
    draft: String,
}

impl InputHistory {
    fn reset_browse(&mut self) {
        self.cursor = None;
        self.draft.clear();
    }

    fn push(&mut self, line: &str) {
        if line.is_empty() {
            return;
        }
        if self.entries.last().is_some_and(|last| last == line) {
            self.reset_browse();
            return;
        }
        self.entries.push(line.to_owned());
        self.reset_browse();
    }

    /// Recall the previous entry, saving `current` as the draft when browsing
    /// starts. Returns `None` when already at the oldest entry.
    fn previous(&mut self, current: &str) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }
        let index = match self.cursor {
            None => {
                current.clone_into(&mut self.draft);
                self.entries.len() - 1
            }
            Some(0) => return None,
            Some(index) => index - 1,
        };
        self.cursor = Some(index);
        self.entries.get(index).cloned()
    }

    /// Move forward in history, restoring the saved draft past the newest entry.
    fn next(&mut self) -> Option<String> {
        let index = self.cursor?;
        if index + 1 < self.entries.len() {
            let next = index + 1;
            self.cursor = Some(next);
            self.entries.get(next).cloned()
        } else {
            self.cursor = None;
            Some(self.draft.clone())
        }
    }
}

/// Editable single-line input buffer operating on Unicode scalars.
#[derive(Default)]
struct LineBuffer {
    chars: Vec<char>,
    cursor: usize,
}

impl LineBuffer {
    fn from_str(text: &str) -> Self {
        let chars: Vec<char> = text.chars().collect();
        let cursor = chars.len();
        Self { chars, cursor }
    }

    fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    fn len(&self) -> usize {
        self.chars.len()
    }

    const fn cursor(&self) -> usize {
        self.cursor
    }

    fn chars(&self) -> impl Iterator<Item = char> + '_ {
        self.chars.iter().copied()
    }

    fn insert_char(&mut self, ch: char) {
        self.chars.insert(self.cursor, ch);
        self.cursor += 1;
    }

    fn insert_str(&mut self, text: &str) {
        for ch in text.chars() {
            self.insert_char(ch);
        }
    }

    fn backspace(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        self.chars.remove(self.cursor);
        true
    }

    fn delete(&mut self) -> bool {
        if self.cursor >= self.chars.len() {
            return false;
        }
        self.chars.remove(self.cursor);
        true
    }

    fn clear(&mut self) {
        self.chars.clear();
        self.cursor = 0;
    }

    fn move_left(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        true
    }

    fn move_right(&mut self) -> bool {
        if self.cursor >= self.chars.len() {
            return false;
        }
        self.cursor += 1;
        true
    }

    fn move_home(&mut self) -> bool {
        let moved = self.cursor != 0;
        self.cursor = 0;
        moved
    }

    fn move_end(&mut self) -> bool {
        let moved = self.cursor != self.chars.len();
        self.cursor = self.chars.len();
        moved
    }

    fn kill_to_end(&mut self) -> bool {
        if self.cursor >= self.chars.len() {
            return false;
        }
        self.chars.truncate(self.cursor);
        true
    }

    fn delete_word(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let mut start = self.cursor;
        while start > 0 && self.chars[start - 1].is_whitespace() {
            start -= 1;
        }
        while start > 0 && !self.chars[start - 1].is_whitespace() {
            start -= 1;
        }
        let removed = start != self.cursor;
        self.chars.drain(start..self.cursor);
        self.cursor = start;
        removed
    }
}

impl fmt::Display for LineBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for ch in &self.chars {
            write!(f, "{ch}")?;
        }
        Ok(())
    }
}

/// Animated terminal progress indicator written to stderr.
///
/// Disabled automatically when stdout/stderr is not an interactive terminal
/// (piped output, tests, JSON logs), so machine-readable output stays clean.
pub struct Spinner {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Spinner {
    const SHOW_DELAY: Duration = Duration::from_millis(120);
    const FRAME_INTERVAL: Duration = Duration::from_millis(90);
    const FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

    /// Start a spinner with `label`, waiting briefly before the first frame so
    /// fast operations do not flicker.
    #[must_use]
    pub fn start(label: impl Into<String>) -> Self {
        if cfg!(test) || !(io::stdout().is_terminal() && io::stderr().is_terminal()) {
            return Self::disabled();
        }
        let label = label.into();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            let mut stderr = io::stderr().lock();
            let start = Instant::now();
            // Delay the first frame so sub-120ms operations stay silent.
            let mut delay_left = Self::SHOW_DELAY;
            while !delay_left.is_zero() {
                if stop_thread.load(Ordering::Relaxed) {
                    return;
                }
                let pause = delay_left.min(Duration::from_millis(10));
                thread::sleep(pause);
                delay_left = delay_left.saturating_sub(pause);
            }
            let mut frame = 0_usize;
            loop {
                if stop_thread.load(Ordering::Relaxed) {
                    break;
                }
                let elapsed = start.elapsed().as_secs_f32();
                let glyph = Self::FRAMES[frame % Self::FRAMES.len()];
                let _ = write!(stderr, "\r\x1b[2K{label} {glyph} {elapsed:.1}s");
                let _ = stderr.flush();
                frame = frame.wrapping_add(1);
                let mut wait_left = Self::FRAME_INTERVAL;
                while !wait_left.is_zero() && !stop_thread.load(Ordering::Relaxed) {
                    let pause = wait_left.min(Duration::from_millis(10));
                    thread::sleep(pause);
                    wait_left = wait_left.saturating_sub(pause);
                }
            }
            let _ = write!(stderr, "\r\x1b[2K");
            let _ = stderr.flush();
        });
        Self {
            stop,
            handle: Some(handle),
        }
    }

    fn disabled() -> Self {
        Self {
            stop: Arc::new(AtomicBool::new(false)),
            handle: None,
        }
    }

    /// Stop the animation and clear the spinner line.
    pub fn stop(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.stop.store(true, Ordering::Relaxed);
            let _ = handle.join();
        }
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Interactive line editor that owns no long-lived terminal state; raw mode is
/// entered only while reading a line and restored before returning.
pub struct LineEditor {
    skip_next_lf: bool,
    history: InputHistory,
}

impl LineEditor {
    /// Create an editor bound to the current terminal stdin.
    pub fn new() -> Result<Self> {
        if !io::stdin().is_terminal() {
            bail!("interactive line editor requires a TTY stdin");
        }
        Ok(Self {
            skip_next_lf: false,
            history: InputHistory::default(),
        })
    }

    /// Read one UTF-8 line, echoing typed characters and handling editing keys.
    /// Returns `Ok(None)` on EOF or Ctrl-C.
    pub fn read_line<W: Write>(&mut self, writer: &mut W) -> Result<Option<Vec<u8>>> {
        let _raw = RawMode::enter()?;
        let mut line = LineBuffer::default();
        let mut pending_utf8 = Vec::with_capacity(4);
        let mut stdin = io::stdin().lock();
        let mut byte = [0_u8; 1];
        self.history.reset_browse();

        loop {
            let read = stdin.read(&mut byte)?;
            if read == 0 {
                return if line.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(self.finish_line(&line)))
                };
            }

            if self.skip_next_lf {
                self.skip_next_lf = false;
                if byte[0] == b'\n' {
                    continue;
                }
            }

            match byte[0] {
                b'\n' => {
                    writer.write_all(b"\n")?;
                    writer.flush()?;
                    return Ok(Some(self.finish_line(&line)));
                }
                b'\r' => {
                    self.skip_next_lf = true;
                    writer.write_all(b"\n")?;
                    writer.flush()?;
                    return Ok(Some(self.finish_line(&line)));
                }
                0x03 | 0x04 => {
                    // Ctrl-C / Ctrl-D: restore the terminal (via `_raw` drop) and exit.
                    writer.write_all(b"\n")?;
                    writer.flush()?;
                    return Ok(None);
                }
                0x01 => {
                    // Ctrl-A: move to start of line.
                    line.move_home();
                    redraw_prompt(writer, &line)?;
                }
                0x02 => {
                    // Ctrl-B: move left one character.
                    line.move_left();
                    redraw_prompt(writer, &line)?;
                }
                0x05 => {
                    // Ctrl-E: move to end of line.
                    line.move_end();
                    redraw_prompt(writer, &line)?;
                }
                0x06 => {
                    // Ctrl-F: move right one character.
                    line.move_right();
                    redraw_prompt(writer, &line)?;
                }
                0x08 | 0x7f => {
                    if line.backspace() {
                        pending_utf8.clear();
                        redraw_prompt(writer, &line)?;
                    }
                }
                0x0b => {
                    // Ctrl-K: delete from cursor to end of line.
                    if line.kill_to_end() {
                        pending_utf8.clear();
                        redraw_prompt(writer, &line)?;
                    }
                }
                0x15 => {
                    // Ctrl-U: clear the current line.
                    line.clear();
                    pending_utf8.clear();
                    redraw_prompt(writer, &line)?;
                }
                0x17 => {
                    // Ctrl-W: delete the previous word.
                    if line.delete_word() {
                        pending_utf8.clear();
                        redraw_prompt(writer, &line)?;
                    }
                }
                0x1b => {
                    let key = read_escape_key(&mut stdin)?;
                    self.handle_escape_key(key, &mut line, &mut pending_utf8, writer)?;
                }
                0x00..=0x1f => {}
                b if b < 0x80 => {
                    pending_utf8.clear();
                    let at_end = line.cursor() == line.len();
                    line.insert_char(char::from(b));
                    if at_end {
                        writer.write_all(&[b])?;
                        writer.flush()?;
                    } else {
                        redraw_prompt(writer, &line)?;
                    }
                }
                b => {
                    handle_utf8_byte(b, &mut line, &mut pending_utf8, writer)?;
                }
            }
        }
    }

    fn handle_escape_key<W: Write>(
        &mut self,
        key: EscapeKey,
        line: &mut LineBuffer,
        pending_utf8: &mut Vec<u8>,
        writer: &mut W,
    ) -> io::Result<()> {
        match key {
            EscapeKey::Up => {
                let current = line.to_string();
                if let Some(recalled) = self.history.previous(&current) {
                    *line = LineBuffer::from_str(&recalled);
                    pending_utf8.clear();
                    redraw_prompt(writer, line)?;
                }
            }
            EscapeKey::Down => {
                if let Some(recalled) = self.history.next() {
                    *line = LineBuffer::from_str(&recalled);
                    pending_utf8.clear();
                    redraw_prompt(writer, line)?;
                }
            }
            EscapeKey::Left => {
                line.move_left();
                redraw_prompt(writer, line)?;
            }
            EscapeKey::Right => {
                line.move_right();
                redraw_prompt(writer, line)?;
            }
            EscapeKey::Home => {
                line.move_home();
                redraw_prompt(writer, line)?;
            }
            EscapeKey::End => {
                line.move_end();
                redraw_prompt(writer, line)?;
            }
            EscapeKey::Delete => {
                if line.delete() {
                    pending_utf8.clear();
                    redraw_prompt(writer, line)?;
                }
            }
            EscapeKey::Other => {}
        }
        Ok(())
    }

    fn finish_line(&mut self, line: &LineBuffer) -> Vec<u8> {
        let text = line.to_string();
        self.history.push(&text);
        let mut out = text.into_bytes();
        out.push(b'\n');
        out
    }
}

fn handle_utf8_byte<W: Write>(
    byte: u8,
    line: &mut LineBuffer,
    pending_utf8: &mut Vec<u8>,
    writer: &mut W,
) -> io::Result<()> {
    pending_utf8.push(byte);
    match std::str::from_utf8(pending_utf8) {
        Ok(decoded) if !decoded.is_empty() => {
            let at_end = line.cursor() == line.len();
            line.insert_str(decoded);
            if at_end {
                writer.write_all(pending_utf8)?;
                writer.flush()?;
            } else {
                redraw_prompt(writer, line)?;
            }
            pending_utf8.clear();
        }
        Ok(_) => {}
        Err(err) if err.error_len().is_none() && pending_utf8.len() < 4 => {}
        Err(_) => pending_utf8.clear(),
    }
    Ok(())
}

fn redraw_prompt<W: Write>(writer: &mut W, line: &LineBuffer) -> io::Result<()> {
    let text = line.to_string();
    write!(writer, "\r\x1b[K> {text}")?;
    let suffix: String = line.chars().skip(line.cursor()).collect();
    let suffix_width = UnicodeWidthStr::width(suffix.as_str());
    if suffix_width > 0 {
        write!(writer, "\x1b[{suffix_width}D")?;
    }
    writer.flush()
}

/// Recognized editing actions following ESC.
#[derive(Clone, Copy)]
enum EscapeKey {
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    Delete,
    Other,
}

/// Parse an ANSI escape sequence following ESC, mapping cursor/editing keys and
/// ignoring other sequences so their bytes do not leak into the message.
fn read_escape_key<R: Read>(reader: &mut R) -> io::Result<EscapeKey> {
    let mut byte = [0_u8; 1];
    if reader.read(&mut byte)? == 0 {
        return Ok(EscapeKey::Other);
    }
    match byte[0] {
        b'[' | b'O' => {
            let mut params = Vec::new();
            loop {
                if reader.read(&mut byte)? == 0 {
                    return Ok(EscapeKey::Other);
                }
                if (0x40..=0x7e).contains(&byte[0]) {
                    let params = String::from_utf8_lossy(&params);
                    return Ok(match byte[0] {
                        b'A' if params.is_empty() => EscapeKey::Up,
                        b'B' if params.is_empty() => EscapeKey::Down,
                        b'C' if params.is_empty() => EscapeKey::Right,
                        b'D' if params.is_empty() => EscapeKey::Left,
                        b'H' if params.is_empty() => EscapeKey::Home,
                        b'F' if params.is_empty() => EscapeKey::End,
                        b'~' => match params.as_ref() {
                            "1" | "7" => EscapeKey::Home,
                            "3" => EscapeKey::Delete,
                            "4" | "8" => EscapeKey::End,
                            _ => EscapeKey::Other,
                        },
                        _ => EscapeKey::Other,
                    });
                }
                params.push(byte[0]);
            }
        }
        _ => Ok(EscapeKey::Other),
    }
}

/// RAII guard restoring the original termios attributes.
#[cfg(unix)]
struct RawMode {
    fd: libc::c_int,
    original: libc::termios,
}

#[cfg(unix)]
impl RawMode {
    #[allow(unsafe_code)]
    fn enter() -> Result<Self> {
        let fd = libc::STDIN_FILENO;
        let mut original = std::mem::MaybeUninit::<libc::termios>::uninit();
        // SAFETY: `tcgetattr` writes a termios value into the valid out-pointer
        // for the stdin file descriptor.
        let status = unsafe { libc::tcgetattr(fd, original.as_mut_ptr()) };
        if status != 0 {
            return Err(io::Error::last_os_error()).context("failed to read terminal attributes");
        }
        // SAFETY: `tcgetattr` returned success, so `original` is initialized.
        let original = unsafe { original.assume_init() };

        let mut raw = original;
        raw.c_lflag &=
            !(libc::ICANON | libc::ECHO | libc::ECHOE | libc::ECHOK | libc::ECHONL | libc::ISIG);
        raw.c_iflag &= !(libc::IXON | libc::ICRNL | libc::INLCR | libc::IGNCR);
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;
        // SAFETY: `raw` is a fully initialized termios structure for stdin.
        let status = unsafe { libc::tcsetattr(fd, libc::TCSADRAIN, &raw const raw) };
        if status != 0 {
            return Err(io::Error::last_os_error())
                .context("failed to configure terminal raw mode");
        }
        Ok(Self { fd, original })
    }
}

#[cfg(unix)]
impl Drop for RawMode {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: `original` is the termios snapshot captured from this fd.
        // Restoring errors are ignored because this runs in `Drop`.
        unsafe {
            libc::tcsetattr(self.fd, libc::TCSADRAIN, &raw const self.original);
        }
    }
}

/// Non-Unix consoles handle line editing themselves; keep the guard as a no-op.
#[cfg(not(unix))]
struct RawMode;

#[cfg(not(unix))]
impl RawMode {
    fn enter() -> Result<Self> {
        Ok(Self)
    }
}

#[cfg(test)]
mod tests {
    use super::{InputHistory, LineBuffer};

    #[test]
    fn history_browses_previous_and_restores_draft() {
        let mut history = InputHistory::default();
        assert!(history.previous("").is_none());
        history.push("first");
        history.push("second");

        assert_eq!(history.previous("draft").as_deref(), Some("second"));
        assert_eq!(history.previous("second").as_deref(), Some("first"));
        assert!(history.previous("first").is_none());
        assert_eq!(history.next().as_deref(), Some("second"));
        assert_eq!(history.next().as_deref(), Some("draft"));
        assert!(history.next().is_none());
    }

    #[test]
    fn history_skips_consecutive_duplicates_and_empty_lines() {
        let mut history = InputHistory::default();
        history.push("");
        history.push("same");
        history.push("same");

        assert_eq!(history.previous("").as_deref(), Some("same"));
        assert!(history.previous("same").is_none());
    }

    #[test]
    fn line_buffer_edits_at_cursor_by_unicode_scalar() {
        let mut line = LineBuffer::from_str("hello");
        assert!(line.move_left());
        assert!(line.move_left());
        line.insert_char('X');
        assert_eq!(line.to_string(), "helXlo");
        assert_eq!(line.cursor(), 4);
        assert!(line.backspace());
        assert!(line.delete());
        assert_eq!(line.to_string(), "helo");
        assert!(line.move_home());
        assert!(line.delete());
        assert_eq!(line.to_string(), "elo");
        assert!(line.move_end());
        assert_eq!(line.cursor(), 3);
    }

    #[test]
    fn line_buffer_kill_and_word_delete_handle_utf8() {
        let mut line = LineBuffer::from_str("hello ສະບາຍດີ");
        assert!(line.delete_word());
        assert_eq!(line.to_string(), "hello ");
        assert!(line.delete_word());
        assert_eq!(line.to_string(), "");

        let mut line = LineBuffer::from_str("alpha beta gamma");
        assert!(line.move_home());
        for _ in 0..5 {
            assert!(line.move_right());
        }
        assert!(line.kill_to_end());
        assert_eq!(line.to_string(), "alpha");
        assert!(!line.kill_to_end());
    }
}
