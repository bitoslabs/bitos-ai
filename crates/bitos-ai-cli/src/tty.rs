//! UTF-8-aware raw-mode terminal line editor for interactive chat.
//!
//! macOS tty line editing is byte-oriented: pressing Backspace while typing a
//! multi-byte Thai/Lao character removes only the last UTF-8 byte and corrupts
//! the line. This editor switches the terminal out of canonical mode while
//! reading a line and handles Backspace by removing a whole Unicode scalar.
//! Up/Down arrow keys browse previously submitted input lines.

use std::io::{self, IsTerminal, Read, Write};

#[cfg(unix)]
use anyhow::Context;
use anyhow::{Result, bail};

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

    /// Read one UTF-8 line, echoing typed characters and handling Backspace by
    /// Unicode scalar. Returns `Ok(None)` on EOF or Ctrl-C.
    pub fn read_line<W: Write>(&mut self, writer: &mut W) -> Result<Option<Vec<u8>>> {
        let _raw = RawMode::enter()?;
        let mut line = String::new();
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
                    self.history.push(&line);
                    let mut out = line.into_bytes();
                    out.push(b'\n');
                    Ok(Some(out))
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
                    self.history.push(&line);
                    let mut out = line.into_bytes();
                    out.push(b'\n');
                    return Ok(Some(out));
                }
                b'\r' => {
                    self.skip_next_lf = true;
                    writer.write_all(b"\n")?;
                    writer.flush()?;
                    self.history.push(&line);
                    let mut out = line.into_bytes();
                    out.push(b'\n');
                    return Ok(Some(out));
                }
                0x03 | 0x04 => {
                    // Ctrl-C / Ctrl-D: restore the terminal (via `_raw` drop) and exit.
                    writer.write_all(b"\n")?;
                    writer.flush()?;
                    return Ok(None);
                }
                0x08 | 0x7f => {
                    if line.pop().is_some() {
                        redraw_prompt(writer, &line)?;
                    }
                }
                0x15 => {
                    // Ctrl-U: clear the current line.
                    line.clear();
                    pending_utf8.clear();
                    redraw_prompt(writer, &line)?;
                }
                0x1b => match read_escape_key(&mut stdin)? {
                    EscapeKey::Up => {
                        if let Some(recalled) = self.history.previous(&line) {
                            line = recalled;
                            pending_utf8.clear();
                            redraw_prompt(writer, &line)?;
                        }
                    }
                    EscapeKey::Down => {
                        if let Some(recalled) = self.history.next() {
                            line = recalled;
                            pending_utf8.clear();
                            redraw_prompt(writer, &line)?;
                        }
                    }
                    EscapeKey::Other => {}
                },
                0x00..=0x1f => {}
                b if b < 0x80 => {
                    pending_utf8.clear();
                    line.push(char::from(b));
                    writer.write_all(&[b])?;
                    writer.flush()?;
                }
                b => {
                    pending_utf8.push(b);
                    match std::str::from_utf8(&pending_utf8) {
                        Ok(decoded) if !decoded.is_empty() => {
                            line.push_str(decoded);
                            writer.write_all(&pending_utf8)?;
                            writer.flush()?;
                            pending_utf8.clear();
                        }
                        Ok(_) => {}
                        Err(err) if err.error_len().is_none() && pending_utf8.len() < 4 => {}
                        Err(_) => pending_utf8.clear(),
                    }
                }
            }
        }
    }
}

fn redraw_prompt<W: Write>(writer: &mut W, line: &str) -> io::Result<()> {
    write!(writer, "\r\x1b[K> {line}")?;
    writer.flush()
}

/// Recognized arrow-key actions following ESC.
enum EscapeKey {
    Up,
    Down,
    Other,
}

/// Parse an ANSI escape sequence following ESC, mapping Up/Down arrows to
/// history navigation and ignoring other sequences so their bytes do not leak
/// into the message.
fn read_escape_key<R: Read>(reader: &mut R) -> io::Result<EscapeKey> {
    let mut byte = [0_u8; 1];
    if reader.read(&mut byte)? == 0 {
        return Ok(EscapeKey::Other);
    }
    match byte[0] {
        b'[' | b'O' => {
            let mut has_params = false;
            loop {
                if reader.read(&mut byte)? == 0 {
                    return Ok(EscapeKey::Other);
                }
                if (0x40..=0x7e).contains(&byte[0]) {
                    return Ok(match byte[0] {
                        b'A' if !has_params => EscapeKey::Up,
                        b'B' if !has_params => EscapeKey::Down,
                        _ => EscapeKey::Other,
                    });
                }
                has_params = true;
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
    use super::InputHistory;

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
}
