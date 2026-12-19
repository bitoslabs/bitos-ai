//! UTF-8-aware raw-mode terminal line editor for interactive chat.
//!
//! macOS tty line editing is byte-oriented: pressing Backspace while typing a
//! multi-byte Thai/Lao character removes only the last UTF-8 byte and corrupts
//! the line. This editor switches the terminal out of canonical mode while
//! reading a line and handles Backspace by removing a whole Unicode scalar.

use std::io::{self, IsTerminal, Read, Write};

#[cfg(unix)]
use anyhow::Context;
use anyhow::{Result, bail};

/// Interactive line editor that owns no long-lived terminal state; raw mode is
/// entered only while reading a line and restored before returning.
pub struct LineEditor {
    skip_next_lf: bool,
}

impl LineEditor {
    /// Create an editor bound to the current terminal stdin.
    pub fn new() -> Result<Self> {
        if !io::stdin().is_terminal() {
            bail!("interactive line editor requires a TTY stdin");
        }
        Ok(Self {
            skip_next_lf: false,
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

        loop {
            let read = stdin.read(&mut byte)?;
            if read == 0 {
                return if line.is_empty() {
                    Ok(None)
                } else {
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
                    let mut out = line.into_bytes();
                    out.push(b'\n');
                    return Ok(Some(out));
                }
                b'\r' => {
                    self.skip_next_lf = true;
                    writer.write_all(b"\n")?;
                    writer.flush()?;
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
                0x1b => {
                    // Ignore ANSI escape sequences (arrow keys etc.) so their
                    // bytes do not leak into the message.
                    consume_escape_sequence(&mut stdin)?;
                }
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

/// Consume an ANSI escape sequence following ESC so cursor keys are ignored.
fn consume_escape_sequence<R: Read>(reader: &mut R) -> io::Result<()> {
    let mut byte = [0_u8; 1];
    if reader.read(&mut byte)? == 0 {
        return Ok(());
    }
    match byte[0] {
        b'[' | b'O' => loop {
            if reader.read(&mut byte)? == 0 {
                break;
            }
            if (0x40..=0x7e).contains(&byte[0]) {
                break;
            }
        },
        _ => {}
    }
    Ok(())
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
