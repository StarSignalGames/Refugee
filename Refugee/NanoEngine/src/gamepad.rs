//! Gamepad input, without a library: Linux reads the joystick devices (`/dev/input/js*`), Windows calls XInput.
//!
//! The app reads the result through [`Input::gamepad`](crate::Input::gamepad). Only the first pad that answers is used, and
//! pads may be plugged in or out while the game runs.

use std::time::Instant;

/// A gamepad's state this frame. All zero / false when none is connected.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Gamepad {
    pub connected: bool,
    /// The left stick, -1..1: x to the right, y up.
    pub left_stick: (f32, f32),
    /// The d-pad, each -1, 0 or 1: x to the right, y up.
    pub dpad: (f32, f32),
    /// The right trigger, 0 (released) to 1.
    pub right_trigger: f32,
    pub start: bool,
    /// The bottom face button (A / Cross).
    pub south: bool,
}

/// Seconds between looks for a pad while none is connected (opening devices every frame costs time).
const RESCAN: f32 = 2.0;

pub(crate) struct Gamepads {
    backend: backend::Backend,
    last_scan: Option<Instant>,
}

impl Gamepads {
    pub(crate) fn new() -> Self {
        Self { backend: backend::Backend::new(), last_scan: None }
    }

    pub(crate) fn poll(&mut self) -> Gamepad {
        if !self.backend.connected() && self.last_scan.is_none_or(|t| t.elapsed().as_secs_f32() >= RESCAN) {
            self.last_scan = Some(Instant::now());
            self.backend.scan();
        }
        self.backend.read()
    }
}

#[cfg(target_os = "linux")]
mod backend {
    use std::fs::{File, OpenOptions};
    use std::io::{ErrorKind, Read};
    use std::os::unix::fs::OpenOptionsExt;

    use super::Gamepad;

    const O_NONBLOCK: i32 = 0o4000;
    const BUTTON: u8 = 0x01;
    const AXIS: u8 = 0x02;
    const INIT: u8 = 0x80;

    pub(super) struct Backend {
        device: Option<File>,
        state: Gamepad,
        /// The number of the Start button, which differs between pads.
        start_button: u8,
    }

    impl Backend {
        pub(super) fn new() -> Self {
            Self { device: None, state: Gamepad::default(), start_button: 7 }
        }

        pub(super) fn connected(&self) -> bool {
            self.device.is_some()
        }

        pub(super) fn scan(&mut self) {
            for index in 0..4 {
                let path = format!("/dev/input/js{index}");
                let Ok(file) = OpenOptions::new().read(true).custom_flags(O_NONBLOCK).open(&path) else { continue };
                let name = std::fs::read_to_string(format!("/sys/class/input/js{index}/device/name")).unwrap_or_default();
                // Sony pads report Options as button 9; the Xbox layout (xpad and most others) reports Start as 7.
                let sony = ["Sony", "DualSense", "DUALSHOCK", "PLAYSTATION"].iter().any(|s| name.contains(s))
                    || name.trim() == "Wireless Controller";
                self.start_button = if sony { 9 } else { 7 };
                self.device = Some(file);
                self.state = Gamepad { connected: true, ..Default::default() };
                println!("[gamepad] {path}: {}", name.trim());
                return;
            }
        }

        pub(super) fn read(&mut self) -> Gamepad {
            let Some(device) = &mut self.device else { return Gamepad::default() };
            let mut event = [0u8; 8];
            loop {
                match device.read(&mut event) {
                    Ok(8) => apply(&mut self.state, &event, self.start_button),
                    Ok(_) => break,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => {
                        // Unplugged.
                        println!("[gamepad] disconnected");
                        self.device = None;
                        self.state = Gamepad::default();
                        break;
                    }
                }
            }
            self.state
        }
    }

    /// One `js_event`: u32 time, i16 value, u8 type, u8 number.
    pub(super) fn apply(state: &mut Gamepad, event: &[u8; 8], start_button: u8) {
        let value = i16::from_le_bytes([event[4], event[5]]);
        let (kind, number) = (event[6] & !INIT, event[7]);
        let axis = (value as f32 / 32767.0).clamp(-1.0, 1.0);
        match (kind, number) {
            (AXIS, 0) => state.left_stick.0 = axis,
            (AXIS, 1) => state.left_stick.1 = -axis,
            (AXIS, 5) => state.right_trigger = (axis + 1.0) * 0.5,
            (AXIS, 6) => state.dpad.0 = axis.round(),
            (AXIS, 7) => state.dpad.1 = -axis.round(),
            (BUTTON, 0) => state.south = value != 0,
            (BUTTON, n) if n == start_button => state.start = value != 0,
            _ => {}
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn event(kind: u8, number: u8, value: i16) -> [u8; 8] {
            let v = value.to_le_bytes();
            [0, 0, 0, 0, v[0], v[1], kind, number]
        }

        #[test]
        fn joystick_events_become_the_pads_state() {
            let mut pad = Gamepad::default();
            apply(&mut pad, &event(AXIS, 0, -32767), 7);
            apply(&mut pad, &event(AXIS, 1, -32767), 7); // up is negative on the device
            apply(&mut pad, &event(AXIS | INIT, 5, -32767), 7); // a released trigger rests at -1
            apply(&mut pad, &event(BUTTON, 7, 1), 7);
            assert_eq!(pad.left_stick, (-1.0, 1.0));
            assert_eq!(pad.right_trigger, 0.0);
            assert!(pad.start);
            apply(&mut pad, &event(AXIS, 5, 32767), 7);
            assert_eq!(pad.right_trigger, 1.0);
        }
    }
}

#[cfg(windows)]
mod backend {
    use super::Gamepad;

    #[repr(C)]
    #[derive(Default)]
    struct XInputState {
        packet: u32,
        buttons: u16,
        left_trigger: u8,
        right_trigger: u8,
        thumb_lx: i16,
        thumb_ly: i16,
        thumb_rx: i16,
        thumb_ry: i16,
    }

    type GetState = unsafe extern "system" fn(u32, *mut XInputState) -> u32;

    pub(super) struct Backend {
        library: Option<libloading::Library>,
        pad: Option<u32>,
    }

    impl Backend {
        pub(super) fn new() -> Self {
            // SAFETY: loading a system DLL runs no code of ours.
            let library = unsafe { libloading::Library::new("xinput1_4.dll") }.ok();
            Self { library, pad: None }
        }

        fn state(&self, index: u32) -> Option<XInputState> {
            let library = self.library.as_ref()?;
            let mut state = XInputState::default();
            // SAFETY: XInputGetState has this signature and writes only into `state`.
            let result = unsafe {
                let get: libloading::Symbol<GetState> = library.get(b"XInputGetState\0").ok()?;
                get(index, &mut state)
            };
            (result == 0).then_some(state)
        }

        pub(super) fn connected(&self) -> bool {
            self.pad.is_some()
        }

        pub(super) fn scan(&mut self) {
            self.pad = (0..4).find(|&i| self.state(i).is_some());
        }

        pub(super) fn read(&mut self) -> Gamepad {
            let Some(state) = self.pad.and_then(|i| self.state(i)) else {
                self.pad = None;
                return Gamepad::default();
            };
            let axis = |v: i16| (v as f32 / 32767.0).clamp(-1.0, 1.0);
            let bit = |mask: u16| state.buttons & mask != 0;
            let dir = |plus: u16, minus: u16| (bit(plus) as i32 - bit(minus) as i32) as f32;
            Gamepad {
                connected: true,
                left_stick: (axis(state.thumb_lx), axis(state.thumb_ly)),
                dpad: (dir(0x0008, 0x0004), dir(0x0001, 0x0002)),
                right_trigger: state.right_trigger as f32 / 255.0,
                start: bit(0x0010),
                south: bit(0x1000),
            }
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod backend {
    use super::Gamepad;

    pub(super) struct Backend;

    impl Backend {
        pub(super) fn new() -> Self {
            Self
        }
        pub(super) fn connected(&self) -> bool {
            false
        }
        pub(super) fn scan(&mut self) {}
        pub(super) fn read(&mut self) -> Gamepad {
            Gamepad::default()
        }
    }
}
