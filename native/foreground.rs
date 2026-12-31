//! Fused foreground mask. OpenCV provides HSV so hue rounding stays identical.
use std::slice;

const PIXELS: usize = 1280 * 720;

/// # Safety
/// The three input pointers must each reference 3*PIXELS readable bytes.
/// out must reference PIXELS writable bytes disjoint from all inputs.
/// Buffers remain live and inputs immutable for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn pvz_foreground_v1(
    frame: *const u8, reference: *const u8, hsv: *const u8,
    out: *mut u8, pixels: usize, threshold: u8,
) -> i32 {
    if pixels != PIXELS || frame.is_null() || reference.is_null()
        || hsv.is_null() || out.is_null() {
        return -1;
    }
    let frame = unsafe { slice::from_raw_parts(frame, PIXELS * 3) };
    let reference = unsafe { slice::from_raw_parts(reference, PIXELS * 3) };
    let hsv = unsafe { slice::from_raw_parts(hsv, PIXELS * 3) };
    let out = unsafe { slice::from_raw_parts_mut(out, PIXELS) };
    for (i, pixel) in out.iter_mut().enumerate() {
        let j = i * 3;
        let (h, s, v) = (hsv[j], hsv[j + 1], hsv[j + 2]);
        let diff = frame[j].abs_diff(reference[j])
            .max(frame[j+1].abs_diff(reference[j+1]))
            .max(frame[j+2].abs_diff(reference[j+2]));
        let sun = ((18..=40).contains(&h) & (s >= 90) & (v >= 175))
            | ((s < 50) & (v >= 240));
        let green = (38..=82).contains(&h) & (s >= 110) & (v >= 40);
        let water = (82..=125).contains(&h) & (s >= 35) & (v >= 95);
        *pixel = ((diff > threshold) & !(sun | green | water)) as u8;
    }
    0
}
