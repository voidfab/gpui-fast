// Modified by Longbridge for gpui-fast.
//! vulpine (FOX9-cb9e18): continuous (superellipse) corners, after Plays (MIT; see NOTICE): the CPU side of
//! `squircle_corner` in the Metal shaders.

use crate::{Corners, Quad, ScaledPixels};

/// A corner smoothing as the renderer takes it: 0 (circular) to 1, and 0 for anything not finite.
pub(crate) fn smoothing(corner_smoothing: f32) -> f32 {
    if corner_smoothing.is_finite() {
        corner_smoothing.clamp(0., 1.)
    } else {
        0.
    }
}

/// How far along its sides each corner of `quad` curves: its radius, or for a superellipse corner up to
/// (1 + smoothing) times it (`squircle_corner` never curves further).
pub(crate) fn corner_reach(quad: &Quad) -> Corners<ScaledPixels> {
    let grow = 1. + smoothing(quad.corner_smoothing);
    quad.corner_radii
        .map(|radius| ScaledPixels(radius.0 * grow))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_is_finite_and_in_range() {
        assert_eq!(smoothing(0.6), 0.6);
        assert_eq!(smoothing(3.), 1.);
        assert_eq!(smoothing(-1.), 0.);
        assert_eq!(smoothing(f32::NAN), 0.);
        assert_eq!(smoothing(f32::INFINITY), 0.);
    }

    #[test]
    fn a_nan_smoothing_reaches_as_far_as_the_radius() {
        let quad = Quad {
            corner_radii: Corners::all(ScaledPixels(10.)),
            corner_smoothing: f32::NAN,
            ..Default::default()
        };
        assert_eq!(corner_reach(&quad), Corners::all(ScaledPixels(10.)));
    }
}
