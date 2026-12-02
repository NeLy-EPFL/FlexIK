//! This module contains various utility functions.

use nalgebra::{Quaternion, Unit, UnitQuaternion, Vector3};

use crate::error::{Result, bail};

/// Converts a `(w, x, y, z)` quaternion to a unit quaternion, normalizing it.
/// Returns an error if a component isn't finite or the norm is below `1e-6`,
/// since normalizing would then give NaN or an arbitrary rotation.
pub fn quat_from_wxyz([w, x, y, z]: [f32; 4]) -> Result<UnitQuaternion<f32>> {
    let quat = Quaternion::new(w, x, y, z);
    match UnitQuaternion::try_new(quat, 1e-6) {
        Some(unit) if quat.coords.iter().all(|c| c.is_finite()) => Ok(unit),
        _ => bail!("quaternion {:?} must be finite and nonzero", [w, x, y, z]),
    }
}

/// Whether `weight` is usable as a least-squares weight: finite and
/// non-negative. Anything else makes the normal equations indefinite or NaN.
pub(crate) fn is_valid_weight(weight: f32) -> bool {
    weight.is_finite() && weight >= 0.0
}

// Rotations less than this angle will be treated as zero
const ANGLE_EPSILON: f32 = 1e-12;

/// Converts an axis-angle vector to a unit quaternion.
/// The axis-angle is a single 3D vector where the norm specifies the angle.
pub fn unit_quat_from_axis_angle_vec(v: Vector3<f32>) -> UnitQuaternion<f32> {
    let angle = v.norm();
    if angle < ANGLE_EPSILON {
        UnitQuaternion::identity()
    } else {
        UnitQuaternion::from_axis_angle(&Unit::new_normalize(v), angle)
    }
}
