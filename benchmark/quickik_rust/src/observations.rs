//! Turns fixture targets into observations, either directly as 3D positions or
//! projected to 2D. Fixture targets cover every joint but the free-floating
//! root (joint 0), which has no keypoint of its own and is left unobserved.

use std::sync::Arc;

use nalgebra::{Vector2, Vector3};
use quickik::observation::{
    KeypointObservation, ObservationSequence, OrthographicViewXY, Projection,
};

/// How the solver observes each fixture target.
#[derive(Clone)]
pub enum ObservationMode {
    /// As 3D positions.
    Position3D,
    /// As 2D positions, through an orthographic view that keeps X and Y and
    /// drops Z.
    OrthographicXY(Arc<Projection>),
}

impl ObservationMode {
    pub fn orthographic_xy() -> Self {
        let view = OrthographicViewXY::new(1.0, Vector2::zeros());
        Self::OrthographicXY(Arc::new(view.into()))
    }

    /// One frame's observations of `target_ego`.
    pub fn observations(&self, target_ego: &[[f32; 3]]) -> Vec<KeypointObservation> {
        let targets = target_ego.iter().enumerate();
        targets
            .map(|(i, &pos)| {
                let pos = Vector3::from(pos);
                match self {
                    Self::Position3D => KeypointObservation::position_3d(i + 1, pos, 1.0),
                    Self::OrthographicXY(projection) => {
                        let (uv, _) = projection.project(&pos);
                        KeypointObservation::position_2d(i + 1, uv, projection.clone(), 1.0)
                    }
                }
            })
            .collect()
    }

    /// One frame per target, in order.
    pub fn sequence<'a>(
        &self,
        target_egos: impl IntoIterator<Item = &'a [[f32; 3]]>,
    ) -> ObservationSequence {
        let frames = target_egos.into_iter().map(|t| self.observations(t));
        ObservationSequence::from_lists(frames.collect())
    }

    /// Label for printed headers.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Position3D => "3D",
            Self::OrthographicXY(_) => "2D via orthographic XY view",
        }
    }

    /// Name of the results file `perf::run` writes for `body`.
    pub fn results_name(&self, body: &str) -> String {
        match self {
            Self::Position3D => format!("quickik-rust-{body}"),
            Self::OrthographicXY(_) => format!("quickik-rust-2d-xyview-{body}"),
        }
    }
}
