mod common;

use flexik::body_plan::{Dof, DofType, KinematicTree};
use nalgebra::Vector3;

use common::{body_plan_path, hinge, joint};

fn limited_hinge(limits: [f32; 2]) -> Dof {
    Dof::new(DofType::Hinge, Vector3::z(), 0.0, Some(limits), 1.0)
}

#[test]
fn parses_example_body_plans() {
    let fly = KinematicTree::from_json_file(body_plan_path("neuromechfly")).unwrap();
    assert_eq!(
        (fly.n_joints(), fly.n_dofs(), fly.state_dim()),
        (31, 42, 48)
    );
    let coxa = fly.joint_index("lf_thorax_coxa").unwrap();
    let tibia = fly.joint_index("lf_trochanterfemur_tibia").unwrap();
    assert_eq!(fly.joints()[coxa].weight_multiplier, 0.5);
    assert_eq!(fly.joints()[tibia].weight_multiplier, 1.0);

    let g1 = KinematicTree::from_json_file(body_plan_path("g1")).unwrap();
    assert_eq!(
        (g1.n_joints(), g1.n_dofs(), g1.fixed_base()),
        (33, 29, false)
    );
}

#[test]
fn rejects_invalid_trees() {
    let z = Vector3::z();
    let cases = [
        (
            "no root",
            vec![
                joint("a", Some(1), [0.0; 3], vec![]),
                joint("b", Some(0), [0.0; 3], vec![]),
            ],
        ),
        (
            "two roots",
            vec![
                joint("a", None, [0.0; 3], vec![]),
                joint("b", None, [0.0; 3], vec![]),
            ],
        ),
        (
            "cycle",
            vec![
                joint("root", None, [0.0; 3], vec![]),
                joint("a", Some(2), [0.0; 3], vec![]),
                joint("b", Some(1), [0.0; 3], vec![]),
            ],
        ),
        (
            "bad parent",
            vec![
                joint("a", None, [0.0; 3], vec![]),
                joint("b", Some(7), [0.0; 3], vec![]),
            ],
        ),
        (
            "duplicate name",
            vec![
                joint("a", None, [0.0; 3], vec![]),
                joint("a", Some(0), [0.0; 3], vec![]),
            ],
        ),
        (
            "zero axis",
            vec![joint("a", None, [0.0; 3], vec![hinge(z * 0.0)])],
        ),
        (
            "infinite offset_pos",
            vec![joint("a", None, [f32::INFINITY, 0.0, 0.0], vec![])],
        ),
        (
            "NaN neutral",
            vec![joint(
                "a",
                None,
                [0.0; 3],
                vec![Dof::new(DofType::Hinge, z, f32::NAN, None, 1.0)],
            )],
        ),
        (
            "inverted limits",
            vec![joint("a", None, [0.0; 3], vec![limited_hinge([1.0, -1.0])])],
        ),
        (
            "NaN limit",
            vec![joint(
                "a",
                None,
                [0.0; 3],
                vec![limited_hinge([0.0, f32::NAN])],
            )],
        ),
        ("negative joint weight", {
            let mut a = joint("a", None, [0.0; 3], vec![]);
            a.weight_multiplier = -1.0;
            vec![a]
        }),
        (
            "NaN DOF weight",
            vec![joint(
                "a",
                None,
                [0.0; 3],
                vec![Dof::new(DofType::Hinge, z, 0.0, None, f32::NAN)],
            )],
        ),
    ];
    for (name, joints) in cases {
        assert!(
            KinematicTree::new(joints, false).is_err(),
            "{name} was accepted"
        );
    }
}

#[test]
fn rejects_unknown_parent_name_in_json() {
    let json = r#"{"joints": [
        {"name": "root", "parent": null, "offset_pos": [0, 0, 0],
         "offset_quat": [1, 0, 0, 0], "dofs": []},
        {"name": "a", "parent": "nope", "offset_pos": [0, 0, 0],
         "offset_quat": [1, 0, 0, 0], "dofs": []}
    ]}"#;
    assert!(KinematicTree::from_json_str(json).is_err());
}

#[test]
fn rejects_zero_or_nan_offset_quat_in_json() {
    // Normalizing these would silently give a NaN rotation.
    for quat in ["[0, 0, 0, 0]", "[1e-9, 0, 0, 0]"] {
        let json = format!(
            r#"{{"joints": [{{"name": "root", "parent": null, "offset_pos": [0, 0, 0],
                "offset_quat": {quat}, "dofs": []}}]}}"#
        );
        assert!(
            KinematicTree::from_json_str(&json).is_err(),
            "{quat} accepted"
        );
    }
}
