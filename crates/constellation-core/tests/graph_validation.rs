//! Graph IR validation: shapes, dtypes/roles, cycles, dangling ids.

use constellation_core::{GraphBuilder, NodeId, Op, Shape, TensorId, TensorRole};

fn small() -> constellation_core::Graph {
    let mut b = GraphBuilder::new();
    let x = b.input("x", Shape::vector(8)).unwrap();
    let y = b.relu(x).unwrap();
    let z = b.scale(y, 2.0).unwrap();
    b.output(z).unwrap();
    b.build().unwrap()
}

#[test]
fn valid_graph_round_trips_through_json() {
    let g = small();
    let j = g.to_json().unwrap();
    let h = constellation_core::Graph::from_json(&j).unwrap();
    assert_eq!(g, h);
    assert_eq!(g.fingerprint(), h.fingerprint());
}

#[test]
fn cycles_are_rejected() {
    let mut g = small();
    // n0 reads n1's output: a back edge.
    g.nodes[0].inputs = vec![TensorId(2)];
    assert!(g.validate().is_err());
    // Self loop.
    let mut g = small();
    g.nodes[1].inputs = vec![TensorId(2)];
    assert!(g.validate().is_err());
}

#[test]
fn shape_mismatch_is_rejected() {
    let mut b = GraphBuilder::new();
    let x = b.input("x", Shape::vector(8)).unwrap();
    let y = b.input("y", Shape::vector(9)).unwrap();
    assert!(b.add(x, y).is_err());
    let a = b.input("a", Shape::matrix(2, 3)).unwrap();
    assert!(b.matmul(a, a).is_err());
    let mut g = small();
    g.tensors[2].shape = Shape::vector(4);
    assert!(g.validate().is_err());
}

#[test]
fn roles_and_ids_are_checked() {
    let mut g = small();
    g.inputs.clear();
    assert!(g.validate().is_err(), "unlisted input");
    let mut g = small();
    g.tensors[0].producer = Some(NodeId(0));
    assert!(g.validate().is_err(), "input with producer");
    let mut g = small();
    g.tensors[1].role = TensorRole::Input;
    assert!(g.validate().is_err(), "produced tensor marked input");
    let mut g = small();
    g.outputs = vec![TensorId(99)];
    assert!(g.validate().is_err(), "dangling output");
    let mut g = small();
    g.nodes[1].inputs = vec![TensorId(42)];
    assert!(g.validate().is_err(), "dangling input");
}

#[test]
fn overflowing_shapes_are_rejected_not_wrapped() {
    // Product is 2^31 * (641*6700417)^2 = 2^31 * (2^32+1)^2: wraps to 2^31
    // in u64 arithmetic, which would pass a naive MAX_NUMEL check.
    let s = Shape::new(&[641, 6_700_417, 641, 6_700_417, 2_147_483_648]);
    assert_eq!(s.checked_numel(), None);
    assert_eq!(s.numel(), u64::MAX, "saturates, never panics or wraps");
    let mut b = GraphBuilder::new();
    assert!(b.input("x", s.clone()).is_err());
    let mut g = small();
    g.tensors[0].shape = s;
    assert!(g.validate().is_err());
    let j = g.to_json().unwrap();
    assert!(constellation_core::Graph::from_json(&j).is_err());
}

/// A tensor that names a producer which does not produce it ("phantom").
fn phantom(producer: u32) -> constellation_core::Graph {
    let mut g = small();
    let mut t = g.tensors[1].clone();
    t.id = TensorId(g.tensors.len() as u32);
    t.producer = Some(NodeId(producer));
    g.outputs.push(t.id);
    g.tensors.push(t);
    g
}

#[test]
fn a_tensor_its_producer_does_not_own_is_rejected() {
    // Claims n0, which produces another tensor.
    assert!(
        phantom(0).validate().is_err(),
        "producer owns another tensor"
    );
    // Claims a node that does not exist (as a graph output nothing reads).
    assert!(phantom(99).validate().is_err(), "producer does not exist");
}

#[test]
fn a_graph_json_cannot_hold_is_refused_not_written_wrong() {
    // JSON has no inf or NaN; serde writes null, which cannot be read back.
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for op in [
            Op::Scale { alpha: bad },
            Op::Saxpy { alpha: bad },
            Op::Fill { value: bad },
        ] {
            let mut g = small();
            g.nodes[0].op = op;
            let e = g.to_json().expect_err("must not write null");
            assert!(e.to_string().contains("n0"), "{e}");
        }
    }
}
