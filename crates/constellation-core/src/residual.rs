//! Residual graphs for fault recovery: the part of a graph still needed for
//! its outputs once some tensors are already available (downloaded to the
//! host from healthy devices before a replan).
//!
//! The executor, after quarantining a device, downloads every surviving
//! tensor it still needs to the host (priced transfers), calls
//! [`Graph::residual`] with that set, then plans and memory-plans the
//! residual graph and maps ids back through [`ResidualMap`] before recording
//! `NodeTiming` / `FaultEvent::reexecuted`. `ExecutionReport::replans` hold
//! plans in residual-graph ids.

use crate::error::Result;
use crate::graph::{Graph, Node, TensorDesc, TensorRole};
use crate::types::{NodeId, TensorId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Id mapping between an original graph and its residual graph.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ResidualMap {
    /// original tensor id -> residual tensor id (every tensor kept).
    pub tensor: BTreeMap<TensorId, TensorId>,
    /// residual node id -> original node id.
    pub node: BTreeMap<NodeId, NodeId>,
}

impl ResidualMap {
    pub fn residual_tensor(&self, original: TensorId) -> Option<TensorId> {
        self.tensor.get(&original).copied()
    }
    pub fn original_node(&self, residual: NodeId) -> Option<NodeId> {
        self.node.get(&residual).copied()
    }
    /// residual tensor id -> original tensor id.
    pub fn original_tensor(&self, residual: TensorId) -> Option<TensorId> {
        self.tensor
            .iter()
            .find(|(_, r)| **r == residual)
            .map(|(o, _)| *o)
    }
}

impl Graph {
    /// Residual graph given `available` tensors (values the caller can
    /// supply). Every available tensor and every original graph input that
    /// is still needed becomes a residual `Input` (keeping its name); only
    /// nodes still needed to produce the outputs are kept, in original
    /// order. Outputs are the original outputs, mapped. The result may have
    /// zero nodes when every output is available.
    pub fn residual(&self, available: &BTreeSet<TensorId>) -> Result<(Graph, ResidualMap)> {
        self.validate()?;
        // Backward reachability from the outputs.
        let mut need_node = vec![false; self.nodes.len()];
        let mut as_input: BTreeSet<TensorId> = BTreeSet::new();
        let mut stack: Vec<TensorId> = self.outputs.clone();
        let mut seen: BTreeSet<TensorId> = BTreeSet::new();
        while let Some(t) = stack.pop() {
            if !seen.insert(t) {
                continue;
            }
            let td = self.tensor(t);
            match td.producer {
                Some(p) if !available.contains(&t) => {
                    need_node[p.0 as usize] = true;
                    stack.extend(self.node(p).inputs.iter().copied());
                }
                _ => {
                    as_input.insert(t);
                }
            }
        }
        let mut g = Graph::default();
        let mut map = ResidualMap::default();
        for &t in &as_input {
            let td = self.tensor(t);
            let id = TensorId(g.tensors.len() as u32);
            g.tensors.push(TensorDesc {
                id,
                name: td.name.clone(),
                shape: td.shape.clone(),
                dtype: td.dtype,
                role: TensorRole::Input,
                producer: None,
            });
            g.inputs.push(id);
            map.tensor.insert(t, id);
        }
        for n in self.nodes.iter().filter(|n| need_node[n.id.0 as usize]) {
            let nid = NodeId(g.nodes.len() as u32);
            let out = self.tensor(n.output);
            let tid = TensorId(g.tensors.len() as u32);
            g.tensors.push(TensorDesc {
                id: tid,
                name: out.name.clone(),
                shape: out.shape.clone(),
                dtype: out.dtype,
                role: TensorRole::Intermediate,
                producer: Some(nid),
            });
            map.tensor.insert(n.output, tid);
            let inputs = n.inputs.iter().map(|t| map.tensor[t]).collect();
            g.nodes.push(Node {
                id: nid,
                op: n.op,
                inputs,
                output: tid,
            });
            map.node.insert(nid, n.id);
        }
        g.outputs = self.outputs.iter().map(|t| map.tensor[t]).collect();
        g.validate()?;
        Ok((g, map))
    }
}
