//! Topology graph: devices, the host, and the links between them with
//! bandwidth/latency estimates. Portable: no API objects, only numbers that
//! a probe or calibration filled in, so it serializes and maps cleanly onto
//! ComputeMesh worker advertisements.
//!
//! Every device has a host link (h2d / d2h). A device pair without a direct
//! peer link transfers via host staging: d2h on the source, then h2d on the
//! destination, priced as the sum of both legs (sequential; Phase 0 ruling:
//! two-hop legs are additive, pipelining only converges to the slower leg).

use crate::device::DeviceInfo;
use crate::types::{DeviceId, Seconds};
use serde::{Deserialize, Serialize};

/// Where a tensor copy lives (also the endpoint type of every priced move).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Location {
    Host,
    Device(DeviceId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkKind {
    /// Same device: no transfer.
    SameDevice,
    /// Host <-> device over a bus (PCIe) or a memcpy into shared memory.
    Host,
    /// Unified memory (Apple Silicon): still an explicit memcpy, but no bus.
    Unified,
    /// Direct device-to-device (CUDA peer, D3D12 cross-adapter heap).
    Peer,
    /// Via host staging: d2h + h2d legs.
    HostStaged,
}

/// One directional link estimate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LinkEstimate {
    pub kind: LinkKind,
    /// Effective payload bandwidth, bytes/second.
    pub bandwidth: f64,
    /// Fixed per-transfer latency, seconds.
    pub latency: Seconds,
    /// True when measured by calibration; false for a seeded prior.
    pub measured: bool,
}

impl LinkEstimate {
    pub const fn same_device() -> LinkEstimate {
        LinkEstimate {
            kind: LinkKind::SameDevice,
            bandwidth: f64::INFINITY,
            latency: 0.0,
            measured: true,
        }
    }
    /// Predicted time for `bytes` over this link.
    pub fn time(&self, bytes: u64) -> Seconds {
        if self.kind == LinkKind::SameDevice || bytes == 0 {
            0.0
        } else {
            self.latency + bytes as f64 / self.bandwidth
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopoDevice {
    pub id: DeviceId,
    pub info: DeviceInfo,
    /// Host -> device.
    pub h2d: LinkEstimate,
    /// Device -> host.
    pub d2h: LinkEstimate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerLink {
    pub from: DeviceId,
    pub to: DeviceId,
    pub link: LinkEstimate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Topology {
    pub devices: Vec<TopoDevice>,
    /// Optional direct links; absent pairs go via host staging.
    pub peers: Vec<PeerLink>,
    /// Hostname / machine label (ComputeMesh worker name).
    pub host: String,
}

/// Seed prior for host links before calibration: 8 GB/s, 20 us.
pub const SEED_HOST_BANDWIDTH: f64 = 8.0e9;
pub const SEED_HOST_LATENCY: Seconds = 20e-6;

impl Topology {
    /// Build with seeded (unmeasured) host links for each device. Unified
    /// memory devices get `LinkKind::Unified`.
    pub fn seeded(host: &str, devices: &[(DeviceId, DeviceInfo)]) -> Topology {
        let devices = devices
            .iter()
            .map(|(id, info)| {
                let kind = if info.unified_memory {
                    LinkKind::Unified
                } else {
                    LinkKind::Host
                };
                let l = LinkEstimate {
                    kind,
                    bandwidth: SEED_HOST_BANDWIDTH,
                    latency: SEED_HOST_LATENCY,
                    measured: false,
                };
                TopoDevice {
                    id: *id,
                    info: info.clone(),
                    h2d: l,
                    d2h: l,
                }
            })
            .collect();
        Topology {
            devices,
            peers: Vec::new(),
            host: host.to_string(),
        }
    }

    pub fn device(&self, id: DeviceId) -> Option<&TopoDevice> {
        self.devices.iter().find(|d| d.id == id)
    }

    pub fn device_mut(&mut self, id: DeviceId) -> Option<&mut TopoDevice> {
        self.devices.iter_mut().find(|d| d.id == id)
    }

    pub fn device_ids(&self) -> Vec<DeviceId> {
        self.devices.iter().map(|d| d.id).collect()
    }

    /// Effective link from -> to (direct peer link if present, otherwise the
    /// host-staged composition of the two legs).
    pub fn link(&self, from: DeviceId, to: DeviceId) -> LinkEstimate {
        if from == to {
            return LinkEstimate::same_device();
        }
        if let Some(p) = self.peers.iter().find(|p| p.from == from && p.to == to) {
            return p.link;
        }
        match (self.device(from), self.device(to)) {
            (Some(a), Some(b)) => {
                // Sequential legs: 1/bw adds, latencies add.
                let inv = 1.0 / a.d2h.bandwidth + 1.0 / b.h2d.bandwidth;
                LinkEstimate {
                    kind: LinkKind::HostStaged,
                    bandwidth: 1.0 / inv,
                    latency: a.d2h.latency + b.h2d.latency,
                    measured: a.d2h.measured && b.h2d.measured,
                }
            }
            _ => LinkEstimate {
                kind: LinkKind::HostStaged,
                bandwidth: SEED_HOST_BANDWIDTH / 2.0,
                latency: 2.0 * SEED_HOST_LATENCY,
                measured: false,
            },
        }
    }

    /// Predicted seconds to move `bytes` from -> to.
    pub fn transfer_time(&self, from: DeviceId, to: DeviceId, bytes: u64) -> Seconds {
        self.link(from, to).time(bytes)
    }

    /// Link for any move between locations: host->device = h2d,
    /// device->host = d2h, device->device = [`Topology::link`],
    /// host->host or same device = no transfer.
    pub fn move_link(&self, from: Location, to: Location) -> LinkEstimate {
        let unknown = LinkEstimate {
            kind: LinkKind::Host,
            bandwidth: SEED_HOST_BANDWIDTH,
            latency: SEED_HOST_LATENCY,
            measured: false,
        };
        match (from, to) {
            (Location::Host, Location::Host) => LinkEstimate::same_device(),
            (Location::Host, Location::Device(d)) => {
                self.device(d).map(|x| x.h2d).unwrap_or(unknown)
            }
            (Location::Device(d), Location::Host) => {
                self.device(d).map(|x| x.d2h).unwrap_or(unknown)
            }
            (Location::Device(a), Location::Device(b)) => self.link(a, b),
        }
    }

    /// Host -> device upload time (graph inputs).
    pub fn upload_time(&self, to: DeviceId, bytes: u64) -> Seconds {
        self.device(to).map(|d| d.h2d.time(bytes)).unwrap_or(0.0)
    }

    /// Device -> host download time (graph outputs).
    pub fn download_time(&self, from: DeviceId, bytes: u64) -> Seconds {
        self.device(from).map(|d| d.d2h.time(bytes)).unwrap_or(0.0)
    }
}
