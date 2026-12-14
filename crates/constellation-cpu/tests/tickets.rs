//! Ticket contract shared with the GPU backends: waiting on a ticket that
//! was already collected (or never issued) is an immediate argument error,
//! never a `Timeout` (which the executor treats as a device fault).

use constellation_core::device::helpers::f32_bytes;
use constellation_core::op::{Dims, Op};
use constellation_core::{Device, Error, Generation, Launch, Submission, Ticket};
use constellation_cpu::{CpuDevice, CpuDeviceOptions};
use std::time::{Duration, Instant};

#[test]
fn collected_ticket_is_unknown_not_a_timeout() {
    let d = CpuDevice::new(CpuDeviceOptions::real(0));
    let x = d.alloc(16).unwrap();
    d.write(x, 0, f32_bytes(&[1.0, -2.0, 3.0, -4.0])).unwrap();
    let y = d.alloc(16).unwrap();
    let t = d
        .submit(Submission {
            generation: Generation(1),
            launches: vec![Launch {
                op: Op::Relu,
                dims: Dims { m: 1, n: 4, k: 1 },
                inputs: vec![x],
                output: y,
            }],
        })
        .unwrap();
    assert!(d.wait(t, Duration::from_secs(30)).unwrap().is_ok());
    let t0 = Instant::now();
    let e = d.wait(t, Duration::from_secs(5)).unwrap_err();
    assert!(matches!(e, Error::InvalidArgument(_)), "{e}");
    assert!(!e.is_device_fault());
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "must not wait out the timeout"
    );
    assert!(matches!(
        d.wait(Ticket(0), Duration::from_secs(5)),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        d.wait(Ticket(999), Duration::from_secs(5)),
        Err(Error::InvalidArgument(_))
    ));
}
