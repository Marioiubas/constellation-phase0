//! Device-contract behaviour of the Metal backend on real hardware: async
//! submit + deadline wait, ticket lifecycle, abandonment, error paths.
//! Non-macOS builds check the clean `Unavailable` path instead.

use constellation_core::{Backend, BackendKind};
use constellation_metal::MetalBackend;

#[cfg(not(target_os = "macos"))]
#[test]
fn unavailable_off_macos() {
    match MetalBackend::new().probe() {
        Err(constellation_core::Error::Unavailable { backend, .. }) => {
            assert_eq!(backend, BackendKind::Metal)
        }
        other => panic!("expected Unavailable, got {:?}", other.map(|v| v.len())),
    }
}

#[test]
fn backend_identity() {
    let b = constellation_metal::backend();
    assert_eq!(b.kind(), BackendKind::Metal);
    assert!(b.describe().starts_with("metal"));
    // Probing twice must be safe (each probe builds fresh devices).
    let _ = MetalBackend::new().probe();
    let _ = MetalBackend::new().probe();
}

#[cfg(target_os = "macos")]
mod mac {
    use constellation_core::device::helpers::{f32_bytes, f32_bytes_mut};
    use constellation_core::{
        Backend, Device, Dims, Error, Generation, Launch, Op, Submission, Ticket,
    };
    use constellation_metal::MetalBackend;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn metal() -> Arc<dyn Device> {
        MetalBackend::new()
            .probe()
            .expect("Metal must be available")[0]
            .clone()
    }

    fn heavy(dev: &dyn Device, gen_: u64) -> (Ticket, Vec<constellation_core::BufferHandle>) {
        let (m, k, n) = (1024u32, 1024u32, 1024u32);
        let a = dev.alloc((m * k * 4) as u64).unwrap();
        let b = dev.alloc((k * n * 4) as u64).unwrap();
        let o = dev.alloc((m * n * 4) as u64).unwrap();
        let fill = |h, len: u32| Launch {
            op: Op::Fill { value: 0.5 },
            dims: Dims { m: 1, n: len, k: 1 },
            inputs: vec![],
            output: h,
        };
        let mm = Launch {
            op: Op::Matmul,
            dims: Dims { m, n, k },
            inputs: vec![a, b],
            output: o,
        };
        let launches = vec![fill(a, m * k), fill(b, k * n), mm.clone(), mm.clone(), mm];
        let t = dev
            .submit(Submission {
                generation: Generation(gen_),
                launches,
            })
            .unwrap();
        (t, vec![a, b, o])
    }

    #[test]
    fn submit_is_async_and_wait_honours_deadline() {
        let dev = metal();
        let t0 = Instant::now();
        let (t, bufs) = heavy(dev.as_ref(), 9);
        let submit_time = t0.elapsed();
        // A zero deadline either times out (work still running) or returns
        // the completion; both are valid. A Timeout must leave the ticket
        // waitable.
        match dev.wait(t, Duration::ZERO) {
            Err(Error::Timeout { .. }) => {}
            Ok(c) => {
                assert!(c.is_ok());
                eprintln!("heavy submission finished before the zero-deadline wait");
                return;
            }
            Err(e) => panic!("unexpected {e}"),
        }
        let c = dev.wait(t, Duration::from_secs(60)).expect("late wait");
        assert!(c.is_ok());
        assert_eq!(c.generation, Generation(9));
        assert!(c.device_time.is_some_and(|d| d > 0.0));
        assert!(c.host_time >= c.device_time.unwrap() * 0.5);
        // 3 x 1024^3 matmul result: every element is 1024 * 0.25.
        let mut got = vec![0.0f32; 4];
        dev.read(bufs[2], 0, f32_bytes_mut(&mut got)).unwrap();
        assert_eq!(got, vec![256.0; 4]);
        eprintln!(
            "submit returned in {submit_time:?}; gpu {:?}",
            c.device_time
        );
        // A completed ticket is consumed.
        assert!(matches!(
            dev.wait(t, Duration::ZERO),
            Err(Error::InvalidArgument(_))
        ));
        for b in bufs {
            dev.free(b).unwrap();
        }
    }

    #[test]
    fn abandoned_ticket_still_yields_stale_completion() {
        let dev = metal();
        let (t, bufs) = heavy(dev.as_ref(), 4);
        dev.abandon(t);
        let c = dev
            .wait(t, Duration::from_secs(60))
            .expect("late completion");
        assert_eq!(c.generation, Generation(4));
        dev.synchronize().unwrap();
        for b in bufs {
            dev.free(b).unwrap();
        }
    }

    #[test]
    fn free_while_in_flight_is_memory_safe() {
        let dev = metal();
        let (t, bufs) = heavy(dev.as_ref(), 1);
        for b in bufs {
            dev.free(b).unwrap();
        }
        assert!(dev.wait(t, Duration::from_secs(60)).unwrap().is_ok());
    }

    #[test]
    fn error_paths_are_errors_not_panics() {
        let dev = metal();
        let h = dev.alloc(16).unwrap();
        let mut out = [0u8; 32];
        assert!(matches!(
            dev.read(h, 0, &mut out),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            dev.write(h, 8, &[0u8; 16]),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            dev.write(h, u64::MAX, &[0u8; 1]),
            Err(Error::InvalidArgument(_))
        ));
        // Undersized output for a 1000-element add.
        let a = dev.alloc(4000).unwrap();
        let r = dev.submit(Submission {
            generation: Generation(0),
            launches: vec![Launch {
                op: Op::Add,
                dims: Dims {
                    m: 1,
                    n: 1000,
                    k: 1,
                },
                inputs: vec![a, a],
                output: h,
            }],
        });
        assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
        // Wrong arity.
        let r = dev.submit(Submission {
            generation: Generation(0),
            launches: vec![Launch {
                op: Op::Add,
                dims: Dims { m: 1, n: 4, k: 1 },
                inputs: vec![a],
                output: a,
            }],
        });
        assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
        // Unknown handles and tickets.
        assert!(
            dev.free(constellation_core::BufferHandle(u64::MAX))
                .is_err()
        );
        assert!(matches!(
            dev.wait(Ticket(u64::MAX), Duration::ZERO),
            Err(Error::InvalidArgument(_))
        ));
        // Allocation larger than the device can hold is OOM, not a crash.
        assert!(matches!(
            dev.alloc(u64::MAX / 2),
            Err(Error::OutOfMemory { .. })
        ));
        // Empty submission completes.
        let t = dev
            .submit(Submission {
                generation: Generation(2),
                launches: vec![],
            })
            .unwrap();
        assert!(dev.wait(t, Duration::from_secs(10)).unwrap().is_ok());
        dev.free(h).unwrap();
        dev.free(a).unwrap();
        assert!(dev.free(a).is_err(), "double free must be an error");
    }

    #[test]
    fn concurrent_submitters() {
        let dev = metal();
        let threads: Vec<_> = (0..4)
            .map(|i| {
                let dev = dev.clone();
                std::thread::spawn(move || {
                    for j in 0..20 {
                        let n = 1000 + i * 37 + j;
                        let data = vec![i as f32 + j as f32; n as usize];
                        let a = dev.alloc(n as u64 * 4).unwrap();
                        let o = dev.alloc(n as u64 * 4).unwrap();
                        dev.write(a, 0, f32_bytes(&data)).unwrap();
                        let t = dev
                            .submit(Submission {
                                generation: Generation(i as u64),
                                launches: vec![Launch {
                                    op: Op::Scale { alpha: 2.0 },
                                    dims: Dims { m: 1, n, k: 1 },
                                    inputs: vec![a],
                                    output: o,
                                }],
                            })
                            .unwrap();
                        let c = dev.wait(t, Duration::from_secs(30)).unwrap();
                        assert_eq!(c.generation, Generation(i as u64));
                        let mut got = vec![0.0f32; n as usize];
                        dev.read(o, 0, f32_bytes_mut(&mut got)).unwrap();
                        assert!(got.iter().all(|&x| x == 2.0 * (i as f32 + j as f32)));
                        dev.free(a).unwrap();
                        dev.free(o).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        dev.synchronize().unwrap();
    }
}
