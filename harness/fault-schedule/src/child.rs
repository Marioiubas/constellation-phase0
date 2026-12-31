//! What runs in a process of its own: all runs and restores of a scenario on one runtime, or one task.

use crate::device::{self, Engine, Prices, Shared, Work, World, bits, devices, named};
use crate::log::{Ending, Line};
use crate::scenario::{self, Command, Scenario};
use constellation_computemesh::{TaskEnv, run_task};
use constellation_core::{DeviceId, Error, ExecutionReport, RunOptions, Runtime, RuntimeConfig};
use std::fs::OpenOptions;
use std::path::Path;
use std::sync::{Arc, MutexGuard};
use std::time::Duration;

type Outcome<T> = scenario::Result<T>;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

struct Host {
    runtime: Runtime,
    work: Arc<Work>,
    world: Shared,
    /// The number of each device of the runtime.
    numbers: Vec<usize>,
}

impl Host {
    fn new(
        scenario: &Scenario,
        numbers: Vec<usize>,
        engine: Engine,
        log: &Path,
        counts: Option<&Path>,
    ) -> Outcome<Host> {
        let log = OpenOptions::new().append(true).open(log).map_err(text)?;
        let world = World::new(scenario, log, counts.map(Path::to_path_buf));
        let work = Arc::new(Work::of(scenario).map_err(text)?);
        let mut config = RuntimeConfig::default();
        // Only a placed fault runs out of time: its wait answers at once.
        config.executor.timeout = Duration::from_secs(20);
        config.executor.drain_timeout = Duration::from_secs(20);
        config.executor.max_recoveries = scenario.recoveries;
        let made = devices(&numbers, engine, &work, &world);
        let runtime = Runtime::from_devices(made, Vec::new(), config).map_err(text)?;
        runtime.set_cost_model(Box::new(Prices {
            work: work.clone(),
            world: world.clone(),
            numbers: numbers.clone(),
        }));
        Ok(Host {
            runtime,
            work,
            world,
            numbers,
        })
    }

    fn world(&self) -> MutexGuard<'_, World> {
        self.world.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn quarantined(&self) -> Vec<usize> {
        let list = self.runtime.quarantined();
        let mut list: Vec<usize> = list.iter().map(|d| self.numbers[d.0 as usize]).collect();
        list.sort();
        list
    }

    fn report(&self, report: &ExecutionReport) {
        for e in &report.faults {
            let name = |n: &constellation_core::NodeId| {
                let output = self.work.graph.node(*n).output;
                self.work.graph.tensor(output).name.clone()
            };
            self.world().write(&Line::Event {
                device: self.numbers[e.device.0 as usize],
                fault: named(&e.error).unwrap_or((scenario::Trouble::DeviceError, 0)),
                sticky: e.sticky,
                again: e.reexecuted.iter().map(name).collect(),
            });
        }
    }

    fn ended(&self, ending: Ending) {
        let q = self.quarantined();
        self.world().write(&Line::Ended(ending, q));
    }
}

fn ending(e: &Error) -> Ending {
    match e {
        Error::NoDevices(why) => Ending::NoDevice(named(why)),
        _ => match named(&e.to_string()) {
            Some(fault) => Ending::TooManyRecoveries(fault),
            None => Ending::Other(e.to_string().replace('\n', " ")),
        },
    }
}

/// All runs and restores, one after the other.
pub fn session(scenario: &Scenario, engine: Engine, log: &Path) -> Outcome<()> {
    let host = Host::new(scenario, (0..scenario.devices).collect(), engine, log, None)?;
    for (i, work) in scenario.workload.iter().enumerate() {
        host.world()
            .write(&Line::Command(i + 1, work.command.clone()));
        let out = host.quarantined();
        match &work.command {
            Command::Run { devices } => {
                let usable = devices.iter().copied().filter(|d| !out.contains(d));
                host.world().begin(work.at, usable);
                let options = RunOptions {
                    devices: Some(devices.iter().map(|d| DeviceId(*d as u32)).collect()),
                    ..RunOptions::default()
                };
                let graph = &host.work.graph;
                match host.runtime.run_with(graph, &host.work.inputs, &options) {
                    Ok(done) => {
                        for t in &graph.outputs {
                            let v = done.outputs.get(t).map(|v| bits(v)).unwrap_or_default();
                            let v = v.into_iter().map(Some).collect();
                            let name = graph.tensor(*t).name.clone();
                            host.world().write(&Line::Output(name, v));
                        }
                        host.report(&done.report);
                        host.ended(Ending::Ok);
                    }
                    Err(e) => host.ended(ending(&e)),
                }
            }
            Command::Restore { device } => {
                host.world().begin(work.at, 0..scenario.devices);
                let answer = host.runtime.restore(DeviceId(*device as u32));
                let fault = match answer {
                    Ok(()) => None,
                    Err(e) => Some(named(&e.to_string()).ok_or_else(|| text(&e))?),
                };
                let q = host.quarantined();
                host.world().write(&Line::Restored(fault, q));
            }
            Command::Task { .. } => return Err("a task has a process of its own".into()),
        }
    }
    Ok(())
}

/// The files of a task.
pub struct Files<'a> {
    pub graph: &'a Path,
    pub inputs: &'a Path,
    pub out: &'a Path,
    pub counts: &'a Path,
}

/// The task with this number, the way `constellation cmesh-task` does it (`cmd_mesh.rs`), on devices that place faults.
/// The caller has written the command into the log.
pub fn task(
    scenario: &Scenario,
    number: usize,
    engine: Engine,
    log: &Path,
    files: &Files,
) -> Outcome<bool> {
    let work = scenario.workload.get(number - 1);
    let Some(Command::Task { devices, .. }) = work.map(|w| &w.command) else {
        return Err(format!("command {number} is no task"));
    };
    #[cfg(feature = "repaired")]
    constellation_computemesh::clear_results(files.out).map_err(text)?;
    let host = Host::new(scenario, devices.clone(), engine, log, Some(files.counts))?;
    host.world()
        .begin(scenario.workload[number - 1].at, devices.iter().copied());
    let env = TaskEnv::from_env();
    let done = run_task(&host.runtime, files.graph, files.inputs, files.out, &env).map_err(text)?;
    match (&done.report, &done.error) {
        (Some(report), _) => {
            let report: ExecutionReport = serde_json::from_value(report.clone()).map_err(text)?;
            host.report(&report);
            host.ended(Ending::Ok);
        }
        (None, error) => {
            let error = error.clone().unwrap_or_default();
            host.ended(match error.strip_prefix("no usable device: ") {
                Some(why) => Ending::NoDevice(named(why)),
                None => match named(&error) {
                    Some(fault) => Ending::TooManyRecoveries(fault),
                    None => Ending::Other(error.replace('\n', " ")),
                },
            });
        }
    }
    if let Some(e) = &done.error {
        eprintln!("the task failed: {e}");
    }
    Ok(done.ok)
}

/// The graph and the inputs as a task reads them.
pub fn write_inputs(scenario: &Scenario, graph: &Path, inputs: &Path) -> Outcome<()> {
    let work = device::Work::of(scenario).map_err(text)?;
    std::fs::write(graph, work.graph.to_json().map_err(text)?).map_err(text)?;
    let named: serde_json::Map<String, serde_json::Value> = work
        .inputs
        .iter()
        .map(|(t, v)| (work.graph.tensor(*t).name.clone(), serde_json::json!(v)))
        .collect();
    let json = serde_json::Value::Object(named).to_string();
    std::fs::write(inputs, json).map_err(text)
}
