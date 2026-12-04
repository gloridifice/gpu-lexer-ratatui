use std::sync::mpsc;

use wgpu::{Buffer, BufferUsages as Usage, Device, util::DeviceExt};

use crate::Error;

const WEIGHTS: &[u8] = include_bytes!("../model/weights.f32le");
const SHADER: &str = include_str!("../model/model.wgsl");
// Binding numbers are the upstream shader ABI, not sequential Rust slots.
const STAGES: [(&str, &[u32]); 7] = [
    ("hybrid_neighbor_blocks", &[0, 2, 9, 12]),
    ("hybrid_neighbor_prefixes", &[2, 3, 12]),
    ("hybrid_scan_blocks", &[0, 2, 3, 4, 9, 11, 12]),
    ("hybrid_scan_prefixes", &[2, 3, 11]),
    ("hybrid_mix_tree_up", &[0, 2, 3, 4, 5, 6, 9, 11, 12]),
    ("tree_global", &[2, 3, 4, 6, 11]),
    ("tree_down_classify", &[0, 1, 2, 3, 4, 5, 9, 11, 13]),
];

pub(crate) struct Engine {
    device: Device,
    queue: wgpu::Queue,
    pipelines: [wgpu::ComputePipeline; 7],
    weights: Buffer,
    pub name: String,
}

// Uncaptured WebGPU errors panic by default; a library caller must be able
// to report a driver error or choose a fallback without losing their TUI.
fn checked<T>(device: &Device, f: impl FnOnce() -> T) -> Result<T, Error> {
    let mem = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = f();
    for scope in [validation, internal, mem] {
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(Error::Gpu(error.to_string()));
        }
    }
    Ok(value)
}

impl Engine {
    pub fn new() -> Result<Self, Error> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .map_err(|e| Error::Adapter(e.to_string()))?;
        let info = adapter.get_info();
        let name = format!("{} ({:?})", info.name, info.backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu-lexer"),
            ..Default::default()
        }))
        .map_err(|e| Error::Gpu(e.to_string()))?;
        let module = checked(&device, || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpu-lexer format 9"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            })
        })?;
        let (pipelines, weights) = checked(&device, || {
            let pipelines = STAGES.map(|(entry, _)| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            });
            let weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("promoted model weights"),
                contents: WEIGHTS,
                usage: Usage::STORAGE,
            });
            (pipelines, weights)
        })?;
        Ok(Self {
            device,
            queue,
            pipelines,
            weights,
            name,
        })
    }

    // One stream (whole source) per submission. Never chunk the text at a line
    // boundary: the up/down tree and both affine scans need full-source context.
    pub fn predict(&mut self, features: &[[u32; 2]]) -> Result<Vec<u8>, Error> {
        let n = features.len() as u32; // bounded by MAX_PARTS
        if n == 0 {
            return Ok(Vec::new());
        }
        let blocks = n.div_ceil(32);
        let power = blocks.next_power_of_two();
        let nodes = 2 * power - 1;
        let metadata: Vec<_> = (0..blocks)
            .map(|i| [32 * i, 32.min(n - 32 * i), 0, i])
            .collect();
        let label_bytes = u64::from(n.next_multiple_of(4));
        let d = &self.device;
        let buffer = |label, bytes: u64, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let upload = |label: &str, contents: &[u8], usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let (readback, command) = checked(d, || {
            let input = upload("features", bytemuck::cast_slice(features), Usage::STORAGE);
            let labels = buffer("labels", label_bytes, Usage::STORAGE | Usage::COPY_SRC);
            let params = upload(
                "params",
                bytemuck::cast_slice(&[1, 0, blocks, nodes]),
                Usage::UNIFORM,
            );
            let stream = upload(
                "stream",
                bytemuck::cast_slice(&[0, n, 0, blocks, 0, power]),
                Usage::STORAGE,
            );
            let layout = upload("blocks", bytemuck::cast_slice(&metadata), Usage::STORAGE);
            let leaves = buffer("leaf states", u64::from(n) * 32 * 4, Usage::STORAGE);
            let tree = buffer("tree", u64::from(nodes) * 32 * 4, Usage::STORAGE);
            let scratch = buffer(
                "scratch",
                u64::from((blocks * 512).max(nodes * 128)),
                Usage::STORAGE,
            );
            let neighbors = buffer("neighbors", u64::from(blocks) * 8, Usage::STORAGE);
            let readback = buffer(
                "label readback",
                label_bytes,
                Usage::MAP_READ | Usage::COPY_DST,
            );
            let mut encoder = d.create_command_encoder(&Default::default());
            let counts = [blocks.div_ceil(64), 1, blocks, 4, blocks, 1, blocks];
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for (((name, bindings), pipeline), count) in
                    STAGES.iter().zip(&self.pipelines).zip(counts)
                {
                    let entries: Vec<_> = bindings
                        .iter()
                        .map(|&binding| {
                            let buf = match binding {
                                0 => &input,
                                1 => &labels,
                                2 => &params,
                                3 => &stream,
                                4 | 13 => &self.weights,
                                5 => &leaves,
                                6 => &tree,
                                9 => &layout,
                                11 => &scratch,
                                12 => &neighbors,
                                _ => unreachable!("unknown shader binding"),
                            };
                            wgpu::BindGroupEntry {
                                binding,
                                resource: buf.as_entire_binding(),
                            }
                        })
                        .collect();
                    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(name),
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &entries,
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(count, 1, 1);
                }
            }
            encoder.copy_buffer_to_buffer(&labels, 0, &readback, 0, label_bytes);
            (readback, encoder.finish())
        })?;
        checked(d, || self.queue.submit([command]))?;
        let (send, recv) = mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
        d.poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(e.to_string()))?;
        recv.recv()
            .map_err(|e| Error::Gpu(e.to_string()))?
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let bytes = readback.slice(..).get_mapped_range()[..features.len()].to_vec();
        readback.unmap();
        Ok(bytes)
    }
}
